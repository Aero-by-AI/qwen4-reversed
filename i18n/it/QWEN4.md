[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · **Italiano** · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): architettura e misure

*Fatto per sperimentazione esplorativa: troverai analogie e nomi inventati accanto ai termini tecnici. [Sul metodo](README.md#about-the-method)*

882 tensori, 48,992,961,024 byte. Gli indici di layer, head, expert e stream partono da 0.

## Architettura

| Componente | Configurazione |
|---|---|
| Blocchi | 40, con schema 3:1. Sparse attention in 3, 7, 11, …, 39 e Gated DeltaNet (attenzione lineare) negli altri 30 |
| Residuo | hyper-connections: 4 stream × d_model 2048 |
| HC mixer | a basso rango 256, due per blocco e uno prima della lm_head |
| Sparse attention | GQA: 16 head di query, 2 head KV, d_head 256, output gating, QK-norm |
| Block indexer | 4 head × 128, blocchi di 4 token, top-512 blocchi (2048 token). Attivo da 2,052 token secondo la regola nel codice; non misurato in quel regime |
| Gated DeltaNet | 32 value head, 16 head QK, stato 128 × 128 per value head, conv1d causale con kernel 4 |
| MoE | 256 expert per blocco, top-8, più 1 expert condiviso. SwiGLU, d_ff 512 |
| PLE | embedding hashed di bigrammi e trigrammi, iniettato solo nel blocco 1. 16 hash head × 128 |
| RoPE | 64 dimensioni per head, θ = 10⁷ |
| Vocabolario | 248,320, BPE a livello di byte |
| Limite di contesto (configurato) | 1,048,576 token |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]` replicato nei 4 stream.

**HC mixer** (prima di attention/DeltaNet e prima del MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Tensori fusi: `hc_*_down_inject` = 256 righe di `W_down` + 4 di `W_inject`.

**PLE** (blocco 1, prima dell'HC mixer). `c₀` = token corrente, `c₁`, `c₂` = i precedenti. Un token mancante o un EOS precedente (248044) diventa EOS, insieme a tutto ciò che è più vecchio. Un EOS sul token corrente non taglia la cronologia. Qui EOS è l'id di confine proprio del PLE, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, anche l'id di padding del tokenizer). L'EOS del tokenizer è un altro: 248046 (`<|im_end|>`).

```
B = (c₀·m₀) xor (c₁·m₁)        T = B xor (c₂·m₂)          uint64 with overflow
row[h] = offset[h] + (B mod size[h])     h = 0..7   bigram
row[h] = offset[h] + (T mod size[h])     h = 8..15  trigram
e = concat(table[row[h]])                                 2048
K = RMS(W_key · e; γ_K)       Q = RMS(r; γ_Q)             8192, RMS per stream
a_s = ⟨K_s, Q_s⟩ / √2048
U_s = (W_value · e) · σ( sign(a_s) · √max(|a_s|, 10⁻⁶) )  W_value: 2048 → 2048, shared by the streams
Z   = RMS(U; γ_C)
r  += U + SiLU( Σ_k w[k] ⊙ Z[t − 3(3−k)] )               k = 0..3, depthwise, dilation 3, initial history 0
```

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` e `size` sono in `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). La tabella ha 160,003,584 righe, di cui 160,003,086 cadono dentro gli intervalli dell'hash. Le ultime 498 sono padding.

**Gated DeltaNet.** La value head `h` usa la head QK `h mod 16`. Lo stato iniziale `S_h` è 0.

```
P = W_qkv · x                                            2048 + 2048 + 4096
[q | k | v] = SiLU( w₀⊙P[t−3] + w₁⊙P[t−2] + w₂⊙P[t−1] + w₃⊙P[t] )   depthwise, initial history 0
z = W_gate · x      α = W_α · x      β = W_β · x
λ = exp( A · softplus(α + dt) )                          A < 0
q, k = L2(q), L2(k)
S ← λS
S ← S + σ(β) · (v − S·k) · kᵀ                            delta rule
o = RMS( S·q / √128; γ ) ⊙ σ(z)                          γ shared by the heads
y = W_out · concat(o)                                    4096 → 2048
```

Tensori fusi: `attn_qkv_gate` = 8192 righe QKV + 4096 righe del gate. `ssm_beta_alpha` = 32 righe di β, poi 32 di α. Half-life statica (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** La head di query `h` usa la head KV `⌊h/8⌋`. L'output di `W_q` è interlacciato per head: 256 per la query, 256 per il gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE sulle coppie `(i, i+32)`, `i = 0..31`, angolo `pos · θ^(−2i/64)`. Le altre dimensioni restano invariate.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Tiene i 512 blocchi con punteggio più alto, a parità vince l'indice più basso, più il blocco finale incompleto.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Output.** HC mixer finale senza inject, `logits = W_lm_head · x`, con `W_lm_head` separata dall'embedding.

**Aritmetica di inferenza in Q8_0 (sintesi).** Prima di ogni prodotto con una matrice Q8_0, l'attivazione è quantizzata in blocchi di 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, le block key dell'indexer, `W_router` e `w_shared` sono in FP16 a run time (questi ultimi due sono entrambi memorizzati come F32). La tabella PLE è in IQ4_NL.

**Tokenizer.** NFC, pre-tokenizzazione con regex, la mappa byte→Unicode di GPT-2 e BPE per rango di merge. La regex separa ogni cifra in un pezzo a sé:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Misure

**Gated DeltaNet**
- Half-life mediana delle 960 head: 20.8 token dai pesi e da 10.8 a 12.3 su quattro testi da 77 a 211 token.
- Ritenzione nella head mediana dopo 20 token: da 21% a 24% su quei testi (i soli pesi danno 51%).
- Quota del readout che viene da 20 o più token indietro: da 14% a 18%, contro da 47% a 55% nella sparse attention, su tre testi fino a 99 token. Sul testo di 211 token delle tabelle: 18% e 64%.
- 25 head hanno λ statico sotto 0.01. In 24 di queste, la value head che condivide la stessa QK conserva più del 97% per token. Azzerare queste coppie non ha peggiorato la previsione oltre il controllo casuale (la risposta è cambiata in 3 casi su 24, come nel casuale).
- Energia del kernel della conv1d, in media sui pesi: q concentra il 90% al lag 0. k e v hanno il 58% e il 60% al lag 1.

**Sparse attention**
- Retrieval heads: restituire il contesto vecchio a 16 delle 160 head, tutte dal layer 19 in poi, alza l'accuratezza sui token fattuali da 42.1% a 85.5% con teacher forcing (migliore di 3 gruppi casuali negli stessi layer: 66.9%). In generazione libera, 15 su 36 con quelle 16 da sole, 34 su 36 con tutte le head tranne quelle 16, e 36 su 36 con tutte le head.
- Block indexer, valutato su testi sotto le 2,048 posizioni, dove non scarta ancora nulla: 1/8 dei blocchi cattura il 58.3% della massa di attenzione (oracolo 68.2%, recency 30.8%, casuale 11.0%). Lo stesso ranking cattura il 50.6% quattro layer più avanti.

**MoE**
- 10,142 dei 10,240 expert si sono attivati su 10,500 token da 37 testi.
- Sovrapposizione del top-8 tra token consecutivi: 43.4%, media dei 40 layer (da 29% a 52% secondo il layer).
- Tra layer adiacenti, il 36% degli expert (mediana) ha una router key corrispondente, quasi sempre a un indice diverso (9 delle 3,199 coppie corrispondenti hanno lo stesso indice). La quota cala con la distanza: mediana zero a 24 o più layer, con 258 coppie isolate.

**Hyper-connections**
- Il gate di scrittura del MoE verso lo stream 3 è vicino a zero tra i layer 19 e 36 (media 0.06, massimo possibile 2) e si riapre da 37 a 39 (1.20). Il gate è letto dai pesi; ciò che viene scritto davvero dipende anche dal vettore che moltiplica.

**PLE**
- La proiezione diretta del vettore value attraverso l'unembedding non è leggibile: 775 posizioni, come il controllo casuale.
- Azzerare `ple_key` porta le risposte corrette da 96 a 0 su 176. Azzerare `ple_value`, da 96 a 16.

**Lens e attribuzione**
- Tuned lens: il top-1 è sopra quello del layer 0 con il 95% di confidenza dal layer 21 in poi, con un margine netto dal layer 26. Metà del top-1 finale si raggiunge al layer 33, e metà del guadagno sul layer 0 al layer 34.
- Direct logit attribution: l'82% dell'effetto diretto assoluto viene dai layer da 31 a 39. Questa è attribuzione sommata su 48 prompt, non la quota causale delle decisioni.
- L'ablazione degli 8 moduli con la path attribution più alta cambia l'argmax in 11 prompt su 24. Moduli casuali: 2 in 120 estrazioni. Sono stati testati solo i moduli che agiscono sull'ultima posizione; 8 moduli da posizioni precedenti non hanno battuto le estrazioni.

**Embedding**
- 774 delle 2,048 dimensioni di unembedding hanno un picco su un token sopra il controllo casuale (218 nell'embedding). Ogni cifra da 1 a 9 si allinea con una dimensione propria. Questo è un allineamento nei pesi, non un test causale.
- La soglia di percolazione di una categoria semantica sta vicino al coseno medio intra-categoria + 0.025. È un adattamento empirico su 32 categorie; non rileva una miscela di due temi.

**Stabilità numerica**
- Perturbare di 1 LSB un layer dà un KL di 0.26 al layer 0, di 0.020 al layer 21 e di 0 dopo il layer 39. I layer da 0 a 29 sono stati misurati su 1,019 token, i layer 34 e 39 su 418.
- In quella run, il routing lo amplifica: con gli expert tenuti fissi, il KL scende da 0.32 a 0.023.

## File

| File | Contenuto |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | iperparametri, nomi, shape e dtype |
| `tokenizer/tokenizer.gguf` | vocabolario e merge originali, byte per byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | versione leggibile, con perdita per i token che non sono UTF-8 valido |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | token di controllo e chat template |
| `weights/moe_router_keys/` | i 40 tensori `ffn_gate_inp` originali |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` e `ssm_beta_alpha` dei 30 layer |
| `modules/modules.jsonl` | 11,593 moduli con i loro tensori; statistiche dei pesi per 11,310 di essi |
| `tensor_roles.tsv` | ruolo di ogni tipo di tensore |
| `ssm/head_half_life.tsv` | decadimento statico delle 960 head |
| `ssm/head_dynamics.tsv` | decadimento, β, ritenzione ed età del readout su un testo di 211 token |
| `ssm/conv1d_lag_energy.tsv` | energia del kernel per lag |
| `attention/retrieval_heads.tsv` | KL recuperato per head e classifica delle prime 32 |
| `attention/head_readout_age.tsv` | età dei token letti da ogni head |
| `attention/attention_patterns.json` | matrici di attenzione delle 160 head su una frase |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | massa di attenzione catturata dall'indexer |
| `moe/layer_summary.tsv` | statistiche dei pesi per layer |
| `moe/expert_ffn_down_svd/` | SVD di `ffn_down`: ranghi e vettori singolari sinistri |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | distribuzione dei pesi e SQNR in INT8, INT4 e FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | token promossi e soppressi da ogni expert, e l'indice inverso |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | frequenza di attivazione e sovrapposizione del routing |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | geometria delle router key e sovrapposizione dei sottospazi di scrittura |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 coppie di router key corrispondenti tra layer |
| `hyper_connections/stream_injection_gates.tsv` | gate di scrittura medio per stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | guadagno della norm per stream, layer da 19 a 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens e logit lens per layer |
| `embeddings/basis_token_alignment.tsv` | token allineati con ogni dimensione di embedding e unembedding |
| `embeddings/semantic_cluster_percolation.tsv` | soglia di percolazione di 32 categorie |
| `attribution/direct_logit_attribution.tsv` | effetto diretto e di percorso sul margine di logit dei 3,457 moduli che compaiono nei 48 prompt |
| `attribution/zero_ablation.tsv` | risposte corrette prima e dopo aver azzerato ogni tipo di tensore |
| `numerics/lsb_perturbation_kl.tsv` | KL per layer perturbato di 1 LSB |
