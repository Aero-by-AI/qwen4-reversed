[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · **Hrvatski** · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): arhitektura i mjerenja

*Nastalo istraživačkim eksperimentiranjem: uz stručne nazive očekujte analogije i izmišljene nazive. [O metodi](README.md#about-the-method)*

882 tenzora, 48,992,961,024 bajtova. Indeksi slojeva, headova, experta i streamova počinju od 0.

## Arhitektura

| Komponenta | Konfiguracija |
|---|---|
| Blokovi | 40, u obrascu 3:1. Sparse attention na 3, 7, 11, …, 39, a Gated DeltaNet (linearni attention) u preostalih 30 |
| Rezidual | hyper-connections: 4 streama × d_model 2048 |
| HC mixer | niskog ranga 256, dva po bloku i jedan prije lm_head |
| Sparse attention | GQA: 16 query headova, 2 KV heada, d_head 256, output gating, QK-norm |
| Block indexer | 4 heada × 128, blokovi od 4 tokena, top-512 blokova (2048 tokena). Aktivan od 2,052 tokena prema pravilu u kodu; u tom režimu nije izmjeren |
| Gated DeltaNet | 32 value heada, 16 QK headova, stanje 128 × 128 po value headu, kauzalna conv1d s kernelom 4 |
| MoE | 256 experta po bloku, top-8, plus 1 dijeljeni expert. SwiGLU, d_ff 512 |
| PLE | hashirani embedding bigrama i trigrama, ubacuje se samo u bloku 1. 16 hash headova × 128 |
| RoPE | 64 dimenzije po headu, θ = 10⁷ |
| Vokabular | 248,320, BPE na razini bajtova |
| Ograničenje konteksta (konfigurirano) | 1,048,576 tokena |

## Forward prolaz

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]` repliciran na 4 streama.

**HC mixer** (prije attentiona/DeltaNeta i prije MoE-a)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Spojeni tenzori: `hc_*_down_inject` = 256 redaka `W_down` + 4 retka `W_inject`.

**PLE** (blok 1, prije HC mixera). `c₀` = trenutni token, `c₁`, `c₂` = prethodni. Token koji nedostaje ili prethodni EOS (248044) postaje EOS, zajedno sa svime starijim. EOS na trenutnom tokenu ne reže povijest. Ovdje je EOS vlastiti granični id PLE-a, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, ujedno padding id tokenizera). EOS tokenizera je drugi: 248046 (`<|im_end|>`).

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

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` i `size` nalaze se u `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). Tablica ima 160,003,584 redaka, od kojih 160,003,086 pada unutar hash raspona. Zadnjih 498 je padding.

**Gated DeltaNet.** Value head `h` koristi QK head `h mod 16`. Početno stanje `S_h` je 0.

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

Spojeni tenzori: `attn_qkv_gate` = 8192 QKV retka + 4096 redaka gatea. `ssm_beta_alpha` = 32 retka β, zatim 32 retka α. Statički half-life (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** Query head `h` koristi KV head `⌊h/8⌋`. Izlaz iz `W_q` isprepleten je po headu: 256 za query, 256 za gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE na parovima `(i, i+32)`, `i = 0..31`, kut `pos · θ^(−2i/64)`. Ostale dimenzije ostaju netaknute.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Zadržava 512 blokova s najvišim rezultatom, a izjednačenja rješava najniži indeks, uz nepotpuni završni blok.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Izlaz.** Završni HC mixer bez injecta, `logits = W_lm_head · x`, pri čemu je `W_lm_head` odvojen od embeddinga.

**Aritmetika inferencije u Q8_0 (sažetak).** Prije svakog umnoška s Q8_0 matricom aktivacija se kvantizira u blokovima od 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, block keyevi indexera, `W_router` i `w_shared` su u FP16 pri izvođenju (posljednja dva spremljena su kao F32). PLE tablica je u IQ4_NL.

**Tokenizer.** NFC, regex pretokenizacija, GPT-2 mapa bajt→Unicode i BPE po rangu spajanja. Regex svaku znamenku odvaja u zaseban dio:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Mjerenja

**Gated DeltaNet**
- Medijan half-lifea 960 headova: 20.8 tokena iz težina i 10.8 do 12.3 na četiri teksta od 77 do 211 tokena.
- Zadržavanje u medijalnom headu nakon 20 tokena: 21% do 24% na tim tekstovima (same težine daju 51%).
- Udio readouta koji dolazi od 20 ili više tokena unatrag: 14% do 18%, naspram 47% do 55% u sparse attentionu, na tri teksta od najviše 99 tokena. Na tekstu od 211 tokena iz tablica: 18% i 64%.
- 25 headova ima statički λ ispod 0.01. U njih 24 value head koji dijeli isti QK zadržava više od 97% po tokenu. Nuliranje tih parova nije pogoršalo predikciju više od nasumične kontrole (odgovor se promijenio u 3 od 24 slučaja, isto kao kod nasumične).
- Energija conv1d kernela, uprosječena preko težina: q koncentrira 90% na lagu 0. k i v imaju 58% i 60% na lagu 1.

**Sparse attention**
- Retrieval headovi: vraćanje starog konteksta u 16 od 160 headova, svi od sloja 19 nadalje, podiže točnost na činjeničnim tokenima s 42.1% na 85.5% uz teacher forcing (najbolja od 3 nasumične skupine u istim slojevima: 66.9%). U slobodnom generiranju 15 od 36 sa samo tih 16, 34 od 36 sa svim headovima osim tih 16 i 36 od 36 sa svim headovima.
- Block indexer, ocijenjen na tekstovima ispod 2,048 pozicija, gdje još ništa ne odbacuje: 1/8 blokova obuhvaća 58.3% mase attentiona (oracle 68.2%, recency 30.8%, nasumično 11.0%). Isto rangiranje obuhvaća 50.6% četiri sloja unaprijed.

**MoE**
- 10,142 od 10,240 experta aktivirala su se na 10,500 tokena iz 37 tekstova.
- Top-8 preklapanje između uzastopnih tokena: 43.4%, srednja vrijednost 40 slojeva (29% do 52% po slojevima).
- Između susjednih slojeva 36% experta (medijan) ima podudaran router key, gotovo uvijek na drugom indeksu (9 od 3,199 uparenih parova ima isti indeks). To opada s udaljenošću: medijan je nula na 24 sloja ili više, uz 258 izoliranih parova.

**Hyper-connections**
- MoE write gate u stream 3 blizu je nule između slojeva 19 i 36 (srednja vrijednost 0.06, najveći mogući 2) i ponovno se otvara u slojevima 37 do 39 (1.20). Gate je očitan iz težina; koliko se stvarno upiše ovisi i o vektoru koji množi.

**PLE**
- Izravna projekcija value vektora kroz unembedding nije čitljiva: 775 pozicija, isto kao nasumična kontrola.
- Nuliranje `ple_key` spušta točne odgovore s 96 na 0 od 176. Nuliranje `ple_value`, s 96 na 16.

**Lens i atribucija**
- Tuned lens: top-1 je iznad onoga iz sloja 0 s 95% pouzdanosti od sloja 21 nadalje, s jasnom marginom od sloja 26. Polovica konačnog top-1 dosegne se na sloju 33, a polovica dobitka u odnosu na sloj 0 na sloju 34.
- Izravna logit atribucija: 82% apsolutnog izravnog učinka dolazi iz slojeva 31 do 39. To je atribucija zbrojena preko 48 promptova, a ne uzročni udio u odlukama.
- Ablacija 8 modula s najvišom atribucijom po putu mijenja argmax u 11 od 24 prompta. Nasumični moduli: 2 u 120 izvlačenja. Testirani su samo moduli koji djeluju na zadnjoj poziciji; 8 modula s ranijih pozicija nije nadmašilo izvlačenja.

**Embeddingi**
- 774 od 2,048 dimenzija unembeddinga imaju vršni token iznad nasumične kontrole (218 u embeddingu). Svaka znamenka od 1 do 9 poravnava se s vlastitom dimenzijom. To je poravnanje u težinama, a ne uzročni test.
- Prag perkolacije semantičke kategorije nalazi se blizu srednjeg kosinusa unutar kategorije + 0.025. To je empirijska prilagodba na 32 kategorije; ne otkriva mješavinu dviju tema.

**Numerička stabilnost**
- Perturbacija od 1 LSB u jednom sloju daje KL od 0.26 na sloju 0, 0.020 na sloju 21 i 0 nakon sloja 39. Slojevi 0 do 29 mjereni su na 1,019 tokena, slojevi 34 i 39 na 418.
- U tom pokretanju usmjeravanje je pojačava: kad su experti fiksirani, KL pada s 0.32 na 0.023.

## Datoteke

| Datoteka | Sadržaj |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hiperparametri, nazivi, oblici i dtypeovi |
| `tokenizer/tokenizer.gguf` | izvorni vokabular i spajanja, bajt po bajt |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | verzija čitljiva ljudima, s gubicima za tokene koji nisu valjani UTF-8 |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | kontrolni tokeni i chat template |
| `weights/moe_router_keys/` | 40 izvornih `ffn_gate_inp` tenzora |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` i `ssm_beta_alpha` iz 30 slojeva |
| `modules/modules.jsonl` | 11,593 modula s njihovim tenzorima; statistike težina za njih 11,310 |
| `tensor_roles.tsv` | uloga svakog tipa tenzora |
| `ssm/head_half_life.tsv` | statičko slabljenje 960 headova |
| `ssm/head_dynamics.tsv` | slabljenje, β, zadržavanje i starost readouta na tekstu od 211 tokena |
| `ssm/conv1d_lag_energy.tsv` | energija kernela po lagu |
| `attention/retrieval_heads.tsv` | oporavljeni KL po headu i rang-lista prva 32 |
| `attention/head_readout_age.tsv` | starost tokena koje čita svaki head |
| `attention/attention_patterns.json` | attention matrice 160 headova na jednoj rečenici |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | masa attentiona koju obuhvaća indexer |
| `moe/layer_summary.tsv` | statistike težina po sloju |
| `moe/expert_ffn_down_svd/` | SVD od `ffn_down`: rangovi i lijevi singularni vektori |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | distribucija težina i SQNR u INT8, INT4 i FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | tokeni koje svaki expert potiče i potiskuje te obrnuti indeks |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | učestalost aktivacije i preklapanje usmjeravanja |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | geometrija router keyeva i preklapanje potprostora upisa |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 podudarnih parova router keyeva među slojevima |
| `hyper_connections/stream_injection_gates.tsv` | srednji write gate po streamu |
| `hyper_connections/stream_norm_gain_rms.tsv` | norm gain po streamu, slojevi 19 do 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens i logit lens po sloju |
| `embeddings/basis_token_alignment.tsv` | tokeni poravnati sa svakom dimenzijom embeddinga i unembeddinga |
| `embeddings/semantic_cluster_percolation.tsv` | prag perkolacije 32 kategorije |
| `attribution/direct_logit_attribution.tsv` | izravni učinak i učinak po putu na logit marginu za 3,457 modula koji se pojavljuju u 48 promptova |
| `attribution/zero_ablation.tsv` | točni odgovori prije i poslije nuliranja svakog tipa tenzora |
| `numerics/lsb_perturbation_kl.tsv` | KL po sloju perturbiranom za 1 LSB |
