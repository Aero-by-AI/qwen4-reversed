[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · **Deutsch**

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): Architektur und Messungen

*Durch exploratives Experimentieren entstanden: Neben den Fachbegriffen stehen Analogien und erfundene Namen. [Zur Methode](README.md#about-the-method)*

882 Tensoren, 48,992,961,024 Bytes. Die Indizes für Layer, Head, Expert und Stream beginnen bei 0.

## Architektur

| Komponente | Konfiguration |
|---|---|
| Blöcke | 40, im Muster 3:1. Sparse Attention in 3, 7, 11, …, 39 und Gated DeltaNet (lineare Attention) in den übrigen 30 |
| Residual | Hyper-Connections: 4 Streams × d_model 2048 |
| HC mixer | Low-Rank 256, zwei pro Block und einer vor dem lm_head |
| Sparse Attention | GQA: 16 Query-Heads, 2 KV-Heads, d_head 256, Output-Gating, QK-norm |
| Block-Indexer | 4 Heads × 128, Blöcke aus 4 Token, Top-512 Blöcke (2048 Token). Aktiv ab 2,052 Token nach der Regel im Code; in diesem Bereich nicht gemessen |
| Gated DeltaNet | 32 Value-Heads, 16 QK-Heads, 128 × 128 State pro Value-Head, kausale conv1d mit Kernel 4 |
| MoE | 256 Experts pro Block, Top-8, plus 1 Shared Expert. SwiGLU, d_ff 512 |
| PLE | gehashtes Bigramm- und Trigramm-Embedding, nur in Block 1 injiziert. 16 Hash-Heads × 128 |
| RoPE | 64 Dimensionen pro Head, θ = 10⁷ |
| Vokabular | 248,320, BPE auf Byte-Ebene |
| Kontextlimit (konfiguriert) | 1,048,576 Token |

## Forward Pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]`, auf die 4 Streams repliziert.

**HC mixer** (vor der Attention/DeltaNet und vor dem MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Zusammengefügte Tensoren: `hc_*_down_inject` = 256 Zeilen von `W_down` + 4 von `W_inject`.

**PLE** (Block 1, vor dem HC mixer). `c₀` = aktuelles Token, `c₁`, `c₂` = vorherige. Ein fehlendes Token oder ein vorheriges EOS (248044) wird zu EOS, ebenso alles Ältere. Ein EOS im aktuellen Token schneidet die Historie nicht ab. EOS ist hier die eigene Grenz-ID des PLE, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, zugleich die Padding-ID des Tokenizers). Das EOS des Tokenizers ist ein anderes: 248046 (`<|im_end|>`).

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

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` und `size` stehen in `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). Die Tabelle hat 160,003,584 Zeilen, davon fallen 160,003,086 in die Hash-Bereiche. Die letzten 498 sind Padding.

**Gated DeltaNet.** Value-Head `h` verwendet QK-Head `h mod 16`. Der Anfangszustand `S_h` ist 0.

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

Zusammengefügte Tensoren: `attn_qkv_gate` = 8192 QKV-Zeilen + 4096 Gate-Zeilen. `ssm_beta_alpha` = 32 Zeilen β, dann 32 Zeilen α. Statische Half-life (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse Attention.** Query-Head `h` verwendet KV-Head `⌊h/8⌋`. Die Ausgabe von `W_q` ist pro Head verschachtelt: 256 für die Query, 256 für das Gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE auf den Paaren `(i, i+32)`, `i = 0..31`, Winkel `pos · θ^(−2i/64)`. Die übrigen Dimensionen bleiben unverändert.

**Block-Indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Behält die 512 Blöcke mit dem höchsten Score, bei Gleichstand gewinnt der niedrigste Index, dazu den unvollständigen letzten Block.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Ausgabe.** Abschließender HC mixer ohne Inject, `logits = W_lm_head · x`, wobei `W_lm_head` vom Embedding getrennt ist.

**Inferenzarithmetik in Q8_0 (Zusammenfassung).** Vor jedem Produkt mit einer Q8_0-Matrix wird die Aktivierung in Blöcken von 32 quantisiert: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, die Block-Keys des Indexers, `W_router` und `w_shared` liegen zur Laufzeit in FP16 vor (die letzten beiden sind als F32 gespeichert). Die PLE-Tabelle liegt in IQ4_NL vor.

**Tokenizer.** NFC, Regex-Pre-Tokenization, die Byte→Unicode-Abbildung von GPT-2 und BPE nach Merge-Rang. Die Regex trennt jede Ziffer als eigenes Stück ab:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Messungen

**Gated DeltaNet**
- Median der Half-life der 960 Heads: 20.8 Token aus den Gewichten und 10.8 bis 12.3 auf vier Texten mit 77 bis 211 Token.
- Retention im Median-Head nach 20 Token: 21% bis 24% auf diesen Texten (die Gewichte allein ergeben 51%).
- Anteil des Readouts, der von 20 oder mehr Token zurück stammt: 14% bis 18%, gegenüber 47% bis 55% in der Sparse Attention, auf drei Texten mit bis zu 99 Token. Auf dem Text mit 211 Token aus den Tabellen: 18% und 64%.
- 25 Heads haben ein statisches λ unter 0.01. Bei 24 davon behält der Value-Head, der dasselbe QK teilt, mehr als 97% pro Token. Das Nullsetzen dieser Paare hat die Vorhersage nicht über die Zufallskontrolle hinaus verschlechtert (die Antwort änderte sich in 3 von 24 Fällen, wie beim Zufall).
- Kernel-Energie der conv1d, über die Gewichte gemittelt: q konzentriert 90% auf Lag 0. k und v haben 58% und 60% auf Lag 1.

**Sparse Attention**
- Retrieval Heads: Gibt man den alten Kontext an 16 der 160 Heads zurück, alle ab Layer 19, steigt die Genauigkeit auf Fakten-Token mit Teacher Forcing von 42.1% auf 85.5% (beste von 3 zufälligen Gruppen in denselben Layern: 66.9%). Bei freier Generierung 15 von 36 mit diesen 16 allein, 34 von 36 mit allen Heads außer diesen 16 und 36 von 36 mit allen Heads.
- Block-Indexer, bewertet auf Texten unter 2,048 Positionen, wo er noch nichts verwirft: 1/8 der Blöcke erfasst 58.3% der Attention-Masse (Oracle 68.2%, Recency 30.8%, Zufall 11.0%). Dasselbe Ranking erfasst vier Layer voraus 50.6%.

**MoE**
- 10,142 der 10,240 Experts wurden über 10,500 Token aus 37 Texten aktiviert.
- Top-8-Überlappung zwischen aufeinanderfolgenden Token: 43.4%, Mittel der 40 Layer (29% bis 52% je nach Layer).
- Zwischen benachbarten Layern haben 36% der Experts (Median) einen passenden Router-Key, fast immer an einem anderen Index (9 der 3,199 gematchten Paare haben denselben Index). Das nimmt mit dem Abstand ab: Median null ab 24 Layern Abstand, mit 258 isolierten Paaren.

**Hyper-Connections**
- Das Schreib-Gate des MoE in Stream 3 liegt zwischen den Layern 19 und 36 nahe null (Mittel 0.06, maximal möglich 2) und öffnet sich in 37 bis 39 wieder (1.20). Das Gate wird aus den Gewichten gelesen; was tatsächlich geschrieben wird, hängt auch von dem Vektor ab, mit dem es multipliziert wird.

**PLE**
- Die direkte Projektion des Value-Vektors durch das Unembedding ist nicht lesbar: 775 Positionen, genauso wie bei der Zufallskontrolle.
- Das Nullsetzen von `ple_key` bringt die richtigen Antworten von 96 auf 0 von 176. Das Nullsetzen von `ple_value` von 96 auf 16.

**Lens und Attribution**
- Tuned lens: top-1 liegt ab Layer 21 mit 95% Konfidenz über dem von Layer 0, mit deutlichem Abstand ab Layer 26. Die Hälfte des finalen top-1 ist bei Layer 33 erreicht, die Hälfte des Zugewinns gegenüber Layer 0 bei Layer 34.
- Direct Logit Attribution: 82% des absoluten direkten Effekts stammen aus den Layern 31 bis 39. Das ist Attribution, über 48 Prompts summiert, nicht der kausale Anteil an den Entscheidungen.
- Die Ablation der 8 Module mit der höchsten Path Attribution ändert den argmax in 11 von 24 Prompts. Zufällige Module: 2 in 120 Ziehungen. Getestet wurden nur Module, die an der letzten Position wirken; 8 Module aus früheren Positionen schlugen die Ziehungen nicht.

**Embeddings**
- 774 der 2,048 Unembedding-Dimensionen haben einen Token-Peak über der Zufallskontrolle (218 im Embedding). Jede Ziffer von 1 bis 9 richtet sich an einer eigenen Dimension aus. Das ist eine Ausrichtung in den Gewichten, kein kausaler Test.
- Die Perkolationsschwelle einer semantischen Kategorie liegt nahe beim mittleren Kosinus innerhalb der Kategorie + 0.025. Das ist eine empirische Anpassung über 32 Kategorien; sie erkennt keine Mischung aus zwei Themen.

**Numerische Stabilität**
- Eine Störung um 1 LSB in einem Layer ergibt eine KL von 0.26 bei Layer 0, 0.020 bei Layer 21 und 0 nach Layer 39. Die Layer 0 bis 29 wurden auf 1,019 Token gemessen, die Layer 34 und 39 auf 418.
- In diesem Lauf verstärkt das Routing sie: Bei festgehaltenen Experts sinkt die KL von 0.32 auf 0.023.

## Dateien

| Datei | Inhalt |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | Hyperparameter, Namen, Shapes und Dtypes |
| `tokenizer/tokenizer.gguf` | originales Vokabular und Merges, Byte für Byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | menschenlesbare Version, verlustbehaftet bei Token, die kein gültiges UTF-8 sind |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | Steuer-Token und Chat-Template |
| `weights/moe_router_keys/` | die 40 originalen `ffn_gate_inp`-Tensoren |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` und `ssm_beta_alpha` der 30 Layer |
| `modules/modules.jsonl` | 11,593 Module mit ihren Tensoren; Gewichtsstatistiken für 11,310 davon |
| `tensor_roles.tsv` | Rolle jedes Tensortyps |
| `ssm/head_half_life.tsv` | statischer Zerfall der 960 Heads |
| `ssm/head_dynamics.tsv` | Zerfall, β, Retention und Readout-Alter auf einem Text mit 211 Token |
| `ssm/conv1d_lag_energy.tsv` | Kernel-Energie nach Lag |
| `attention/retrieval_heads.tsv` | pro Head zurückgewonnene KL und Rangliste der besten 32 |
| `attention/head_readout_age.tsv` | Alter der von jedem Head gelesenen Token |
| `attention/attention_patterns.json` | Attention-Matrizen der 160 Heads auf einem Satz |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | vom Indexer erfasste Attention-Masse |
| `moe/layer_summary.tsv` | Gewichtsstatistiken pro Layer |
| `moe/expert_ffn_down_svd/` | SVD von `ffn_down`: Ränge und linke Singulärvektoren |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | Gewichtsverteilung und SQNR in INT8, INT4 und FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | von jedem Expert verstärkte und unterdrückte Token sowie der inverse Index |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | Aktivierungshäufigkeit und Routing-Überlappung |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | Geometrie der Router-Keys und Überlappung der Schreib-Unterräume |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 passende Router-Key-Paare über Layer hinweg |
| `hyper_connections/stream_injection_gates.tsv` | mittleres Schreib-Gate pro Stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | Norm-Gain pro Stream, Layer 19 bis 39 |
| `lens/tuned_lens_by_layer.tsv` | Tuned lens und Logit lens pro Layer |
| `embeddings/basis_token_alignment.tsv` | Token, die an jeder Embedding- und Unembedding-Dimension ausgerichtet sind |
| `embeddings/semantic_cluster_percolation.tsv` | Perkolationsschwelle von 32 Kategorien |
| `attribution/direct_logit_attribution.tsv` | direkter Effekt und Pfadeffekt auf die Logit-Margin für die 3,457 Module, die in den 48 Prompts vorkommen |
| `attribution/zero_ablation.tsv` | korrekte Antworten vor und nach dem Nullsetzen jedes Tensortyps |
| `numerics/lsb_perturbation_kl.tsv` | KL pro um 1 LSB gestörtem Layer |
