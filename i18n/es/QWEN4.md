[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · **Español** · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): arquitectura y mediciones

*Hecho por experimentación exploratoria: encontrarás analogías y nombres inventados junto a los términos técnicos. [Sobre el método](README.md#about-the-method)*

882 tensores, 48,992,961,024 bytes. Los índices de capa, head, expert y stream empiezan en 0.

## Arquitectura

| Componente | Configuración |
|---|---|
| Bloques | 40, en un patrón 3:1. Sparse attention en 3, 7, 11, …, 39 y Gated DeltaNet (linear attention) en los otros 30 |
| Residual | hyper-connections: 4 streams × d_model 2048 |
| HC mixer | low-rank 256, dos por bloque y uno antes de lm_head |
| Sparse attention | GQA: 16 query heads, 2 KV heads, d_head 256, output gating, QK-norm |
| Block indexer | 4 heads × 128, bloques de 4 tokens, top-512 bloques (2048 tokens). Activo a partir de 2,052 tokens según la regla del código; no medido en ese régimen |
| Gated DeltaNet | 32 value heads, 16 QK heads, estado de 128 × 128 por value head, conv1d causal con kernel 4 |
| MoE | 256 experts por bloque, top-8, más 1 expert compartido. SwiGLU, d_ff 512 |
| PLE | embedding de bigramas y trigramas con hash, inyectado solo en el bloque 1. 16 hash heads × 128 |
| RoPE | 64 dimensiones por head, θ = 10⁷ |
| Vocabulario | 248,320, BPE a nivel de byte |
| Límite de contexto (configurado) | 1,048,576 tokens |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]` replicado en los 4 streams.

**HC mixer** (antes de la atención/DeltaNet y antes del MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Tensores fusionados: `hc_*_down_inject` = 256 filas de `W_down` + 4 de `W_inject`.

**PLE** (bloque 1, antes del HC mixer). `c₀` = token actual, `c₁`, `c₂` = los anteriores. Un token ausente o un EOS anterior (248044) pasa a ser EOS, junto con todo lo más antiguo. Un EOS en el token actual no corta el historial. Aquí EOS es el id de límite propio del PLE, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, también el id de padding del tokenizer). El EOS del tokenizer es otro: 248046 (`<|im_end|>`).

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

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` y `size` están en `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). La tabla tiene 160,003,584 filas, de las cuales 160,003,086 caen dentro de los rangos del hash. Las últimas 498 son de relleno.

**Gated DeltaNet.** La value head `h` usa la QK head `h mod 16`. El estado inicial `S_h` es 0.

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

Tensores fusionados: `attn_qkv_gate` = 8192 filas QKV + 4096 filas de gate. `ssm_beta_alpha` = 32 filas de β y después 32 de α. Half-life estática (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** La query head `h` usa la KV head `⌊h/8⌋`. La salida de `W_q` va intercalada por head: 256 para la query, 256 para el gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE sobre los pares `(i, i+32)`, `i = 0..31`, ángulo `pos · θ^(−2i/64)`. Las demás dimensiones no se tocan.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Conserva los 512 bloques con mayor puntuación, con los empates resueltos por el índice más bajo, más el bloque final incompleto.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Salida.** HC mixer final sin inject, `logits = W_lm_head · x`, con `W_lm_head` separada del embedding.

**Aritmética de inferencia en Q8_0 (resumen).** Antes de cada producto con una matriz Q8_0, la activación se cuantiza en bloques de 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, las block keys del indexer, `W_router` y `w_shared` están en FP16 en tiempo de ejecución (los dos últimos se guardan como F32). La tabla PLE está en IQ4_NL.

**Tokenizer.** NFC, pretokenización con regex, el mapa byte→Unicode de GPT-2 y BPE por rango de merge. La regex separa cada dígito en una pieza propia:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Mediciones

**Gated DeltaNet**
- Half-life mediana de las 960 heads: 20.8 tokens según los pesos y de 10.8 a 12.3 en cuatro textos de 77 a 211 tokens.
- Retención en la head mediana después de 20 tokens: 21% a 24% en esos textos (los pesos por sí solos dan 51%).
- Parte del readout que viene de 20 o más tokens atrás: 14% a 18%, frente a 47% a 55% en la sparse attention, en tres textos de hasta 99 tokens. En el texto de 211 tokens de las tablas: 18% y 64%.
- 25 heads tienen un λ estático por debajo de 0.01. En 24 de ellas, la value head que comparte la misma QK retiene más del 97% por token. Poner estos pares en cero no degradó la predicción más allá del control aleatorio (la respuesta cambió en 3 de 24 casos, igual que con el azar).
- Energía del kernel de la conv1d, promediada sobre los pesos: q concentra el 90% en lag 0. k y v tienen 58% y 60% en lag 1.

**Sparse attention**
- Retrieval heads: devolver el contexto antiguo a 16 de las 160 heads, todas de la capa 19 en adelante, sube la precisión en tokens factuales de 42.1% a 85.5% con teacher forcing (mejor de 3 grupos aleatorios en las mismas capas: 66.9%). En generación libre, 15 de 36 con esas 16 solas, 34 de 36 con todas las heads menos esas 16 y 36 de 36 con todas las heads.
- Block indexer, puntuado en textos de menos de 2,048 posiciones, donde todavía no descarta nada: 1/8 de los bloques capta el 58.3% de la masa de atención (oráculo 68.2%, recencia 30.8%, aleatorio 11.0%). El mismo ranking capta el 50.6% cuatro capas más adelante.

**MoE**
- 10,142 de los 10,240 experts se activaron en 10,500 tokens de 37 textos.
- Solapamiento del top-8 entre tokens consecutivos: 43.4%, media de las 40 capas (29% a 52% según la capa).
- Entre capas contiguas, el 36% de los experts (mediana) tiene una router key coincidente, casi siempre en un índice distinto (9 de los 3,199 pares coincidentes comparten el índice). Esto cae con la distancia: mediana cero a partir de 24 capas, con 258 pares aislados.

**Hyper-connections**
- El gate de escritura del MoE hacia el stream 3 está cerca de cero entre las capas 19 y 36 (media 0.06, máximo posible 2) y vuelve a abrirse de la 37 a la 39 (1.20). El gate se lee de los pesos; lo que realmente se escribe depende también del vector al que multiplica.

**PLE**
- La proyección directa del vector value a través del unembedding no es legible: 775 posiciones, igual que el control aleatorio.
- Poner en cero `ple_key` hace pasar las respuestas correctas de 96 a 0 de 176. Poner en cero `ple_value`, de 96 a 16.

**Lens y atribución**
- Tuned lens: su top-1 está por encima del de la capa 0 con 95% de confianza a partir de la capa 21, con un margen claro a partir de la capa 26. La mitad del top-1 final se alcanza en la capa 33, y la mitad de la ganancia sobre la capa 0 en la capa 34.
- Direct logit attribution: el 82% del efecto directo absoluto viene de las capas 31 a 39. Esto es atribución sumada sobre 48 prompts, no la parte causal de las decisiones.
- La ablación de los 8 módulos con mayor path attribution cambia el argmax en 11 de 24 prompts. Módulos al azar: 2 en 120 sorteos. Solo se probaron módulos que actúan en la última posición; 8 módulos de posiciones anteriores no superaron a los sorteos.

**Embeddings**
- 774 de las 2,048 dimensiones del unembedding tienen un pico de token por encima del control aleatorio (218 en el embedding). Cada dígito del 1 al 9 se alinea con una dimensión propia. Esto es alineamiento en los pesos, no una prueba causal.
- El umbral de percolación de una categoría semántica queda cerca del coseno medio intracategoría + 0.025. Es un ajuste empírico sobre 32 categorías; no detecta una mezcla de dos temas.

**Estabilidad numérica**
- Perturbar 1 LSB en una capa da una KL de 0.26 en la capa 0, 0.020 en la capa 21 y 0 después de la capa 39. Las capas 0 a 29 se midieron en 1,019 tokens, las capas 34 y 39 en 418.
- En esa ejecución, el routing lo amplifica: con los experts fijos, la KL baja de 0.32 a 0.023.

## Archivos

| Archivo | Contenido |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hiperparámetros, nombres, shapes y dtypes |
| `tokenizer/tokenizer.gguf` | vocabulario y merges originales, byte por byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | versión legible, con pérdida en los tokens que no son UTF-8 válido |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | tokens de control y chat template |
| `weights/moe_router_keys/` | los 40 tensores `ffn_gate_inp` originales |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` y `ssm_beta_alpha` de las 30 capas |
| `modules/modules.jsonl` | 11,593 módulos con sus tensores; estadísticas de pesos para 11,310 de ellos |
| `tensor_roles.tsv` | función de cada tipo de tensor |
| `ssm/head_half_life.tsv` | decaimiento estático de las 960 heads |
| `ssm/head_dynamics.tsv` | decaimiento, β, retención y edad del readout en un texto de 211 tokens |
| `ssm/conv1d_lag_energy.tsv` | energía del kernel por lag |
| `attention/retrieval_heads.tsv` | KL recuperada por head y ranking de las 32 primeras |
| `attention/head_readout_age.tsv` | edad de los tokens que lee cada head |
| `attention/attention_patterns.json` | matrices de atención de las 160 heads sobre una frase |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | masa de atención captada por el indexer |
| `moe/layer_summary.tsv` | estadísticas de pesos por capa |
| `moe/expert_ffn_down_svd/` | SVD de `ffn_down`: rangos y vectores singulares izquierdos |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | distribución de pesos y SQNR en INT8, INT4 y FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | tokens que cada expert promueve y suprime, y el índice inverso |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | frecuencia de activación y solapamiento del routing |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | geometría de las router keys y solapamiento de los subespacios de escritura |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 pares de router keys coincidentes entre capas |
| `hyper_connections/stream_injection_gates.tsv` | gate de escritura medio por stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | ganancia de norma por stream, capas 19 a 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens y logit lens por capa |
| `embeddings/basis_token_alignment.tsv` | tokens alineados con cada dimensión del embedding y del unembedding |
| `embeddings/semantic_cluster_percolation.tsv` | umbral de percolación de 32 categorías |
| `attribution/direct_logit_attribution.tsv` | efecto directo y por caminos sobre el margen de logits de los 3,457 módulos que aparecen en los 48 prompts |
| `attribution/zero_ablation.tsv` | respuestas correctas antes y después de poner en cero cada tipo de tensor |
| `numerics/lsb_perturbation_kl.tsv` | KL por capa perturbada en 1 LSB |
