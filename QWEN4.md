**English** · [中文](i18n/zh/QWEN4.md) · [हिन्दी](i18n/hi/QWEN4.md) · [Español](i18n/es/QWEN4.md) · [العربية](i18n/ar/QWEN4.md) · [Português](i18n/pt/QWEN4.md) · [Hrvatski](i18n/hr/QWEN4.md) · [Български](i18n/bg/QWEN4.md) · [Italiano](i18n/it/QWEN4.md) · [Deutsch](i18n/de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): architecture and measurements

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](README.md#about-the-method)*

882 tensors, 48,992,961,024 bytes. Layer, head, expert and stream indices start at 0.

## Architecture

| Component | Configuration |
|---|---|
| Blocks | 40, in a 3:1 pattern. Sparse attention at 3, 7, 11, …, 39 and Gated DeltaNet (linear attention) in the other 30 |
| Residual | hyper-connections: 4 streams × d_model 2048 |
| HC mixer | low-rank 256, two per block and one before the lm_head |
| Sparse attention | GQA: 16 query heads, 2 KV heads, d_head 256, output gating, QK-norm |
| Block indexer | 4 heads × 128, blocks of 4 tokens, top-512 blocks (2048 tokens). Active from 2,052 tokens by the rule in the code; not measured in that regime |
| Gated DeltaNet | 32 value heads, 16 QK heads, 128 × 128 state per value head, causal conv1d with kernel 4 |
| MoE | 256 experts per block, top-8, plus 1 shared expert. SwiGLU, d_ff 512 |
| PLE | hashed bigram and trigram embedding, injected only in block 1. 16 hash heads × 128 |
| RoPE | 64 dimensions per head, θ = 10⁷ |
| Vocabulary | 248,320, byte-level BPE |
| Context limit (configured) | 1,048,576 tokens |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]` replicated across the 4 streams.

**HC mixer** (before the attention/DeltaNet and before the MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Fused tensors: `hc_*_down_inject` = 256 rows of `W_down` + 4 of `W_inject`.

**PLE** (block 1, before the HC mixer). `c₀` = current token, `c₁`, `c₂` = previous ones. A missing token or a previous EOS (248044) becomes EOS, along with everything older. An EOS at the current token does not cut the history. Here EOS is the PLE's own boundary id, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, also the tokenizer's padding id). The tokenizer's EOS is another one: 248046 (`<|im_end|>`).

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

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` and `size` are in `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). The table has 160,003,584 rows, of which 160,003,086 fall inside the hash ranges. The last 498 are padding.

**Gated DeltaNet.** Value head `h` uses QK head `h mod 16`. Initial state `S_h` is 0.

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

Fused tensors: `attn_qkv_gate` = 8192 QKV rows + 4096 gate rows. `ssm_beta_alpha` = 32 rows of β, then 32 of α. Static half-life (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** Query head `h` uses KV head `⌊h/8⌋`. The output of `W_q` is interleaved per head: 256 for the query, 256 for the gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE on the pairs `(i, i+32)`, `i = 0..31`, angle `pos · θ^(−2i/64)`. The other dimensions are untouched.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Keeps the 512 highest-scoring blocks, ties broken by the lowest index, plus the incomplete final block.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Output.** Final HC mixer without inject, `logits = W_lm_head · x`, with `W_lm_head` separate from the embedding.

**Inference arithmetic in Q8_0 (summary).** Before each product with a Q8_0 matrix, the activation is quantized in blocks of 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, indexer block keys, `W_router` and `w_shared` are in FP16 at run time (the last two are stored as F32). The PLE table is in IQ4_NL.

**Tokenizer.** NFC, regex pre-tokenization, the GPT-2 byte→Unicode map and BPE by merge rank. The regex splits each digit into a piece of its own:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Measurements

**Gated DeltaNet**
- Median half-life of the 960 heads: 20.8 tokens from the weights and 10.8 to 12.3 on four texts of 77 to 211 tokens.
- Retention in the median head after 20 tokens: 21% to 24% on those texts (the weights alone give 51%).
- Share of the readout coming from 20 or more tokens back: 14% to 18%, against 47% to 55% in the sparse attention, on three texts of up to 99 tokens. On the 211-token text of the tables: 18% and 64%.
- 25 heads have a static λ below 0.01. In 24 of them, the value head sharing the same QK retains more than 97% per token. Zeroing these pairs did not degrade prediction beyond the random control (the answer changed in 3 of 24 cases, the same as random).
- Conv1d kernel energy, averaged over the weights: q concentrates 90% at lag 0. k and v have 58% and 60% at lag 1.

**Sparse attention**
- Retrieval heads: giving the old context back to 16 of the 160 heads, all from layer 19 onwards, raises accuracy on factual tokens from 42.1% to 85.5% with teacher forcing (best of 3 random groups in the same layers: 66.9%). In free generation, 15 of 36 with those 16 alone, 34 of 36 with all heads except those 16, and 36 of 36 with all heads.
- Block indexer, scored on texts below 2,048 positions, where it does not discard anything yet: 1/8 of the blocks captures 58.3% of the attention mass (oracle 68.2%, recency 30.8%, random 11.0%). The same ranking captures 50.6% four layers ahead.

**MoE**
- 10,142 of the 10,240 experts activated over 10,500 tokens from 37 texts.
- Top-8 overlap between consecutive tokens: 43.4%, mean of the 40 layers (29% to 52% by layer).
- Between adjacent layers, 36% of the experts (median) have a matching router key, almost always at a different index (9 of the 3,199 matched pairs share the index). This falls with distance: median zero at 24 layers or more, with 258 isolated pairs.

**Hyper-connections**
- The MoE write gate into stream 3 is close to zero between layers 19 and 36 (mean 0.06, maximum possible 2) and opens again in 37 to 39 (1.20). The gate is read from the weights; what is actually written also depends on the vector it multiplies.

**PLE**
- The direct projection of the value vector through the unembedding is not readable: 775 positions, same as the random control.
- Zeroing `ple_key` takes the right answers from 96 to 0 of 176. Zeroing `ple_value`, from 96 to 16.

**Lens and attribution**
- Tuned lens: top-1 is above that of layer 0 with 95% confidence from layer 21 on, with a clear margin from layer 26. Half of the final top-1 is reached at layer 33, and half of the gain over layer 0 at layer 34.
- Direct logit attribution: 82% of the absolute direct effect comes from layers 31 to 39. This is attribution summed over 48 prompts, not the causal share of the decisions.
- Ablating the 8 modules with the highest path attribution changes the argmax in 11 of 24 prompts. Random modules: 2 in 120 draws. Only modules acting at the last position were tested; 8 modules from earlier positions did not beat the draws.

**Embeddings**
- 774 of the 2,048 unembedding dimensions have a token peak above the random control (218 in the embedding). Each digit from 1 to 9 lines up with a dimension of its own. This is alignment in the weights, not a causal test.
- The percolation threshold of a semantic category sits close to the mean intra-category cosine + 0.025. It is an empirical fit on 32 categories; it does not detect a mix of two themes.

**Numerical stability**
- Perturbing 1 LSB in one layer gives a KL of 0.26 at layer 0, 0.020 at layer 21 and 0 after layer 39. Layers 0 to 29 were measured on 1,019 tokens, layers 34 and 39 on 418.
- In that run, routing amplifies it: with the experts held fixed, the KL drops from 0.32 to 0.023.

## Files

| File | Content |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hyperparameters, names, shapes and dtypes |
| `tokenizer/tokenizer.gguf` | original vocabulary and merges, byte for byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | human-readable version, lossy for tokens that are not valid UTF-8 |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | control tokens and chat template |
| `weights/moe_router_keys/` | the 40 original `ffn_gate_inp` tensors |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` and `ssm_beta_alpha` of the 30 layers |
| `modules/modules.jsonl` | 11,593 modules with their tensors; weight statistics for 11,310 of them |
| `modules/tensor_roles.tsv` | role of each tensor type |
| `ssm/head_half_life.tsv` | static decay of the 960 heads |
| `ssm/head_dynamics.tsv` | decay, β, retention and readout age on a 211-token text |
| `ssm/conv1d_lag_energy.tsv` | kernel energy by lag |
| `attention/retrieval_heads.tsv` | KL recovered per head and ranking of the top 32 |
| `attention/head_readout_age.tsv` | age of the tokens read by each head |
| `attention/attention_patterns.json` | attention matrices of the 160 heads on one sentence |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | attention mass captured by the indexer |
| `moe/layer_summary.tsv` | weight statistics per layer |
| `moe/expert_ffn_down_svd/` | SVD of `ffn_down`: ranks and left singular vectors |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | weight distribution and SQNR in INT8, INT4 and FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | tokens promoted and suppressed by each expert, and the reverse index |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | activation frequency and routing overlap |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | router key geometry and write-subspace overlap |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 matching router key pairs across layers |
| `hyper_connections/stream_injection_gates.tsv` | mean write gate per stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | norm gain per stream, layers 19 to 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens and logit lens per layer |
| `embeddings/basis_token_alignment.tsv` | tokens aligned with each embedding and unembedding dimension |
| `embeddings/semantic_cluster_percolation.tsv` | percolation threshold of 32 categories |
| `attribution/direct_logit_attribution.tsv` | direct and path effect on the logit margin of the 3,457 modules that appear in the 48 prompts |
| `attribution/zero_ablation.tsv` | correct answers before and after zeroing each tensor type |
| `numerics/lsb_perturbation_kl.tsv` | KL per layer perturbed by 1 LSB |
