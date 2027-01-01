[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · **हिन्दी** · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): architecture और माप

*अन्वेषणात्मक प्रयोग से बना: तकनीकी शब्दों के साथ उपमाएँ और गढ़े हुए नाम मिलेंगे। [विधि के बारे में](README.md#about-the-method)*

882 tensors, 48,992,961,024 bytes। layer, head, expert और stream के indices 0 से शुरू होते हैं।

## Architecture

| Component | Configuration |
|---|---|
| Blocks | 40, 3:1 के pattern में। 3, 7, 11, …, 39 पर sparse attention और बाकी 30 में Gated DeltaNet (linear attention) |
| Residual | hyper-connections: 4 streams × d_model 2048 |
| HC mixer | low-rank 256, हर block में दो और lm_head से पहले एक |
| Sparse attention | GQA: 16 query heads, 2 KV heads, d_head 256, output gating, QK-norm |
| Block indexer | 4 heads × 128, 4 tokens के blocks, top-512 blocks (2048 tokens)। code के नियम के अनुसार 2,052 tokens से सक्रिय; उस स्थिति में मापा नहीं गया |
| Gated DeltaNet | 32 value heads, 16 QK heads, हर value head पर 128 × 128 state, kernel 4 वाला causal conv1d |
| MoE | हर block में 256 experts, top-8, साथ में 1 shared expert। SwiGLU, d_ff 512 |
| PLE | hashed bigram और trigram embedding, सिर्फ़ block 1 में inject होती है। 16 hash heads × 128 |
| RoPE | हर head पर 64 dimensions, θ = 10⁷ |
| Vocabulary | 248,320, byte-level BPE |
| Context की सीमा (configured) | 1,048,576 tokens |

## Forward pass

`σ` = sigmoid। `SiLU(x) = x·σ(x)`। `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`। `L2(x) = x / √(Σx² + ε)`। `ε = 10⁻⁶`।

**Embedding.** `E[token]` को 4 streams में दोहराया जाता है।

**HC mixer** (attention/DeltaNet से पहले और MoE से पहले)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Fused tensors: `hc_*_down_inject` = `W_down` की 256 rows + `W_inject` की 4 rows।

**PLE** (block 1, HC mixer से पहले)। `c₀` = मौजूदा token, `c₁`, `c₂` = पिछले tokens। कोई token गायब हो या पिछला token EOS (248044) हो, तो वह और उससे पुराने सभी EOS बन जाते हैं। मौजूदा token पर EOS होने से history नहीं कटती। यहाँ EOS, PLE की अपनी boundary id है, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, जो tokenizer की padding id भी है)। Tokenizer का EOS अलग है: 248046 (`<|im_end|>`)।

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

`m = (23703573157769, 20109073645365, 8052911324071)`। `offset` और `size` `config/gguf_metadata.json` में हैं (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`)। table में 160,003,584 rows हैं, जिनमें से 160,003,086 hash ranges के अंदर आती हैं। आखिरी 498 padding हैं।

**Gated DeltaNet.** value head `h`, QK head `h mod 16` का इस्तेमाल करता है। शुरुआती state `S_h`, 0 है।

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

Fused tensors: `attn_qkv_gate` = 8192 QKV rows + 4096 gate rows। `ssm_beta_alpha` = β की 32 rows, फिर α की 32। Static half-life (α = 0): `ln 2 / (−A · softplus(dt))`।

**Sparse attention.** query head `h`, KV head `⌊h/8⌋` का इस्तेमाल करता है। `W_q` का output हर head के हिसाब से interleaved है: 256 query के लिए, 256 gate के लिए।

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE जोड़ों `(i, i+32)`, `i = 0..31` पर लगता है, angle `pos · θ^(−2i/64)`। बाकी dimensions को छुआ नहीं जाता।

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

सबसे ऊँचे score वाले 512 blocks रखता है, बराबरी होने पर सबसे छोटा index जीतता है, और साथ में आखिरी अधूरा block भी रखता है।

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Output.** बिना inject वाला आखिरी HC mixer, `logits = W_lm_head · x`, जहाँ `W_lm_head` embedding से अलग है।

**Q8_0 में inference का arithmetic (सारांश).** किसी Q8_0 matrix के साथ हर गुणा से पहले activation को 32 के blocks में quantize किया जाता है: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`। KV, indexer की block keys, `W_router` और `w_shared` run time पर FP16 में होते हैं (आखिरी दो F32 के रूप में stored हैं)। PLE table IQ4_NL में है।

**Tokenizer.** NFC, regex pre-tokenization, GPT-2 का byte→Unicode map और merge rank के हिसाब से BPE। Regex हर अंक को उसके अपने अलग piece में बाँटता है:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## माप

**Gated DeltaNet**
- 960 heads की median half-life: weights से 20.8 tokens और 77 से 211 tokens के चार texts पर 10.8 से 12.3।
- median head में 20 tokens के बाद retention: उन texts पर 21% से 24% (सिर्फ़ weights से 51% मिलता है)।
- readout का 20 या उससे ज़्यादा tokens पीछे से आने वाला हिस्सा: 14% से 18%, जबकि sparse attention में 47% से 55%, 99 tokens तक के तीन texts पर। tables वाले 211-token के text पर: 18% और 64%।
- 25 heads का static λ 0.01 से कम है। उनमें से 24 में, वही QK साझा करने वाला value head प्रति token 97% से ज़्यादा बनाए रखता है। इन जोड़ों को शून्य करने से prediction random control से ज़्यादा खराब नहीं हुई (24 में से 3 मामलों में जवाब बदला, random जितना ही)।
- Conv1d kernel energy, weights पर औसत: q का 90% lag 0 पर केंद्रित है। k और v का 58% और 60% lag 1 पर है।

**Sparse attention**
- Retrieval heads: पुराना context 160 में से 16 heads को वापस देने पर, जो सभी layer 19 या उसके बाद के हैं, teacher forcing के साथ तथ्य वाले tokens पर accuracy 42.1% से 85.5% हो जाती है (उन्हीं layers के 3 random समूहों में सबसे अच्छा: 66.9%)। free generation में सिर्फ़ उन 16 के साथ 36 में से 15, उन 16 को छोड़ बाकी सभी heads के साथ 36 में से 34, और सभी heads के साथ 36 में से 36।
- Block indexer, 2,048 positions से छोटे texts पर आँका गया, जहाँ यह अभी कुछ discard नहीं करता: 1/8 blocks, attention mass का 58.3% पकड़ते हैं (oracle 68.2%, recency 30.8%, random 11.0%)। यही ranking चार layers आगे 50.6% पकड़ती है।

**MoE**
- 37 texts के 10,500 tokens पर 10,240 में से 10,142 experts सक्रिय हुए।
- लगातार tokens के बीच Top-8 overlap: 43.4%, 40 layers का mean (layer के हिसाब से 29% से 52%)।
- पड़ोसी layers के बीच, 36% experts (median) की मिलती-जुलती router key होती है, लगभग हमेशा किसी दूसरे index पर (3,199 मिलते-जुलते जोड़ों में से 9 का index एक ही है)। यह दूरी के साथ घटता है: 24 या उससे ज़्यादा layers पर median शून्य, और 258 अलग-थलग जोड़े।

**Hyper-connections**
- layers 19 से 36 के बीच stream 3 में MoE का write gate शून्य के करीब है (mean 0.06, अधिकतम संभव 2) और 37 से 39 में फिर खुलता है (1.20)। Gate weights से पढ़ा गया है; असल में क्या लिखा जाता है, यह उस vector पर भी निर्भर है जिससे वह गुणा होता है।

**PLE**
- unembedding के ज़रिए value vector का सीधा projection पढ़ा नहीं जा सकता: 775 positions, random control जितना ही।
- `ple_key` को शून्य करने पर सही जवाब 176 में से 96 से 0 रह जाते हैं। `ple_value` को शून्य करने पर, 96 से 16।

**Lens और attribution**
- Tuned lens: layer 21 से आगे top-1, 95% confidence के साथ layer 0 वाले से ऊपर है, और layer 26 से साफ़ अंतर के साथ। अंतिम top-1 का आधा layer 33 पर हासिल होता है, और layer 0 के ऊपर के gain का आधा layer 34 पर।
- Direct logit attribution: कुल absolute direct effect का 82% layers 31 से 39 से आता है। यह 48 prompts पर जोड़ा गया attribution है, फ़ैसलों में causal हिस्सा नहीं।
- सबसे ऊँचे path attribution वाले 8 modules को ablate करने पर 24 में से 11 prompts में argmax बदल जाता है। Random modules: 120 draws में 2। सिर्फ़ आखिरी position पर काम करने वाले modules जाँचे गए; पहले की positions के 8 modules draws से बेहतर नहीं निकले।

**Embeddings**
- 2,048 unembedding dimensions में से 774 का token peak random control से ऊपर है (embedding में 218)। 1 से 9 तक हर अंक अपने एक अलग dimension के साथ मेल खाता है। यह weights में alignment है, कोई causal test नहीं।
- किसी semantic category का percolation threshold उसके mean intra-category cosine + 0.025 के करीब रहता है। यह 32 categories पर एक empirical fit है; यह दो विषयों के मिश्रण को नहीं पकड़ता।

**Numerical stability**
- किसी एक layer में 1 LSB का बदलाव करने पर KL layer 0 पर 0.26, layer 21 पर 0.020 और layer 39 के बाद 0 मिलता है। Layers 0 से 29 को 1,019 tokens पर मापा गया, layers 34 और 39 को 418 पर।
- उस run में routing इसे बढ़ाती है: experts को स्थिर रखने पर KL 0.32 से गिरकर 0.023 रह जाता है।

## Files

| File | सामग्री |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hyperparameters, नाम, shapes और dtypes |
| `tokenizer/tokenizer.gguf` | मूल vocabulary और merges, byte दर byte |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | इंसानों के पढ़ने लायक version, जो tokens valid UTF-8 नहीं हैं उनके लिए lossy |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | control tokens और chat template |
| `weights/moe_router_keys/` | 40 मूल `ffn_gate_inp` tensors |
| `weights/ssm_decay_params.gguf` | 30 layers के `ssm_a`, `ssm_dt` और `ssm_beta_alpha` |
| `modules/modules.jsonl` | 11,593 modules, उनके tensors के साथ; उनमें से 11,310 के weight statistics |
| `tensor_roles.tsv` | हर प्रकार के tensor की भूमिका |
| `ssm/head_half_life.tsv` | 960 heads का static decay |
| `ssm/head_dynamics.tsv` | 211-token वाले text पर decay, β, retention और readout age |
| `ssm/conv1d_lag_energy.tsv` | lag के हिसाब से kernel energy |
| `attention/retrieval_heads.tsv` | हर head से वापस मिला KL और top 32 की ranking |
| `attention/head_readout_age.tsv` | हर head जिन tokens को पढ़ता है उनकी उम्र |
| `attention/attention_patterns.json` | एक वाक्य पर 160 heads की attention matrices |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | indexer द्वारा पकड़ा गया attention mass |
| `moe/layer_summary.tsv` | हर layer के weight statistics |
| `moe/expert_ffn_down_svd/` | `ffn_down` का SVD: ranks और left singular vectors |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | weight distribution और INT8, INT4 व FP8 में SQNR |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | हर expert द्वारा बढ़ाए और दबाए गए tokens, और reverse index |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | activation frequency और routing overlap |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | router key geometry और write-subspace overlap |
| `moe/cross_layer_router_key_matches.tsv` | अलग-अलग layers के बीच मिलती-जुलती router keys के 25,914 जोड़े |
| `hyper_connections/stream_injection_gates.tsv` | हर stream का mean write gate |
| `hyper_connections/stream_norm_gain_rms.tsv` | हर stream का norm gain, layers 19 से 39 |
| `lens/tuned_lens_by_layer.tsv` | हर layer का tuned lens और logit lens |
| `embeddings/basis_token_alignment.tsv` | हर embedding और unembedding dimension के साथ aligned tokens |
| `embeddings/semantic_cluster_percolation.tsv` | 32 categories का percolation threshold |
| `attribution/direct_logit_attribution.tsv` | 48 prompts में आने वाले 3,457 modules का logit margin पर direct और path effect |
| `attribution/zero_ablation.tsv` | हर प्रकार के tensor को शून्य करने से पहले और बाद के सही जवाब |
| `numerics/lsb_perturbation_kl.tsv` | 1 LSB से perturb की गई हर layer का KL |
