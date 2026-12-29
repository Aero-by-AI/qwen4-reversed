<div dir="rtl">

[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · **العربية** · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): البنية والقياسات

882 tensors، و48,992,961,024 بايت. تبدأ فهارس الطبقات وheads وexperts وstreams من 0.

## البنية

| المكوّن | الإعداد |
|---|---|
| الكتل | 40، بنمط 3:1. sparse attention في 3 و7 و11 و… و39، وGated DeltaNet (linear attention) في الـ 30 الأخرى |
| Residual | hyper-connections: ‏4 streams × d_model 2048 |
| HC mixer | منخفض الرتبة 256، اثنان في كل كتلة وواحد قبل lm_head |
| Sparse attention | GQA: ‏16 query head، و2 KV heads، وd_head 256، وoutput gating، وQK-norm |
| Block indexer | 4 heads × 128، كتل من 4 tokens، وtop-512 كتلة (2048 token). يعمل ابتداءً من 2,052 token |
| Gated DeltaNet | 32 value head، و16 QK head، وحالة 128 × 128 لكل value head، وconv1d سببي بـ kernel 4 |
| MoE | 256 expert في كل كتلة، top-8، إضافة إلى 1 expert مشترك. SwiGLU، وd_ff 512 |
| PLE | hashed bigram وtrigram embedding، يُحقن في الكتلة 1 فقط. 16 hash head × 128 |
| RoPE | 64 بُعدًا لكل head، وθ = 10⁷ |
| المفردات | 248,320، BPE على مستوى البايت |
| السياق | 1,048,576 token |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** ‏`E[token]` مكرَّر عبر الـ 4 streams.

**HC mixer** (قبل attention/DeltaNet وقبل MoE)

<div dir="ltr">

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

</div>

tensors مدمجة: `hc_*_down_inject` = ‏256 صفًا من `W_down` + ‏4 من `W_inject`.

**PLE** (الكتلة 1، قبل HC mixer). `c₀` = ‏token الحالي، و`c₁`، `c₂` = السابقان. الـ token المفقود أو EOS السابق (248044) يصير EOS، ومعه كل ما هو أقدم منه. أما EOS في موضع token الحالي فلا يقطع التاريخ.

<div dir="ltr">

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

</div>

`m = (23703573157769, 20109073645365, 8052911324071)`. قيم `offset` و`size` موجودة في `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). يضم الجدول 160,003,584 صفًا، منها 160,003,086 قابلة للعنونة. آخر 498 صفًا حشو.

**Gated DeltaNet.** ‏value head ‏`h` تستخدم QK head ‏`h mod 16`. الحالة الابتدائية `S_h` هي 0.

<div dir="ltr">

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

</div>

tensors مدمجة: `attn_qkv_gate` = ‏8192 صف QKV + ‏4096 صف gate. `ssm_beta_alpha` = ‏32 صفًا لـ β، ثم 32 لـ α. الـ half-life الساكن (α = 0): ‏`ln 2 / (−A · softplus(dt))`.

**Sparse attention.** ‏query head ‏`h` تستخدم KV head ‏`⌊h/8⌋`. مخرج `W_q` متشابك لكل head: ‏256 لـ query و256 لـ gate.

<div dir="ltr">

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

</div>

RoPE على الأزواج `(i, i+32)`، `i = 0..31`، بالزاوية `pos · θ^(−2i/64)`. الأبعاد الأخرى لا تُمَس.

**Block indexer**

<div dir="ltr">

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

</div>

يحتفظ بالكتل الـ 512 الأعلى درجة، ويُحسم التعادل لصالح الفهرس الأدنى، إضافة إلى الكتلة الأخيرة غير المكتملة.

**MoE**

<div dir="ltr">

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

</div>

**المخرج.** HC mixer أخير دون inject، ثم `logits = W_lm_head · x`، و`W_lm_head` منفصلة عن embedding.

**حساب الاستدلال في Q8_0.** قبل كل ضرب في مصفوفة Q8_0 يُكمَّم التنشيط في كتل من 32: ‏`d = max|x|/127`، `x̂ = fp16(d) · round(x/d)`. أما KV وblock keys الخاصة بـ indexer و`W_router` و`w_shared` فهي بصيغة FP16. وجدول PLE بصيغة IQ4_NL.

**Tokenizer.** ‏NFC، وتقطيع أولي بـ regex، وخريطة byte→Unicode الخاصة بـ GPT-2، وBPE حسب رتبة الدمج. كل رقم token مستقل:

<div dir="ltr">

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

</div>

## القياسات

**Gated DeltaNet**
- وسيط half-life للـ heads الـ 960: ‏20.8 token من الأوزان، ومن 11.4 إلى 12.3 على النص.
- الاحتفاظ في head الوسيطة بعد 20 token: من 21% إلى 24%.
- حصة readout الآتية من 20 token أو أكثر إلى الوراء: من 14% إلى 18%، مقابل من 47% إلى 55% في sparse attention، على ثلاثة نصوص يصل طولها إلى 99 token. وعلى نص الجداول ذي 211 token: ‏18% و64%.
- 25 head لها λ ساكنة أقل من 0.01. في 24 منها تحتفظ value head التي تشارك QK نفسه بأكثر من 97% لكل token. تصفير هذه الأزواج لم يُضعف التنبؤ.
- طاقة kernel في Conv1d: يتركز 90% من q عند lag 0. ولدى k وv ‏58% و60% عند lag 1.

**Sparse attention**
- Retrieval heads: إعادة السياق القديم إلى 16 من الـ 160 head، كلها من الطبقة 19 فصاعدًا، ترفع الدقة على factual tokens من 42.1% إلى 85.5% مع teacher forcing (أفضل ضابط عشوائي: 66.9%). وفي التوليد الحر 15 من 36، مقابل 36 من 36 مع كل heads.
- Block indexer: ‏1/8 من الكتل يلتقط 58.3% من كتلة attention (oracle ‏68.2%، والحداثة 30.8%، والعشوائي 11.0%). والترتيب نفسه يلتقط 50.6% على بعد أربع طبقات إلى الأمام.

**MoE**
- تنشّط 10,142 من الـ 10,240 expert على 10,500 token من 37 نصًا.
- تداخل top-8 بين tokens المتتالية: 43.4% (من 29% إلى 52% حسب الطبقة).
- بين الطبقات المتجاورة، لدى 36% من experts (الوسيط) router key مطابق، يكاد يكون دائمًا في فهرس مختلف (9 من الأزواج المتطابقة الـ 3,199 لها الفهرس نفسه). وتقل النسبة مع المسافة: الوسيط صفر عند 24 طبقة أو أكثر، مع 258 زوجًا معزولًا.

**Hyper-connections**
- لا يكاد stream 3 يتلقى أي كتابة من MoE بين الطبقتين 19 و36 (متوسط gate ‏0.06، والحد الأقصى الممكن 2)، ثم يتلقاها مجددًا في 37 إلى 39 (1.20).

**PLE**
- متجه value غير مقروء عبر unembedding: ‏775 موضعًا، مثل الضابط العشوائي.
- تصفير `ple_key` أو `ple_value` يُسقط النموذج.

**Lens وattribution**
- Tuned lens: تتجاوز top-1 فيه نظيرتها في الطبقة 0 بثقة 95% ابتداءً من الطبقة 21، وبفارق واضح ابتداءً من الطبقة 26. ويتحقق نصف top-1 النهائية عند الطبقة 33، ونصف المكسب فوق الطبقة 0 عند الطبقة 34.
- Direct logit attribution: ‏82% من الأثر المباشر المطلق يأتي من الطبقات 31 إلى 39.
- استئصال الوحدات الـ 8 ذات path attribution الأعلى يغيّر argmax في 11 من 24 prompt. الوحدات العشوائية: 2 في 120 سحبة.

**Embeddings**
- 774 من أبعاد unembedding الـ 2,048 لها ذروة token أعلى من الضابط العشوائي (218 في embedding). ولكل رقم من 1 إلى 9 بُعد خاص به.
- عتبة percolation لفئة دلالية تقع قرب متوسط cosine داخل الفئة + 0.025.

**الاستقرار العددي**
- اضطراب بمقدار 1 LSB في طبقة واحدة يعطي KL قدرها 0.26 عند الطبقة 0، و0.020 عند الطبقة 21، و0 بعد الطبقة 39. قيست الطبقات من 0 إلى 29 على 1,019 token، والطبقتان 34 و39 على 418.
- التوجيه يضخّمه: مع تثبيت experts تنخفض KL من 0.32 إلى 0.023.

## الملفات

| الملف | المحتوى |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | hyperparameters والأسماء والأشكال وdtypes |
| `tokenizer/tokenizer.gguf` | المفردات وعمليات الدمج الأصلية، بايتًا ببايت |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | نسخة مقروءة للبشر، مع فقدان في tokens التي ليست UTF-8 صالحًا |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | control tokens وقالب المحادثة |
| `weights/moe_router_keys/` | tensors ‏`ffn_gate_inp` الأصلية الـ 40 |
| `weights/ssm_decay_params.gguf` | `ssm_a` و`ssm_dt` و`ssm_beta_alpha` للطبقات الـ 30 |
| `modules/modules.jsonl` | 11,593 وحدة مع tensors الخاصة بها؛ وإحصاءات الأوزان لـ 11,310 منها |
| `tensor_roles.tsv` | دور كل نوع من tensor |
| `ssm/head_half_life.tsv` | الاضمحلال الساكن للـ heads الـ 960 |
| `ssm/head_dynamics.tsv` | الاضمحلال وβ والاحتفاظ وعمر readout على نص من 211 token |
| `ssm/conv1d_lag_energy.tsv` | طاقة kernel حسب lag |
| `attention/retrieval_heads.tsv` | KL المستعادة لكل head وترتيب أعلى 32 |
| `attention/head_readout_age.tsv` | عمر tokens التي تقرؤها كل head |
| `attention/attention_patterns.json` | مصفوفات attention للـ heads الـ 160 على جملة واحدة |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | كتلة attention التي يلتقطها indexer |
| `moe/layer_summary.tsv` | إحصاءات الأوزان لكل طبقة |
| `moe/expert_ffn_down_svd/` | SVD لـ `ffn_down`: الرتب والمتجهات المفردة اليسرى |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | توزيع الأوزان وSQNR في INT8 وINT4 وFP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | tokens التي يرفعها كل expert أو يكبتها، والفهرس العكسي |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | تكرار التنشيط وتداخل التوجيه |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | هندسة router keys وتداخل فضاءات الكتابة الجزئية |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 زوجًا متطابقًا من router keys عبر الطبقات |
| `hyper_connections/stream_injection_gates.tsv` | متوسط write gate لكل stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | norm gain لكل stream، في الطبقات 19 إلى 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens وlogit lens لكل طبقة |
| `embeddings/basis_token_alignment.tsv` | tokens المصطفّة مع كل بُعد من embedding وunembedding |
| `embeddings/semantic_cluster_percolation.tsv` | عتبة percolation لـ 32 فئة |
| `attribution/direct_logit_attribution.tsv` | الأثر المباشر وأثر المسار لكل وحدة على logit margin، مع 48 prompt |
| `attribution/zero_ablation.tsv` | الإجابات الصحيحة قبل تصفير كل نوع من tensor وبعده |
| `numerics/lsb_perturbation_kl.tsv` | KL لكل طبقة جرى اضطرابها بمقدار 1 LSB |

</div>
