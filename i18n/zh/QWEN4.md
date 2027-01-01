[English](../../QWEN4.md) · **中文** · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · [Български](../bg/QWEN4.md) · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0)：架构与测量

*以探索性实验完成：技术术语旁会出现类比和自创的名称。[关于方法](README.md#about-the-method)*

882 个张量，48,992,961,024 字节。层、head、expert 和 stream 的索引从 0 开始。

## 架构

| 组件 | 配置 |
|---|---|
| Block | 40 个，按 3:1 排列。第 3, 7, 11, …, 39 层为 sparse attention，其余 30 层为 Gated DeltaNet（线性注意力） |
| 残差 | hyper-connections：4 条 stream × d_model 2048 |
| HC mixer | 低秩 256，每个 block 两个，lm_head 之前一个 |
| Sparse attention | GQA：16 个 query head，2 个 KV head，d_head 256，输出门控，QK-norm |
| Block indexer | 4 个 head × 128，每个 block 含 4 个 token，取 top-512 个 block（2048 个 token）。按代码中的规则从 2,052 个 token 起启用；未在该工况下测量过 |
| Gated DeltaNet | 32 个 value head，16 个 QK head，每个 value head 有 128 × 128 的状态，kernel 为 4 的因果 conv1d |
| MoE | 每个 block 有 256 个 expert，top-8，外加 1 个 shared expert。SwiGLU，d_ff 512 |
| PLE | 哈希的 bigram 和 trigram embedding，只注入到 block 1。16 个 hash head × 128 |
| RoPE | 每个 head 64 维，θ = 10⁷ |
| 词表 | 248,320，字节级 BPE |
| 上下文上限（配置值） | 1,048,576 个 token |

## 前向传播

`σ` = sigmoid。`SiLU(x) = x·σ(x)`。`RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`。`L2(x) = x / √(Σx² + ε)`。`ε = 10⁻⁶`。

**Embedding。** `E[token]` 复制到 4 条 stream 上。

**HC mixer**（位于 attention/DeltaNet 之前和 MoE 之前）

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

融合张量：`hc_*_down_inject` = `W_down` 的 256 行 + `W_inject` 的 4 行。

**PLE**（block 1，在 HC mixer 之前）。`c₀` = 当前 token，`c₁`、`c₂` = 之前的 token。缺失的 token 或之前出现的 EOS (248044) 记为 EOS，比它更早的内容也一并记为 EOS。位于当前 token 的 EOS 不会截断历史。这里的 EOS 是 PLE 自己的边界 id，即 248044（`<|endoftext|>`，`qwen4exp.ple.eos_token_id`，也是 tokenizer 的 padding id）。tokenizer 的 EOS 是另一个：248046（`<|im_end|>`）。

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

`m = (23703573157769, 20109073645365, 8052911324071)`。`offset` 和 `size` 位于 `config/gguf_metadata.json`（`qwen4exp.ple.head_offsets`、`head_vocab_sizes`）。该表有 160,003,584 行，其中 160,003,086 行落在哈希范围内。最后 498 行是填充。

**Gated DeltaNet。** Value head `h` 使用 QK head `h mod 16`。初始状态 `S_h` 为 0。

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

融合张量：`attn_qkv_gate` = 8192 行 QKV + 4096 行 gate。`ssm_beta_alpha` = 先是 32 行 β，后是 32 行 α。静态 half-life (α = 0)：`ln 2 / (−A · softplus(dt))`。

**Sparse attention。** Query head `h` 使用 KV head `⌊h/8⌋`。`W_q` 的输出按 head 交错排列：256 给 query，256 给 gate。

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE 作用于成对维度 `(i, i+32)`，`i = 0..31`，角度 `pos · θ^(−2i/64)`。其余维度保持不变。

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

保留得分最高的 512 个 block（同分时取索引最小者），外加最后那个未满的 block。

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**输出。** 最后一个不带 inject 的 HC mixer，`logits = W_lm_head · x`，其中 `W_lm_head` 与 embedding 相互独立。

**Q8_0 下的推理运算（概要）。** 每次与 Q8_0 矩阵相乘之前，激活值按 32 个一组做量化：`d = max|x|/127`，`x̂ = fp16(d) · round(x/d)`。KV、indexer 的 block key、`W_router` 和 `w_shared` 在运行时为 FP16（后两者以 F32 存储）。PLE 表为 IQ4_NL。

**Tokenizer。** NFC、正则预分词、GPT-2 的 byte→Unicode 映射，以及按 merge rank 进行的 BPE。正则把每个数字单独切成一段：

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## 测量结果

**Gated DeltaNet**
- 960 个 head 的 half-life 中位数：由权重算出为 20.8 个 token，在四段 77 到 211 个 token 的文本上为 10.8 到 12.3。
- 中位数 head 在 20 个 token 之后的保留率：在上述文本上为 21% 到 24%（仅由权重得出的是 51%）。
- readout 中来自 20 个及更多 token 之前的占比：14% 到 18%，而 sparse attention 中为 47% 到 55%，基于三段最多 99 个 token 的文本。在各表所用的 211 个 token 的文本上：18% 和 64%。
- 25 个 head 的静态 λ 低于 0.01。其中 24 个，与之共享同一 QK 的另一个 value head 每个 token 保留超过 97%。将这些配对置零，预测的变差没有超过随机对照（24 例中有 3 例回答改变，与随机相同）。
- Conv1d 的 kernel 能量（对权重取平均）：q 有 90% 集中在 lag 0。k 和 v 在 lag 1 上分别占 58% 和 60%。

**Sparse attention**
- Retrieval heads：把旧上下文还给 160 个 head 中的 16 个（全部位于第 19 层及之后），在 teacher forcing 下，事实类 token 的准确率从 42.1% 升到 85.5%（相同层中 3 组随机 head 的最好一组：66.9%）。自由生成时，仅用这 16 个答对 36 个中的 15 个，用除这 16 个之外的全部 head 答对 36 个中的 34 个，用全部 head 答对 36 个中的 36 个。
- Block indexer，在少于 2,048 个位置的文本上评分，此时它还不丢弃任何内容：1/8 的 block 捕获了 58.3% 的注意力质量（oracle 68.2%，就近优先 30.8%，随机 11.0%）。同一排序在四层之后仍能捕获 50.6%。

**MoE**
- 在来自 37 篇文本的 10,500 个 token 上，10,240 个 expert 中有 10,142 个被激活过。
- 相邻 token 之间的 top-8 重叠率：43.4%，为 40 层的平均值（各层在 29% 到 52% 之间）。
- 在相邻层之间，36% 的 expert（中位数）有匹配的 router key，几乎总是位于不同的索引（3,199 个匹配对中有 9 对索引相同）。该比例随层间距离下降：相距 24 层及以上时中位数为零，另有 258 个孤立的配对。

**Hyper-connections**
- MoE 写入 stream 3 的 gate 在第 19 到 36 层之间接近零（均值 0.06，最大可能值 2），在 37 到 39 层重新打开（1.20）。gate 是从权重中读出的；实际写入多少还取决于它所乘的向量。

**PLE**
- value 向量经 unembedding 的直接投影不可读：775 个位置，与随机对照相同。
- 将 `ple_key` 置零，正确回答数从 176 个中的 96 个降到 0 个。将 `ple_value` 置零，从 96 个降到 16 个。

**Lens 与归因**
- Tuned lens：从第 21 层起，top-1 以 95% 的置信度高于第 0 层，从第 26 层起优势明显。最终 top-1 的一半在第 33 层达到，相对第 0 层增益的一半在第 34 层达到。
- Direct logit attribution：绝对直接效应的 82% 来自第 31 到 39 层。这是对 48 个 prompt 求和的归因，并不是决策中的因果占比。
- 对 path attribution 最高的 8 个模块做消融，24 个 prompt 中有 11 个的 argmax 改变。随机模块：120 次抽样中有 2 次。只测试了作用于最后一个位置的模块；来自更早位置的 8 个模块没有胜过随机抽样。

**Embeddings**
- unembedding 的 2,048 个维度中有 774 个的 token 峰值高于随机对照（embedding 中为 218 个）。从 1 到 9 的每个数字都与一个自己的维度对齐。这是权重中的对齐，不是因果测试。
- 一个语义类别的渗流阈值接近其类内平均余弦 + 0.025。这是在 32 个类别上的经验拟合；它检测不出两个主题的混合。

**数值稳定性**
- 在某一层施加 1 LSB 的扰动，KL 在第 0 层为 0.26，在第 21 层为 0.020，在第 39 层之后为 0。第 0 到 29 层在 1,019 个 token 上测量，第 34 和 39 层在 418 个上测量。
- 在那次运行中，路由会放大扰动：固定 expert 后，KL 从 0.32 降到 0.023。

## 文件

| 文件 | 内容 |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | 超参数、名称、shape 和 dtype |
| `tokenizer/tokenizer.gguf` | 原始词表和 merges，逐字节一致 |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | 人类可读版本，对非有效 UTF-8 的 token 是有损的 |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | 控制 token 和 chat template |
| `weights/moe_router_keys/` | 40 个原始的 `ffn_gate_inp` 张量 |
| `weights/ssm_decay_params.gguf` | 30 个层的 `ssm_a`、`ssm_dt` 和 `ssm_beta_alpha` |
| `modules/modules.jsonl` | 11,593 个模块及其张量；其中 11,310 个附权重统计 |
| `tensor_roles.tsv` | 每类张量的作用 |
| `ssm/head_half_life.tsv` | 960 个 head 的静态衰减 |
| `ssm/head_dynamics.tsv` | 在一段 211 个 token 的文本上的衰减、β、保留率和 readout 年龄 |
| `ssm/conv1d_lag_energy.tsv` | 按 lag 划分的 kernel 能量 |
| `attention/retrieval_heads.tsv` | 每个 head 恢复的 KL 以及前 32 名排序 |
| `attention/head_readout_age.tsv` | 每个 head 所读 token 的年龄 |
| `attention/attention_patterns.json` | 160 个 head 在一个句子上的注意力矩阵 |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | indexer 捕获的注意力质量 |
| `moe/layer_summary.tsv` | 每层的权重统计 |
| `moe/expert_ffn_down_svd/` | `ffn_down` 的 SVD：秩和左奇异向量 |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | 权重分布，以及 INT8、INT4 和 FP8 下的 SQNR |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | 每个 expert 提升和抑制的 token，以及反向索引 |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | 激活频率和路由重叠 |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | router key 的几何结构和写入子空间重叠 |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 对跨层匹配的 router key |
| `hyper_connections/stream_injection_gates.tsv` | 每条 stream 的平均写入 gate |
| `hyper_connections/stream_norm_gain_rms.tsv` | 每条 stream 的 norm 增益，第 19 到 39 层 |
| `lens/tuned_lens_by_layer.tsv` | 每层的 tuned lens 和 logit lens |
| `embeddings/basis_token_alignment.tsv` | 与 embedding 和 unembedding 各维度对齐的 token |
| `embeddings/semantic_cluster_percolation.tsv` | 32 个类别的渗流阈值 |
| `attribution/direct_logit_attribution.tsv` | 48 个 prompt 中出现的 3,457 个模块对 logit margin 的直接效应和路径效应 |
| `attribution/zero_ablation.tsv` | 将每类张量置零前后的正确回答数 |
| `numerics/lsb_perturbation_kl.tsv` | 各层施加 1 LSB 扰动后的 KL |
