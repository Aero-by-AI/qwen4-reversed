[English](../../QWEN4.md) · [中文](../zh/QWEN4.md) · [हिन्दी](../hi/QWEN4.md) · [Español](../es/QWEN4.md) · [العربية](../ar/QWEN4.md) · [Português](../pt/QWEN4.md) · [Hrvatski](../hr/QWEN4.md) · **Български** · [Italiano](../it/QWEN4.md) · [Deutsch](../de/QWEN4.md)

# Qwen4-35B-A3B (`qwen4exp`, Q8_0): архитектура и измервания

*Създадено чрез изследователско експериментиране: до техническите термини ще срещнете аналогии и измислени имена. [За метода](README.md#about-the-method)*

882 тензора, 48,992,961,024 байта. Индексите на слоевете, head-овете, expert-ите и stream-овете започват от 0.

## Архитектура

| Компонент | Конфигурация |
|---|---|
| Блокове | 40, по схема 3:1. Sparse attention в 3, 7, 11, …, 39 и Gated DeltaNet (linear attention) в останалите 30 |
| Residual | hyper-connections: 4 stream-а × d_model 2048 |
| HC mixer | low-rank 256, по два на блок и един преди lm_head |
| Sparse attention | GQA: 16 query head-а, 2 KV head-а, d_head 256, output gating, QK-norm |
| Block indexer | 4 head-а × 128, блокове по 4 token-а, top-512 блока (2048 token-а). Активен от 2,052 token-а според правилото в кода; не е измерен в този режим |
| Gated DeltaNet | 32 value head-а, 16 QK head-а, състояние 128 × 128 на value head, causal conv1d с kernel 4 |
| MoE | 256 expert-а на блок, top-8, плюс 1 споделен expert. SwiGLU, d_ff 512 |
| PLE | хеширан bigram и trigram embedding, инжектиран само в блок 1. 16 hash head-а × 128 |
| RoPE | 64 размерности на head, θ = 10⁷ |
| Речник | 248,320, byte-level BPE |
| Ограничение на контекста (конфигурирано) | 1,048,576 token-а |

## Forward pass

`σ` = sigmoid. `SiLU(x) = x·σ(x)`. `RMS(x; γ) = γ ⊙ x / √(mean(x²) + ε)`. `L2(x) = x / √(Σx² + ε)`. `ε = 10⁻⁶`.

**Embedding.** `E[token]`, реплициран в 4-те stream-а.

**HC mixer** (преди attention/DeltaNet и преди MoE)

```
n_s = RMS(r_s; γ_s)                          s = 0..3, separate γ per stream
l   = SiLU( W_down · concat(n) / 4 )         8192 → 256
G   = σ( W_up · l )                          256 → 8192, one gate per coordinate and stream
x   = ¼ · Σ_s ( n_s ⊙ G_s )
y   = block(x)
r_s += y · 2σ( (W_inject · concat(n))_s / 4 )   one scalar per stream
```

Слети тензори: `hc_*_down_inject` = 256 реда от `W_down` + 4 от `W_inject`.

**PLE** (блок 1, преди HC mixer-а). `c₀` = текущият token, `c₁`, `c₂` = предишните. Липсващ token или предишен EOS (248044) става EOS, заедно с всичко по-старо. EOS на мястото на текущия token не прекъсва историята. Тук EOS е собственият граничен id на PLE, 248044 (`<|endoftext|>`, `qwen4exp.ple.eos_token_id`, също padding id на tokenizer-а). EOS на tokenizer-а е друг: 248046 (`<|im_end|>`).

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

`m = (23703573157769, 20109073645365, 8052911324071)`. `offset` и `size` са в `config/gguf_metadata.json` (`qwen4exp.ple.head_offsets`, `head_vocab_sizes`). Таблицата има 160,003,584 реда, от които 160,003,086 попадат в hash диапазоните. Последните 498 са padding.

**Gated DeltaNet.** Value head `h` използва QK head `h mod 16`. Началното състояние `S_h` е 0.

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

Слети тензори: `attn_qkv_gate` = 8192 QKV реда + 4096 gate реда. `ssm_beta_alpha` = 32 реда за β, после 32 за α. Статичен half-life (α = 0): `ln 2 / (−A · softplus(dt))`.

**Sparse attention.** Query head `h` използва KV head `⌊h/8⌋`. Изходът на `W_q` е преплетен за всеки head: 256 за query и 256 за gate.

```
q = RoPE(RMS(q; γ_q))     k = RoPE(RMS(k; γ_k))          gate and v without norm and without RoPE
A = softmax( q·kᵀ / √256 )                               causal, only over the blocks kept by the indexer
o = (A · v) ⊙ σ(gate)
y = W_out · concat(o)                                    4096 → 2048
```

RoPE върху двойките `(i, i+32)`, `i = 0..31`, ъгъл `pos · θ^(−2i/64)`. Останалите размерности не се пипат.

**Block indexer**

```
u_h = RoPE(RMS(W_iq · x))_h                              4 heads
b_j = RoPE(RMS( mean(W_ik · x over the 4 tokens of block j) ), pos = 4j)
score_j = Σ_h ReLU(⟨u_h, b_j⟩)
```

Запазва 512-те блока с най-висок резултат, като при равенство печели най-малкият индекс, плюс последния непълен блок.

**MoE**

```
p = softmax(W_router · x)                                256
w = top8(p) / max(Σ top8(p), 2⁻¹⁴)
expert_e(x) = W_down,e · ( SiLU(W_gate,e · x) ⊙ (W_up,e · x) )
y = Σ w_e · expert_e(x) + σ(w_shared · x) · shared(x)
```

**Изход.** Финален HC mixer без inject, `logits = W_lm_head · x`, като `W_lm_head` е отделен от embedding-а.

**Аритметика при inference в Q8_0 (обобщение).** Преди всяко умножение с Q8_0 матрица активацията се квантува на блокове по 32: `d = max|x|/127`, `x̂ = fp16(d) · round(x/d)`. KV, block key-овете на indexer-а, `W_router` и `w_shared` са в FP16 по време на изпълнение (последните два се съхраняват като F32). PLE таблицата е в IQ4_NL.

**Tokenizer.** NFC, regex pre-tokenization, GPT-2 картата byte→Unicode и BPE по ранг на сливане. Regex-ът отделя всяка цифра в самостоятелно парче:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

## Измервания

**Gated DeltaNet**
- Медианен half-life на 960-те head-а: 20.8 token-а според теглата и 10.8 до 12.3 върху четири текста от 77 до 211 token-а.
- Задържане в медианния head след 20 token-а: 21% до 24% върху тези текстове (само теглата дават 51%).
- Дял на readout-а, идващ от 20 или повече token-а назад: 14% до 18%, срещу 47% до 55% при sparse attention, на три текста с до 99 token-а. При текста от 211 token-а от таблиците: 18% и 64%.
- 25 head-а имат статична λ под 0.01. При 24 от тях value head-ът, който споделя същия QK, задържа над 97% на token. Нулирането на тези двойки не влоши предсказването повече от случайната контрола (отговорът се промени в 3 от 24 случая, колкото при случайната).
- Енергия на conv1d kernel-а, усреднена по теглата: q концентрира 90% при lag 0. k и v имат 58% и 60% при lag 1.

**Sparse attention**
- Retrieval heads: връщането на стария контекст на 16 от 160-те head-а, всичките от слой 19 нататък, повишава точността върху фактологични token-и от 42.1% на 85.5% с teacher forcing (най-добрата от 3 случайни групи в същите слоеве: 66.9%). При свободно генериране: 15 от 36 само с тези 16, 34 от 36 с всички head-ове без тези 16 и 36 от 36 с всички head-ове.
- Block indexer, оценен върху текстове под 2,048 позиции, където още не отхвърля нищо: 1/8 от блоковете обхваща 58.3% от attention масата (oracle 68.2%, recency 30.8%, случаен избор 11.0%). Същото класиране обхваща 50.6% четири слоя напред.

**MoE**
- 10,142 от 10,240-те expert-а се активираха върху 10,500 token-а от 37 текста.
- Top-8 припокриване между съседни token-и: 43.4%, средно за 40-те слоя (29% до 52% според слоя).
- Между съседни слоеве 36% от expert-ите (медиана) имат съвпадащ router key, почти винаги на различен индекс (9 от 3,199-те съвпаднали двойки имат общ индекс). Това спада с разстоянието: медиана нула при 24 слоя или повече, с 258 изолирани двойки.

**Hyper-connections**
- Write gate на MoE към stream 3 е близо до нула между слоеве 19 и 36 (средно 0.06, максимално възможен 2) и отново се отваря в 37 до 39 (1.20). Gate-ът е прочетен от теглата; какво реално се записва зависи и от вектора, който той умножава.

**PLE**
- Директната проекция на value вектора през unembedding-а не се чете: 775 позиции, колкото при случайната контрола.
- Нулирането на `ple_key` сваля верните отговори от 96 на 0 от 176. Нулирането на `ple_value`, от 96 на 16.

**Lens и attribution**
- Tuned lens: top-1 е над този на слой 0 с 95% увереност от слой 21 нататък, с ясна разлика от слой 26. Половината от крайния top-1 се достига на слой 33, а половината от печалбата спрямо слой 0 на слой 34.
- Direct logit attribution: 82% от абсолютния директен ефект идва от слоеве 31 до 39. Това е attribution, сумирана върху 48 prompt-а, а не причинен дял в решенията.
- Аблацията на 8-те модула с най-висока path attribution променя argmax-а в 11 от 24 prompt-а. Случайни модули: 2 на 120 тегления. Тествани са само модули, действащи на последната позиция; 8 модула от по-ранни позиции не надминаха тегленията.

**Embeddings**
- 774 от 2,048-те unembedding размерности имат token пик над случайната контрола (218 в embedding-а). Всяка цифра от 1 до 9 се подравнява със собствена размерност. Това е подравняване в теглата, не причинно-следствен тест.
- Прагът на перколация на семантична категория е близо до средния вътрекатегориен косинус + 0.025. Това е емпирично напасване върху 32 категории; то не засича смес от две теми.

**Числена стабилност**
- Смущение от 1 LSB в един слой дава KL 0.26 при слой 0, 0.020 при слой 21 и 0 след слой 39. Слоеве 0 до 29 са измерени върху 1,019 token-а, а слоеве 34 и 39 върху 418.
- В този опит маршрутизацията го усилва: при фиксирани expert-и KL пада от 0.32 на 0.023.

## Файлове

| Файл | Съдържание |
|---|---|
| `config/gguf_metadata.json`, `config/tensors.tsv` | хиперпараметри, имена, форми и dtype-ове |
| `tokenizer/tokenizer.gguf` | оригиналният речник и merge-овете, байт по байт |
| `tokenizer/vocab_readable.tsv`, `tokenizer/merges_readable.tsv` | четима за хора версия, със загуби за token-ите, които не са валиден UTF-8 |
| `tokenizer/special_tokens.tsv`, `tokenizer/chat_template.jinja` | контролни token-и и chat template |
| `weights/moe_router_keys/` | 40-те оригинални тензора `ffn_gate_inp` |
| `weights/ssm_decay_params.gguf` | `ssm_a`, `ssm_dt` и `ssm_beta_alpha` на 30-те слоя |
| `modules/modules.jsonl` | 11,593 модула с техните тензори; статистики на теглата за 11,310 от тях |
| `tensor_roles.tsv` | роля на всеки тип тензор |
| `ssm/head_half_life.tsv` | статично затихване на 960-те head-а |
| `ssm/head_dynamics.tsv` | затихване, β, задържане и възраст на readout-а върху текст от 211 token-а |
| `ssm/conv1d_lag_energy.tsv` | енергия на kernel-а по lag |
| `attention/retrieval_heads.tsv` | възстановен KL за всеки head и класиране на топ 32 |
| `attention/head_readout_age.tsv` | възраст на token-ите, които чете всеки head |
| `attention/attention_patterns.json` | attention матрици на 160-те head-а върху едно изречение |
| `attention/indexer_recall_by_layer.tsv`, `attention/indexer_recall_by_head.tsv` | attention масата, обхваната от indexer-а |
| `moe/layer_summary.tsv` | статистики на теглата по слоеве |
| `moe/expert_ffn_down_svd/` | SVD на `ffn_down`: рангове и леви сингулярни вектори |
| `moe/expert_weight_distribution/`, `moe/expert_quant_sqnr/` | разпределение на теглата и SQNR в INT8, INT4 и FP8 |
| `moe/expert_logit_lens/`, `moe/expert_token_index.sqlite` | token-ите, повишавани и потискани от всеки expert, и обратният индекс |
| `moe/expert_activation_counts.tsv`, `moe/routing_by_layer.tsv` | честота на активиране и припокриване на маршрутизацията |
| `moe/router_key_geometry.npz`, `moe/write_subspace_overlap.npz` | геометрия на router key-овете и припокриване на подпространствата на запис |
| `moe/cross_layer_router_key_matches.tsv` | 25,914 двойки съвпадащи router key-ове между слоевете |
| `hyper_connections/stream_injection_gates.tsv` | среден write gate за всеки stream |
| `hyper_connections/stream_norm_gain_rms.tsv` | norm gain за всеки stream, слоеве 19 до 39 |
| `lens/tuned_lens_by_layer.tsv` | tuned lens и logit lens по слоеве |
| `embeddings/basis_token_alignment.tsv` | token-и, подравнени с всяка embedding и unembedding размерност |
| `embeddings/semantic_cluster_percolation.tsv` | праг на перколация на 32 категории |
| `attribution/direct_logit_attribution.tsv` | директен и path ефект върху logit margin-а на 3,457-те модула, които се появяват в 48-те prompt-а |
| `attribution/zero_ablation.tsv` | верни отговори преди и след нулиране на всеки тип тензор |
| `numerics/lsb_perturbation_kl.tsv` | KL за всеки слой, смутен с 1 LSB |
