[English](../../README.md) · **中文** · [हिन्दी](../hi/README.md) · [Español](../es/README.md) · [العربية](../ar/README.md) · [Português](../pt/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: 剖开的模型，展示 embedding、PLE、Gated DeltaNet、sparse attention、MoE 和 LM head" width="100%"></p>

# Qwen4 Reversed

**我把 Qwen4-35B-A3B 从第一个 token 到最后一个 logit 完整拆开了。** 每个张量的计算角色都已知，前向传播的公式都写了下来，在比对过的 token 上，重建出的数学计算与一个原本就能运行该模型的引擎逐位一致。

| | |
|---|---|
| **882 个中的 882 个** | 张量已识别，共 48,992,961,024 字节 |
| **11,593** | 个内部模块已编目 |
| **63,326,236** | 个计算值做了比对，**0 个不同** |

**[Qwen4 分解图](https://aero-by-ai.github.io/qwen4-reversed/i18n/zh/)**: Qwen4-35B-A3B 分解图：40 层的塔、拆开的一层、带公式和张量的各模块卡片、各层数字，以及 223 条发现：已测量的、已验证的、失败的和尚未解决的。

## 我发现了什么，以及如何验证

### 1. 整个计算过程已重建，逐位一致
[QWEN4.md](QWEN4.md) 中的公式覆盖了从 embedding 到 logits 的每一步。

**验证：** 我从零写了一个引擎 [Demiurge](https://github.com/Aero-by-AI/demiurge)，在同一个文件上与 gufo 0.42 的 CPU 参考代码做比对。24 个真实 token，63,326,236 个值，没有一个比特不同。

### 2. 从数千个部件中去掉 8 个，回答就变了
我能指出是哪些模块在把模型推向某个词。

**验证：** 在专门留作测试的 24 个 prompt 中，我去掉了事先指出的那 8 个模块。回答在其中 11 个上变了。去掉 8 个随机模块，120 次尝试中只有 2 次让回答改变。

### 3. 大部分记忆工作由 16 个 attention head 完成
160 个 head 中，有 16 个承载了对话里的大部分旧事实。

**验证：** 我先对所有 head 隐藏旧上下文，再只把它还给这 16 个。事实 token 的正确率从 42.1% 升到 85.5%。随机抽取的 16 个 head 中，最好的一组达到 66.9%。

### 4. 它的运行记忆大约每 12 个 token 衰减一半
40 层中有 30 层保存着会衰减的记忆。旧事实靠另外 10 层留存下来。

**验证：** 我从权重中读出了全部 960 个记忆 head 的衰减（中位数 20.8 个 token），然后在真实文本上做了测量（11.4 到 12.3）。文本会加快遗忘。

### 5. 一个矩阵就能让整个模型瘫痪
`ple_key` 属于一张只在单独一层中使用的查找表。

**验证：** 我把它置零。正确回答数从 176 个中的 96 个降到 176 个中的 0 个。

### 6. 最小幅度的扰动会改变 6 个预测中的 1 个
改动第 0 层数值的最后一位，16% 的下一个 token 预测就会改变。

**验证：** 我在十个深度上重复了这一扰动（1,019 个 token；最后两个深度用 418 个）。影响逐层减弱，到最后降为零。冻结 expert 的选择后，影响大约缩小到原来的 14 分之一：放大它的正是 expert 路由。

### 7. 数字在模型里有自己的专属位置
从 1 到 9 的每个数字在输出词表中都有自己的维度。同一个维度对 `6`、`６` 和 `六百`（意为六百）都有响应。

**验证：** 我把全部 2,048 个维度与随机对照做了比较。有 774 个在特定 token 上明显突出。

## 每个数字背后的规则

1. **与随机比较。** 我挑出的部件必须胜过随机抽取的部件。
2. **去掉再看。** 只有拿掉某个部件后回答发生变化，它才算原因。
3. **在新数据上测试。** 评判那 8 个模块的 24 个 prompt 没有用于构建方法。
4. **公开发布。** 结果表格就在这里，做比对的引擎也是公开的。

## 细则说明

- “逐位一致”是在 24 个 token 上验证的。attention 的 indexer 要到 2,052 才启动，所以这一部分是在小型测试模型上比对的。
- 85.5% 是在模型读入正确文本时测得的。自由生成时，仅靠这 16 个 head 答对 36 个中的 15 个；全部 head 一起答对 36 个中的 36 个。
- 以上全部针对 `Q8_0` 的 GGUF 文件。

**尚未解决：** 4 条 stream 各自的用途、`ple_key` 为何如此关键，以及一个事实从问题到回答的完整路径。计算过程已重建，并在上面列出的路径上做过检查。每个部件的含义还没有，无论是这个模型还是其他任何大模型。

## 仓库内容

| 文件夹 | 内容 |
|---|---|
| [QWEN4.md](QWEN4.md) | 完整的架构、公式和测量结果 |
| [config](../../config), [tokenizer](../../tokenizer) | 设置、全部 882 个张量、词表、chat template |
| [modules](../../modules) | 11,593 个模块以及每类张量的作用 |
| [weights](../../weights) | 原始的 router key 和衰减参数 |
| [ssm](../../ssm) | Gated DeltaNet：每个 head 如何遗忘 |
| [attention](../../attention) | 每个 head 读取什么、带回什么 |
| [moe](../../moe) | 10,240 个 expert：权重、使用情况和偏好的 token |
| [hyper_connections](../../hyper_connections) | 贯穿模型的 4 条 stream |
| [lens](../../lens), [embeddings](../../embeddings) | 答案何时变得可读，以及 token 位于何处 |
| [attribution](../../attribution), [numerics](../../numerics) | 谁在推动答案，误差如何扩散 |

## 支持这个项目

请帮助我改进我的实验室、实验和这些工具。每一笔捐款都会用于设备、内存和电费。

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**比特币（BTC），仅限 Bitcoin 网络：**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

请发送超过 0.000005 BTC：更小的金额可能不会到账。

**USDT，仅限 BNB Smart Chain（BEP20）：**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

请发送超过 0.01 USDT：更小的金额可能不会到账。

**USDT，仅限 Tron（TRC20）：**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

请发送超过 0.01 USDT：更小的金额可能不会到账。

## 许可证

本项目采用 MIT 许可证。从 Qwen4 复制的文件（tokenizer、chat template、元数据和原始权重）保留其 Apache-2.0 许可证：见 [NOTICE](../../NOTICE)。

作者：Josué Iñaki Pico (Aero-by-AI)。独立工作，与 Qwen 团队无关联。
