**English** · [中文](i18n/zh/README.md) · [हिन्दी](i18n/hi/README.md) · [Español](i18n/es/README.md) · [العربية](i18n/ar/README.md) · [Português](i18n/pt/README.md) · [Hrvatski](i18n/hr/README.md) · [Български](i18n/bg/README.md) · [Italiano](i18n/it/README.md) · [Deutsch](i18n/de/README.md)

<p align="center"><img src="banner.png" alt="Qwen4 Reversed: the model sliced open, showing embedding, PLE, Gated DeltaNet, sparse attention, MoE and LM head" width="100%"></p>

# Qwen4 Reversed

**I opened Qwen4-35B-A3B from the first token to the last logit.** Every tensor has a known computational role, the equations of the forward pass are written down, and on the tokens compared the rebuilt math gives the same bits as an engine that already ran the model.

| | |
|---|---|
| **882 of 882** | tensors identified, 48,992,961,024 bytes |
| **11,593** | internal modules catalogued |
| **63,326,236** | computed values compared, **0 different** |

**[Qwen4 exploded view](https://aero-by-ai.github.io/qwen4-reversed/)**: Exploded view of Qwen4-35B-A3B: the tower of 40 layers, one layer taken apart, the card of each module with its equations and tensors, the numbers per layer and 223 findings: measured, validated, failed and still open.

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, the *running memory* is the decaying state of the Gated DeltaNet layers. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## What I found, and how I checked it

### 1. The forward pass is rebuilt, bit for bit where compared
The equations in [QWEN4.md](QWEN4.md) cover the forward pass, from embedding to logits.

**Check:** I wrote an engine from zero, [Demiurge](https://github.com/Aero-by-AI/demiurge), and compared it with the CPU reference code of gufo 0.42 on the same file. 24 real tokens, 63,326,236 values, not one different bit.

### 2. Remove 8 chosen parts out of thousands and the answer changes in 11 of 24 prompts
The method points to modules that weigh on the final word more than random ones do.

**Check:** I removed the 8 modules I had pointed to, in 24 prompts kept aside for the test. The answer changed in 11. Removing 8 random modules changed it in 2 of 120 tries.

### 3. 16 attention heads recover most of the old facts while the model reads
Out of 160 heads, giving the old context back to 16 of them recovers most of the old facts of a conversation, while the model reads a given text.

**Check:** I hid the old context from every head, then gave it back to those 16 only. Correct fact tokens went from 42.1% to 85.5%. The best of 3 random groups of 16, drawn in the same layers, reached 66.9%.

### 4. In the median head, the running memory fades by half in about 12 tokens
30 of the 40 layers keep a memory that decays. In the readout measured, older tokens come mostly through the attention of the other 10.

**Check:** I read the decay of all 960 memory heads from the weights (median 20.8 tokens), then measured it on four real texts of 77 to 211 tokens (10.8 to 12.3). On text, the forgetting is faster than the weights alone say.

### 5. Zeroing one matrix takes every right answer away
`ple_key` is the key projection of the PLE, a lookup table that is used in a single layer.

**Check:** I set it to zero. Correct answers went from 96 of 176 to 0 of 176. Zeroing `ple_value`, the projection next to it, left 16.

### 6. A last-bit nudge in layer 0 changes 1 prediction in 6
Move the last bit of the values in layer 0 and 16% of the next-token predictions change, on a sequence of 1,019 tokens.

**Check:** I repeated the nudge at ten depths (1,019 tokens; the last two on 418). The effect shrinks with depth and is recorded as zero at the last layer. With the choice of experts frozen, it drops about 14 times in that run: most of the amplification comes from the expert routing.

### 7. Digits line up with their own dimensions in the output table
In the weights of the output vocabulary, each digit from 1 to 9 lines up with a dimension of its own. The same one answers to `6`, `６` and `六百` (six hundred).

**Check:** I compared all 2,048 dimensions with a random control. 774 stand out for specific tokens. This is read from the weights; whether the model uses those dimensions to write digits was not tested.

### 8. A number the model worked out but never wrote can feed the next calculation
Take the result from the state at layer 36, swap it for the closest of 27 known number vectors, put it back at layer 14, and the model uses it in the next step.

**Check:** two steps in a row with nothing written in between, on 36 new problems: 25 right, 13 without the swap, 0 with the second step skipped. I set up each step; the model does not chain them on its own. Moving a late state to an earlier layer is already known as [back-patching](https://arxiv.org/abs/2406.12775).

### 9. The result of a small sum is written by the experts of layers 31 to 33
It happens on one token: the line break right after `assistant`. Subtraction and counting months use the same place.

**Check:** on that token, I swapped what the experts of layers 32 and 33 write between two sums, 68 times. The odds moved to the other sum's result in 79% of the cases, against 7% with a random direction, and the model wrote that other result in 37%. Swapping the recurrent memory of the same layers gave 10%. A later test with smaller numbers showed that layer 31 already does part of the work.

### 10. With only the recurrent state of an earlier run, a new text returns to the same subject
The new text begins at the start token with the Gated DeltaNet and convolution state of an earlier run: no text, no attention cache, no n-gram lookup.

**Check:** three blind readers, which were language models, matched 15 new texts to the runs they came from. They got 12 right; chance is 5. The longest copied passage had 9 words. The state also holds it back: 7 of 15 got stuck in a loop or a list, against 3 of 16 without it. One round only.

### 11. Heads that forget at once have a twin that remembers
In a recurrent layer, heads h and h+16 share the same query and key. 25 of the 960 heads keep less than 1% at each token, and in 24 of those pairs the twin keeps more than 97%.

**Check:** twins drawn at random in the same layer give 12.8 on average and 20 at most, in 4,000 draws. This is the fixed part of the decay, read from the weights. Removing the pairs on the last token of 24 texts did not hurt the answers, so what they are for is unknown.

### 12. A word written in binary turns into its meaning between layers 12 and 14
I wrote English words only in bits. At the last bit, the state comes closest to the Portuguese translation of the word.

**Check:** that happens for 10% of 48 words at layer 12, 23% at layer 13 and 50% at layer 14. With the letters out of order it is 15% at layer 14; chance is 2%. This reads the state and does not show that the model uses it.

### 13. A text that hears another one's memory stops repeating it
Two lists are written side by side. At the start of each word, the heads of one also read the recurrent memory of the other.

**Check:** 24 new lists. Items the other list had already said: 15 of 136 without hearing, 3 of 132 hearing, 15 of 134 with the heads shuffled and a similar push. The first run missed the limit I had set by one malformed word; this is the rerun after two fixes. Only lists were tested, and the two often say the same item at the same moment.

## The rules behind the causal claims

1. **Compare with chance.** Parts I chose have to beat parts picked at random.
2. **Remove it and look.** A part only counts as a cause if taking it out changes the answer or its margin.
3. **Test on something new.** The 24 prompts that judged the 8 modules were not used to build the method.
4. **Publish it.** The result tables are here (aggregated; not every per-prompt result is published), and the engine that did the comparison is public.

## The fine print

- "Same bits" was checked on 24 tokens. The attention indexer only starts at 2,052, so that piece was compared on small test models.
- The 85.5% is measured while the model reads the correct text. Writing freely, those 16 heads alone got 15 of 36; all heads except those 16 got 34 of 36; all heads together got 36 of 36.
- The 8-module test covers modules that act on the last token. Removing 8 modules that act on earlier tokens did not beat the random draws.
- All of this is for the `Q8_0` GGUF file. `Q8_0` names the variant: of its 882 tensors, 424 are Q8_0, 324 F32, 133 BF16 and 1 IQ4_NL.
- Findings 8 to 13 come from small samples, mostly with reasoning off, and their result tables are not in this repository yet. I searched and did not find these six results published elsewhere; that does not prove nobody has them.

**Still open:** what each of the 4 streams is for, why `ple_key` is so critical, and the full path of a fact from the question to the answer. The computation is rebuilt and checked on the paths listed above. The meaning of every part is not.

## What is inside

| Folder | Content |
|---|---|
| [QWEN4.md](QWEN4.md) | the full architecture, equations and measurements |
| [TUTORIAL.md](TUTORIAL.md) | pull the router keys and read them, step by step |
| [config](config), [tokenizer](tokenizer) | settings, all 882 tensors, vocabulary, chat template |
| [modules](modules) | the 11,593 modules and the job of each tensor type |
| [weights](weights) | original router keys and decay parameters |
| [ssm](ssm) | Gated DeltaNet: how each head forgets |
| [attention](attention) | what each head reads and brings back |
| [moe](moe) | the 10,240 experts: weights, use and preferred tokens |
| [hyper_connections](hyper_connections) | the 4 streams that cross the model |
| [lens](lens), [embeddings](embeddings) | when the answer becomes readable, and where tokens live |
| [attribution](attribution), [numerics](numerics) | who pushes the answer, and how errors spread |

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

MIT for this work. The files copied from Qwen4 (tokenizer, chat template, metadata and original weights) keep their Apache-2.0 license: see [NOTICE](NOTICE).

Made by Josué Iñaki Pico (Aero-by-AI). Independent work, not affiliated with the Qwen team.
