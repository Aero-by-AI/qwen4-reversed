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

## What I found, and how I checked it

### 1. The whole computation is rebuilt, bit for bit
The equations in [QWEN4.md](QWEN4.md) cover every step, from embedding to logits.

**Check:** I wrote an engine from zero, [Demiurge](https://github.com/Aero-by-AI/demiurge), and compared it with the CPU reference code of gufo 0.42 on the same file. 24 real tokens, 63,326,236 values, not one different bit.

### 2. Remove 8 parts out of thousands and the answer changes
I can point to the modules that push the model toward a word.

**Check:** I removed the 8 modules I had pointed to, in 24 prompts kept aside for the test. The answer changed in 11. Removing 8 random modules changed it in 2 of 120 tries.

### 3. 16 attention heads do most of the remembering
Out of 160 heads, 16 carry most of the old facts of a conversation.

**Check:** I hid the old context from every head, then gave it back to those 16 only. Correct fact tokens went from 42.1% to 85.5%. The best random group of 16 reached 66.9%.

### 4. Its running memory fades by half in about 12 tokens
30 of the 40 layers keep a memory that decays. The old facts survive through the other 10.

**Check:** I read the decay of all 960 memory heads from the weights (median 20.8 tokens), then measured it on real text (11.4 to 12.3). The text speeds up the forgetting.

### 5. One matrix can shut the whole model down
`ple_key` belongs to a lookup table that is used in a single layer.

**Check:** I set it to zero. Correct answers went from 96 of 176 to 0 of 176.

### 6. The smallest possible nudge changes 1 prediction in 6
Move the last bit of the values in layer 0 and 16% of the next-token predictions change.

**Check:** I repeated the nudge at ten depths (1,019 tokens; the last two on 418). The effect shrinks layer by layer and reaches zero at the end. With the choice of experts frozen, it drops about 14 times: the expert routing is what amplifies it.

### 7. Digits have their own place in the model
Each digit from 1 to 9 has a dimension of its own in the output vocabulary. The same one answers to `6`, `６` and `六百` (six hundred).

**Check:** I compared all 2,048 dimensions with a random control. 774 stand out for specific tokens.

## The rules behind every number

1. **Compare with chance.** Parts I chose have to beat parts picked at random.
2. **Remove it and look.** A part only counts as a cause if taking it out changes the answer.
3. **Test on something new.** The 24 prompts that judged the 8 modules were not used to build the method.
4. **Publish it.** The result tables are here, and the engine that did the comparison is public.

## The fine print

- "Same bits" was checked on 24 tokens. The attention indexer only starts at 2,052, so that piece was compared on small test models.
- The 85.5% is measured while the model reads the correct text. Writing freely, those 16 heads alone got 15 of 36; all heads together got 36 of 36.
- All of this is for the `Q8_0` GGUF file.

**Still open:** what each of the 4 streams is for, why `ple_key` is so critical, and the full path of a fact from the question to the answer. The computation is rebuilt and checked on the paths listed above. The meaning of every part is not, for this or any other large model.

## What is inside

| Folder | Content |
|---|---|
| [QWEN4.md](QWEN4.md) | the full architecture, equations and measurements |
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
