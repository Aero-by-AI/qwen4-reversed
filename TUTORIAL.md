# What is an expert listening for?

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](README.md#about-the-method)*

Expert 107 in layer 30 of Qwen4-35B-A3B has a key. Read against the model's own vocabulary, that key says:

`pregnancy  baby  pregnant  birth`

This page shows how to get there with two short scripts, and then why you should not believe it too quickly. You need Python and NumPy. You do not need a GPU, or the full model: the scripts read about 85 MB.

## The idea in three lines

Each of the 40 layers has 256 experts, and only 8 work on each token. Every expert owns a **router key**, a row of 2,048 numbers. The layer multiplies the current state by all 256 keys, and the 8 highest scores win.

So a key describes the kind of state that wakes its expert. The question is how to read it.

## 1. Pull the keys

The official files start with a header that says where each tensor lives. Ask the server for just those bytes, and one layer of keys costs 1 MB.

Save as `pull.py`:

```python
import json, struct, urllib.request
import numpy as np

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"

def fetch(name, first=None, last=None):
    span = {} if first is None else {"Range": f"bytes={first}-{last}"}
    with urllib.request.urlopen(urllib.request.Request(REPO + name, headers=span), timeout=60) as r:
        if first is not None and r.status != 206:
            raise RuntimeError("the server ignored the byte range; stopping before it sends the whole file")
        return r.read()

def pull(tensor, rows=None):
    """One tensor (or its first rows) from the official files, without the rest."""
    shard = json.loads(fetch("model.safetensors.index.json"))["weight_map"][tensor]
    size = struct.unpack("<Q", fetch(shard, 0, 7))[0]
    info = json.loads(fetch(shard, 8, 7 + size))[tensor]
    assert info["dtype"] == "BF16", info["dtype"]
    height, width = info["shape"]
    height = min(rows or height, height)
    start = 8 + size + info["data_offsets"][0]
    raw = fetch(shard, start, start + height * width * 2 - 1)
    # BF16 is the top half of a float32: shift it back up
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(height, width)

def router_keys(layer):
    return pull(f"model.language_model.layers.{layer}.mlp.gate.weight")

if __name__ == "__main__":
    keys = router_keys(30)
    print(keys.shape)
    print(keys[0, :6])
```

```
$ python pull.py
(256, 2048)
[-0.01037598  0.01599121  0.0001092  -0.01483154  0.0078125   0.00104523]
```

256 experts, 2,048 numbers each. That was the easy part: those numbers mean nothing by themselves.

*All 40 layers are also in [weights/moe_router_keys](https://github.com/Aero-by-AI/qwen4-reversed/tree/main/weights/moe_router_keys), already separated. In the GGUF format the tensor is called `ffn_gate_inp`.*

## 2. Remove what every key has in common

Compare two random keys from layer 30 and they look alike: the median cosine is 0.48. That is not because the experts do the same job. All the keys carry the same common part, which adds the same amount to all 256 scores and so never decides who wins.

Subtract the layer's average key and the median drops to about zero (-0.015). What is left is what makes each expert different. Skip this step and you mostly read the layer, not the expert.

## 3. Ask which words the key points to

The last matrix of the model, `lm_head`, has one row of 2,048 numbers per token. Compare a key with those rows and see which tokens come first.

You also need to know what luck looks like, because the best of 20,000 tokens always looks good. So the script shuffles the numbers inside each key and asks the same question. A key only counts if it beats 95% of the shuffled ones.

Save as `words.py`, next to `pull.py`:

```python
import os, sys, urllib.request
import numpy as np
from pull import pull, router_keys

TOKENS = 20000   # the first 20,000 rows: mostly short, common pieces (about 82 MB)
VOCAB = "https://raw.githubusercontent.com/Aero-by-AI/qwen4-reversed/main/tokenizer/vocab_readable.tsv"

def token_names():
    lines = urllib.request.urlopen(VOCAB, timeout=60).read().decode("utf-8").splitlines()
    return [line.split("\t")[1] for line in lines[:TOKENS]]

def output_table():
    if not os.path.exists("lm_head.npy"):
        np.save("lm_head.npy", pull("lm_head.weight", rows=TOKENS))
    table = np.load("lm_head.npy")
    table = table - table.mean(axis=0)
    return table / np.linalg.norm(table, axis=1, keepdims=True)

def peaks(directions, table):
    """How far the best token stands out from all the others, in standard deviations."""
    score = directions @ table.T
    z = (score - score.mean(axis=1, keepdims=True)) / score.std(axis=1, keepdims=True)
    return z.max(axis=1), z

if __name__ == "__main__":
    layers = [int(a) for a in sys.argv[1:]] or [12, 30]
    names, table = token_names(), output_table()
    rng = np.random.default_rng(0)
    for layer in layers:
        keys = router_keys(layer)
        own = keys - keys.mean(axis=0)                 # what this key does not share with the layer
        shuffled = rng.permuted(np.repeat(own, 4, axis=0), axis=1)   # same numbers, wrong places
        limit = np.percentile(peaks(shuffled, table)[0], 95)
        best, z = peaks(own, table)
        print(f"\nlayer {layer}: {np.mean(best > limit):.0%} of the keys beat the shuffled ones (5% expected by chance)")
        for expert in np.argsort(-best)[:8]:
            top = np.argsort(-z[expert])[:6]
            print(f"  expert {expert:3d}  z {best[expert]:4.1f}  " + "  ".join(names[t] for t in top))
```

```
$ python words.py 12 30
layer 12: 19% of the keys beat the shuffled ones (5% expected by chance)
  expert  59  z  9.6  ␣rather  ␣instead  ␣Instead  _only  .u  -only
  expert 140  z  8.0  ␣tomorrow  ␣upcoming  ␣soon  ␣future  ␣currently  ␣will
  expert 154  z  7.0  -like  -style  Like  Session  ␣Session  like
  expert 214  z  6.5  ␣previously  ␣recently  ␣earlier  ecess  acion  previous
  expert  94  z  6.4  ␣names  ␣titles  ␣name  ␣title  ␣prefix  ␣suffix
  expert 201  z  5.7  ␣compared  angular  vs  used  ␣carried  ius
  expert  93  z  5.6  most  iest  ␣biggest  ␣greatest  ever  est
  expert 132  z  5.6  ␣version  ␣versions  _VERSION  ␣era  ␣Version  ␣legacy

layer 30: 68% of the keys beat the shuffled ones (5% expected by chance)
  expert 232  z 12.9  ␣YouTube  ␣Instagram  ␣Twitter  ␣Facebook  Facebook  ␣tweet
  expert 151  z 12.7  ␣email  ␣Email  Email  ␣emails  ␣mail  email
  expert 107  z 12.2  ␣pregnancy  ␣baby  ␣pregnant  ␣birth  ␣Baby  ␣gest
  expert 182  z 12.0  ␣married  ␣marriage  ␣wife  ␣father  ␣parents  ␣family
  expert  71  z 11.2  ␣research  ␣studies  ␣Research  ␣researchers  ␣papers  ␣Studies
  expert   6  z 11.1  ␣font  font  Typography  .font  _font  ␣Font
  expert 164  z 10.8  ␣users  ␣people  ␣students  users  ␣players  ␣anyone
  expert 114  z 10.5  ␣left  -left  _left  .left  Left  ␣Left
```

`␣` is a space before the word, and `z` is how far the best token stands out from the rest. Try other layers: `python words.py 0 20 39`.

The words in layer 30 are hard to dismiss as noise. It is tempting to stop here and write "expert 107 is the pregnancy expert".

## 4. Now try to break it

If the label is right, expert 107 should be called more often when those words show up. I checked that on routes recorded from the real model: 37 texts, 10,500 tokens. For each readable key I took its 50 favorite tokens and counted the calls. 1.0 means "no more than usual".

| Layer | The token is being read | The token comes next | Best of 20 random draws (read / next) |
|---|---|---|---|
| 12 | 1.14 | 0.60 | 2.21 / 2.19 |
| 24 | **2.08** | 1.45 | 1.69 / 1.66 |
| 30 | 1.23 | 1.29 | 1.35 / 1.32 |
| 36 | 0.98 | **1.58** | 1.60 / 1.28 |
| 39 | 1.25 | **2.11** | 1.40 / 1.37 |

In a random draw, each expert is judged by another expert's word list. Bold beats all 20 draws.

Layer 30 has the prettiest labels and does not pass. Layers 24, 36 and 39 do, and in the last two the match is with the token the model is **about to write**, not the one it is reading.

Why would a clear label fail? The router does not see the state in the same form as `lm_head`: before it, the layer mixes 4 streams with their own gains. And 37 texts are few for words like "pregnancy". So the honest reading is: **the key gives you a guess about the expert, and the routes tell you whether the guess holds.**

## What you can and cannot say

- **You can say** that many keys point to a clear group of words, far more in layer 30 than in layer 12.
- **You cannot say** that the expert "knows" the subject. The key decides when it is called; what it does is in its other weights.
- **You cannot say** that the label predicts the calls, unless you check it in that layer.

But the keys do matter as a set. Running the model in [Demiurge](https://github.com/Aero-by-AI/demiurge) with every expert holding its neighbor's key, 3 of 3 answers broke: two repeated the question, one repeated a symbol.

## Fine print

- Percentages depend on the choices. [layer_summary.tsv](https://github.com/Aero-by-AI/qwen4-reversed/blob/main/moe/layer_summary.tsv) uses the whole vocabulary, keeps the common part and gives 1.6% for layer 12 and 52% for layer 30. Here it is 20,000 tokens without the common part. The contrast between layers appears in both.
- Shuffling breaks the structure of a key, so it is an easy control to beat. The routes in step 4 are the harder one.
- Step 4 was designed after a first, broader comparison showed almost nothing outside layer 39. Seven layers were tested; the other two were 0, which failed, and 18, which passed by a hair (2.02 against 1.99, next token).
- The recorded routes are not published, so step 4 cannot be repeated from this page alone. They came from the `Q8_0` GGUF.
