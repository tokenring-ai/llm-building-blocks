# Attention residuals

The residual connection of models with block attention residuals: a layer does not get the sum of everything before
it, but chooses. A token keeps a set of slots: its embedding, one for each finished block of layers, and the running
sum of the block it is in. A learned query attends to the slots, each normalised to be a key, and what it reads is the
layer's input. A looped model, which goes through some of its layers several times, does this once more over the slots of
the pass before, and mixes the message into the input through a gate of low rank.

Three operations: `read`; `read_norm`, a read and the normalisation every layer starts with; and `merge_bf16`, a read and the gate.

Paper: [Attention Residuals](https://arxiv.org/abs/2603.15031). This file fixes the exact inference arithmetic. It was checked against
[transformers](https://github.com/huggingface/transformers) at `6173a2f6` (`models/inkling2_loop/modeling_inkling2_loop.py`: `Inkling2LoopBlockAttentionResidual`,
`Inkling2LoopMessageAttentionResidual`, `Inkling2LoopMessageGate`), [SGLang](https://github.com/sgl-project/sglang) at `9caefef2`
(`python/sglang/srt/layers/attn_residual.py`) and the pseudocode of
[the authors' repository](https://github.com/MoonshotAI/Attention-Residuals).
[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous. `m` is the number of tokens, `h` the hidden size. `reads` reads of the same slots, each with a query
of its own, are done at once: a layer may read separate inputs for its queries, keys and values.

| Tensor | Type and shape | |
|---|---|---|
| `slots` | float32 `[m][slots][h]` | the residual |
| `src` | int32 `[n_src]` | the slots that are read, all different. The others may hold anything, also NaN, and must not matter. |
| `q` | float32 `[reads][h]` | the queries |
| `norm` | float32 `[reads][h]` | `read_norm` only: the weights of the RMS norm that follows |
| `dest` | float32 `[dests][m][h]` | `merge_bf16` only: what the message goes into. `dests` is `reads`, or 1: then all reads share it. |
| `down` | bfloat16 `[reads][rank][2 h]` | `merge_bf16` only: the gate's first matrix, of `rank` rows |
| `forget`, `gain` | bfloat16 `[reads][h][rank]` | `merge_bf16` only: its two others, of `h` rows |
| `u`, `x`, `merged` | float32 `[reads][m][h]` | the results of `read`, `read_norm` and `merge_bf16` |

A bfloat16 is given as uint16: the upper 16 bits of the float32 with the same value. Nothing is changed in place.

Parameters: `m`, `slots`, `h`, `n_src` (1 to 16), `reads` (1 to 4), `scale`, `eps`; `normalize_values` for `read` and `read_norm`;
`rank` and `dests` for `merge_bf16`. (`sharp`, `peak`, `cancel` and `gate` only shape the test data.)

## Operations

For each read `r` and each token `t`; all sums and means are over the `h` channels unless it says otherwise.

### `read`: `slots, src, q` -> `u`

```
v[i] = slots[t][src[i]]                              for i < n_src
k[i] = v[i] / sqrt(mean(v[i]^2) + eps)
a    = softmax over i of scale * sum(q[r] * k[i])
u    = sum over i of a[i] * k[i]                     normalize_values = 1
u    = sum over i of a[i] * v[i]                     normalize_values = 0
```

Models differ in the last step, the scale and the epsilon:

| | `normalize_values` | `scale` | `eps` | `q` |
|---|---|---|---|---|
| Inkling 2 (loop) | 1 | `1 / sqrt(h)` | 1e-6 | the learned query |
| Kimi K3 | 0 | 1 | the model's | the learned query times the weights of the keys' RMS norm, channel by channel |

A slot may be all zeros, as the running sum is where a block begins. Its key is then zero, not NaN: `eps` is inside the root.

### `read_norm`: `slots, src, q, norm` -> `x`

```
u = read(slots, src, q)
x = u / sqrt(mean(u^2) + eps) * norm[r]
```

The same `eps` as in the read. The read before a model's output head is this one, with `reads = 1`.

### `merge_bf16`: `slots, src, q, dest, down, forget, gain` -> `merged`

```
msg    = read(slots, src, q)                         with normalize_values = 1
d      = dest[r][t], or dest[0][t] if dests = 1
pair   = d / sqrt(mean(d^2) + eps), then msg / sqrt(mean(msg^2) + eps)       2 h numbers
z      = bf16(down[r] . bf16(pair))                                          rank numbers
merged = (1 - tanh(forget[r] . z)) * d + tanh(gain[r] . z) * msg
```

`bf16` rounds to the nearest bfloat16, halves to the even one. `dest` and `msg` themselves are not rounded, nor is anything after `z`.

This is what a checkpoint in bfloat16 computes in transformers: there, `down` is a layer in the checkpoint's type, whose input and output have that
type, and the rest is float32. The rounding is part of the definition, hence the name. Against the same gate without
it, the results differ by 0.1 to 0.3% in the largest channel. There is no unrounded operation here.

## What is not here

What else a model does with the slots is an addition or a copy, for the caller to do where it suits: adding a sublayer's output to
the running sum; at a block's end, storing that sum as a slot and starting again from zero; and a first layer that takes the embedding as it is.

## Accuracy

Each token of each read is compared with the float64 reference by itself, by relative L2 error, so that one wrong token is
not averaged away. The bounds are in [`cases.py`](cases.py). In two places the plain relative error would ask for what float32 cannot give
(`errors` there has the details):

- **Sources that cancel, and steep weights.** The error of a read is not taken relative to `|u|`, which cancelling sources can make very small, but
  to `sum over i of a[i] |v[i]| + a[i] L[i] |v[i] - u|`, where `L[i]` is `scale` times the sum of the absolute values of the terms of logit `i`. That is how much
  the sums can be off by, in units of float32's precision. For `merge_bf16` the terms of the gate's products are counted in the same way.
- **Rounding that may go either way.** What `bf16` rounds was computed in float32. If it lies within float32's error of the middle between
  two bfloat16, both are right, and the results differ by more than the bound. A token of `merge_bf16` over the bound is compared again with the `z` that
  fits it best among those float32's errors allow.

Sums over the channels need more than one running float32 total at the usual widths. The partial sums of vector code are nearly always enough; with one
huge element among thousands of small ones they are not, and the sums have to start again now and then.
