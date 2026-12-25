# Scaled causal convolution

A short convolution over the last few tokens, each channel for itself, with the input added and the sum scaled so that its size stays about the
same. Inkling 2 Mini runs one over its keys, its values, and the outputs of its attention and its experts. The weights are learned
constants (`static`), or have a second part that each token computes for itself (`dynamic`).

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous, all float32.

| Tensor | Shape | |
|---|---|---|
| `x` | `[m][channels]` | the new tokens |
| `history` | `[taps - 1][channels]` | the inputs before them, **the oldest first**; zeros before the start of a text. Changed in place |
| `weight` | `static`: `[channels][taps]` | **the oldest first**: `weight[c][taps - 1]` belongs to the token itself |
| `weight` | `dynamic`: `[taps][channels]` | **by lag**: `weight[0]` belongs to the token itself |
| `own` | `[m][heads][taps]`, `dynamic` only | by lag as well: each token's own part of the weights, one number for all channels of a head |
| `y` | `[m][channels]` | output; not the same memory as `x` |

The two orders of `weight` are those of the published checkpoints. `heads` divides `channels`; channel `c` is in head `c / (channels / heads)`, rounded
down. `taps` counts the token itself. The parameter `start` only shapes the test data.

## Operations

`in[t]` is `x[t]` for `t >= 0` and `history[taps - 1 + t]` for `t < 0`.

```
static:   y[t][c] = scale * (x[t][c] + sum over lag = 0 .. taps - 1 of weight[c][taps - 1 - lag] * in[t - lag][c])
dynamic:  y[t][c] = scale * (x[t][c] + sum over lag = 0 .. taps - 1 of (weight[lag][c] + own[t][head][lag]) * in[t - lag][c])

both:     history[i] = in[m - (taps - 1) + i]      for i = 0 .. taps - 2
```

- **The token's own input counts twice**: once as it is and once with the weight of lag 0.
- The new history is made of inputs, not outputs, bit for bit. With `m < taps - 1` it still holds some of the old rows, moved up.
- A batch gives the same as its tokens one by one.
- In the models `scale = 1 / sqrt(taps + 1)` for `static` and `1 / sqrt(2 taps + 1)` for `dynamic`: one over the root of the number of terms. An older
  form of the layer has no scale: 1.

## Accuracy

`|y - want|` in L2 norm over 16 neighbouring channels of a token, relative to the same norm of `scale * (|x| + sum |weight| |in|)`, the sizes of the
terms: their sum may cancel. The bound is 3e-7, five float32 roundings. `history` is exact.

## Sources

Checked in float64 against Hugging Face Transformers, `models/inkling2_loop/modeling_inkling2_loop.py` at
`f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (Apache-2.0): `causal_conv1d_fn`, `causal_conv1d_update`, `dynamic_causal_conv1d_fn` and
`dynamic_causal_conv1d_update`, with the residual and the scale that its `ShortConvolution` and `DynamicShortConvolution` put around them. Batches and
single tokens with 2, 4 and 5 taps agree to 3e-16. No code was taken from it.
