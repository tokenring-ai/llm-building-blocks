# Gate and convolution of a Conformer layer

The convolution module of Conformer audio encoders (FastConformer, Parakeet, and the audio part of several language models): a gate halves the
channels, a depthwise convolution mixes neighbouring rows, then come a batch norm with fixed statistics and a SiLU. A row is a time step.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

**How it differs from [`scaled-convolution`](../scaled-convolution/SPEC.md):** that one is causal and keeps a history from call to call, adds its input, scales the
sum, and has at most 8 taps. Here the whole clip is there at once, a row sees rows on both sides, there is a bias, a norm and an activation, and
no input is added.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| norm of the hidden state, projection to `2 * channels` | not here |
| gate, zeros for the padding | `gate` |
| depthwise convolution, batch norm, SiLU | `convolve` |
| projection back, adding the input | not here |

## Shapes

Row-major and contiguous, all float32.

| Tensor | Shape | |
|---|---|---|
| `x` | `gate`: `[n][2 * channels]`; `convolve`: `[n][channels]` | input |
| `weight` | `[channels][taps]` | the tap for the earliest row first |
| `bias` | `[channels]` | zeros if the model has none |
| `norm_scale`, `norm_shift` | `[channels]` | the batch norm as one product and one sum, see below; only if `norm` is 1 |
| `y` | `[n][channels]` | output; not the same memory as an input |

| Parameter | |
|---|---|
| `n`, `channels` | rows, channels after the gate |
| `valid` | `gate`: how many rows count, 0 to `n`; the rest is padding |
| `taps` | the size of the kernel |
| `before` | how many of the taps lie before the row itself, 0 to `taps - 1` |
| `norm`, `silu` | 1: with that step; 0: without |

The parameters `spread` and `cancel` only shape the test data.

## Operations

### `gate`: `x` -> `y`

```
y[r][c] = x[r][c] / (1 + exp(-x[r][channels + c]))      for r < valid
y[r][c] = 0                                             otherwise, whatever x holds there
```

A factor below 2^-100 may as well be 0.

### `convolve`: `x, weight, bias` (`, norm_scale, norm_shift`) -> `y`

```
z[r][c] = bias[c] + sum over j < taps of weight[c][j] * x[r + j - before][c]      rows outside of 0 .. n - 1 count as zeros
z[r][c] = z[r][c] * norm_scale[c] + norm_shift[c]                                 if norm
y[r][c] = z[r][c] / (1 + exp(-z[r][c]))                                           if silu, otherwise z[r][c]
```

- It does not know about padding: the gate has made those rows zero, and the outputs there are computed like all others, as in the models.
- **The norm** is a batch norm whose statistics are fixed: `norm_scale = gamma / sqrt(var + eps)` and `norm_shift = beta - mean * norm_scale`, computed once.
  One can go further and fold both into `weight` and `bias`.

## How models differ

- **`before`** is `(taps - 1) / 2` in ordinary encoders, with an odd number of taps, and `taps - 1` in causal ones for streaming. FastConformer and
  Parakeet have 9 taps, the first Conformers 31 or 32.
- **The norm** is a layer norm over the channels in some models, mostly streaming ones. That is not here: use `norm = 0`, `silu = 0`, and do both afterwards.
- **A gate with another activation** (ReLU or SiLU for the sigmoid) exists in NeMo as an option. Not here.
- Caches of earlier rows for streaming are not here.

## Accuracy

`|got - want|` in L2 norm over 16 neighbouring channels of a row, relative to the same norm of the output for `gate`, and for `convolve` of the sizes of the
terms before the SiLU, `(|bias| + sum |weight| |x|) |norm_scale| + |norm_shift|`: their sum may cancel. The bounds and where they come from are in [`cases.py`](cases.py).

## Sources

Compared in float64: `ConformerConvolution` of NVIDIA NeMo at `ddcb2d6935045a556329f1afa653b8d918c36479` (v2.5.0) and the Parakeet encoder's convolution module of
Hugging Face Transformers at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (both Apache-2.0; no code was taken), both operations together with the batch norm in
evaluation mode. They agree to 3e-16.
