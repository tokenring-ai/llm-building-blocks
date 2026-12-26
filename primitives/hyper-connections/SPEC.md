# Hyper-connections

A residual connection of several streams. A token carries `hc` rows of `h` numbers in place of one. Before each
block (attention, feed-forward) the streams are mixed into the block's one input row, with gates that depend on the
token; after it, the block's output is added to every stream, each with a gate of its own.

The streams are never mixed with each other here. Where they are, by a matrix made doubly stochastic, the
residual is mHC: see [`sinkhorn`](../sinkhorn/SPEC.md), whose layouts and names this file shares.

Papers: [Hyper-Connections](https://arxiv.org/abs/2409.19606) for the idea. The two kinds below are not in it; they are
defined by published model code, and were checked against it (transformers, `main` of December 2026):

| Kind | Model | Gates into the block | Code |
|---|---|---|---|
| **scalar gates** | Hy4-flash (`hy_v4`): `hc = 4`, `h = 3072` | one number a stream | `modeling_hy_v4.py`, `HYV4HyperConnection` at `2c43ed3a` |
| **channel gates** | Qwen3.8-Flash-Next (`qwen4_exp`): `hc = 4`, `h = 2560` | one number a stream **and channel**, from a low-rank product | `modeling_qwen4_exp.py`, `Qwen4ExpTextGatedResidual` at `6368664f` |

Both have one number a stream for the way back. [`reference.py`](reference.py) is this file as code, in float64, and
decides any disagreement.

## Shapes

All tensors are float32, row-major and without padding, except where uint16 is written: those hold bfloat16 bits.
`m` is the number of tokens, `h` the hidden size, `k = hc * h`. Tokens do not see each other.

| Tensor | Shape | |
|---|---|---|
| `streams` | `[m][hc][h]` | the residual streams |
| `y` | `[m][h]` | the block's output |
| `x` | `[m][h]` | the block's input |
| `post`, `next_post` | `[m][hc]` | gates of the way back, ready to multiply with |
| **scalar gates** | | |
| `W` | `[2 hc][k]` | gate projection: first the `hc` rows of the gates in, then those of `post` |
| `scale`, `base` | `[2]`, `[2 hc]` | gate scales and offsets |
| `norm` | `[h]` | weight of an RMS norm |
| **channel gates** | | |
| `norms` | `[hc][h]` | weight of the RMS norm, a row for each stream |
| `inject` | `[hc][k]` | projection to `post`: row `i` gives stream `i`'s gate |
| `xn` | `[m][hc][h]` | the normalised streams |
| `gates` | `[m][hc][h]` | gates in, before the sigmoid |

`sigmoid(z) = 1 / (1 + exp(-z))`. `rms(v, eps) = v / sqrt(mean(v^2) + eps)`, the mean over all numbers of `v`.
Norm weights are multiplied with as they are. (Qwen's checkpoint stores `weight - 1`: add 1 first.)

## Scalar gates

### `pre`: `streams, W, scale, base, norm` -> `x, post`

```
flat    = streams[t] as one row of k numbers
mixes   = W . rms(flat, mix_eps)
gate[i] = sigmoid(mixes[i] * scale[0] + base[i]) + gate_eps
post[i] = magnitude * sigmoid(mixes[hc + i] * scale[1] + base[hc + i]) + gate_eps
z       = sum over i of gate[i] * streams[t][i]          (the streams as they are, not normalised)
x       = rms(z, rms_eps) * norm
```

Parameters: `m`, `hc`, `h`, `mix_eps`, `rms_eps`, `gate_eps`, `magnitude`. Hy4-flash: `1e-5`, `1e-5`, `1e-6`, `2`. The
product with `W` is part of the operation: it has only `2 hc` rows, and the same numbers are read again for `z`.
`rms(z) * norm` is the block's own input norm (`input_layernorm`, `post_attention_layernorm`).

### `norm_post`: `streams, y, post, norm` -> `streams`, in place

```
streams[t][i] += post[t][i] * (rms(y[t], rms_eps) * norm)
```

Parameters: `m`, `hc`, `h`, `rms_eps`. For blocks whose output is normalised before it is added, as Hy4-flash's are
(`post_proj_norm`, `post_fc2_norm`, `combine_output_norm`). Without that norm, use `post`.

The model's output head mixes the streams the same way with `hc` rows of its own and no `post`: call `pre` with `hc` more
rows of zeros in `W` and `base`, and ignore `post`.

## Channel gates

A block's input takes three steps, and the two matrix products between them are ordinary ones
(see [`dense-matmul`](../dense-matmul/SPEC.md)):

```
xn, post = norm_inject(streams)
low      = W_down . xn[t]            [rank][k], xn[t] as one row of k numbers      a matrix product
low      = silu(low / hc)            silu(z) = z * sigmoid(z)
gates    = W_up . low                [k][rank]                                     a matrix product
x        = mix(xn, gates)
```

### `norm_inject`: `streams, norms, inject` -> `xn, next_post`

```
xn[t][i]        = rms(streams[t][i], rms_eps) * norms[i]                 each stream has its own mean
next_post[t][i] = 2 * sigmoid((inject[i] . xn[t]) / hc)                  xn[t] as one row of k numbers
```

Parameters: `m`, `hc`, `h`, `rms_eps`. Qwen3.8-Flash-Next: `1e-6`. `streams` is not changed.

### `mix`: `xn, gates` -> `x`

```
x[t] = (sum over i of xn[t][i] * sigmoid(gates[t][i])) / hc              channel by channel
```

Parameters: `m`, `hc`, `h`.

### `post`: `streams, y, post` -> `streams`, in place

```
streams[t][i] += post[t][i] * y[t]
```

Parameters: `m`, `hc`, `h`.

### `post_norm_inject`: `streams, y, post, norms, inject` -> `streams, xn, next_post`

`post`, then `norm_inject` of the new streams: the end of one block and the beginning of the next (`norms` and `inject`
are the next block's). `streams` is changed in place. Parameters: `m`, `hc`, `h`, `rms_eps`. It is one
operation because the new numbers are at hand when their squares are summed.

## The whole read in one operation

A block's read as one operation, with its three matrices in GGUF's `Q8_0`. Apart, for a single token, most of the time goes into
starting five kernels and writing numbers that are read once.

### `read_q8`: `streams, norms, inject_q8, down_q8, up_q8` -> `x, next_post`

```
xn, next_post = norm_inject(streams), with inject = the weights of inject_q8
low[t][r]     = silu((W_down[r] . xn[t]) / hc)                           silu(z) = z * sigmoid(z)
gates[t]      = W_up . low[t]
x             = mix(xn, gates)
```

| Tensor | Shape | |
|---|---|---|
| `inject_q8` | uint8 `[hc][k / 32 * 34]` | `inject` |
| `down_q8` | uint8 `[rank][k / 32 * 34]` | `W_down`, `[rank][k]` |
| `up_q8` | uint8 `[k][rank / 32 * 34]` | `W_up`, `[k][rank]` |

Each 34 bytes are 32 columns of a row: a little-endian float16 `d` and 32 int8 `q`, of which -128 is allowed; the weight is `d * q`
([`quantized-matmul`](../quantized-matmul/SPEC.md#blocks)). They are used as they are: neither activations nor weights are rounded further
than to float32. Parameters: `m`, `hc`, `h`, `rank`, `rms_eps`; `h` and `rank` are multiples of 32. `streams` is not changed.
Qwen3.8-Flash-Next has `rank = 320`.

### `post_read_q8`: `streams, y, post, norms, inject_q8, down_q8, up_q8` -> `streams, x, next_post`

`post`, then `read_q8` of the new streams. `streams` is changed in place.

## The rounded forms

`bf16(v)` is the nearest bfloat16, of two equally near ones the one whose last bit is 0. A number smaller than `2^-126` in size
may also become 0, of either sign.

- **`norm_inject_bf16`** and **`post_norm_inject_bf16`**: `xn` is uint16, `bf16(xn[t][i])`, for a matrix product that
  takes bfloat16. `next_post` is computed from the numbers **before** they are rounded, and `streams` is not rounded.
- **`mix_bf16`**: `xn` and `gates` are uint16. They are read exactly; `x` is float32 and not rounded.

## Accuracy

Each output is compared with the float64 reference, one row at a time: a token's row for `x`, one
stream of one token for `streams` and `xn`, so that a small stream counts as much as a large one. Each of the gates `post` and
`next_post` counts for itself: its relative error is divided by `1 + s`, where `s` is the root of the sum of the squares
of the terms added up in front of the sigmoid (the sigmoid makes their absolute error a relative one); gates below the
smallest normal float32 count as that. The row `x` of `pre` is a sum weighted by such gates: its error is divided by the
largest `1 + s` of its token's gates, and, where the streams cancel, by the size of the terms over that of their sum.
Plain float32 sums do no better. The row `x` of a whole read is weighted by gates as well: its error is divided by the size of the
row, or of the terms where the streams cancel, plus that of what an error of 1 in all terms of the sums behind the gates would do to it
(`read_size` in `cases.py`). For `xn` in bfloat16 the
error is the share of numbers in the worst row that are not the rounding of any value within a relative `1e-6` of the exact
one: none may be wrong. The bounds are in [`cases.py`](cases.py).
