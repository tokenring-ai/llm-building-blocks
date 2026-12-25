# Short convolution

A causal convolution over the last 2 to 8 tokens, each channel for itself. Recent models put one in front of a linear attention or use one in
place of attention, and block drafters mix the tokens of a block with one. Four operations:

| Operation | Where | |
|---|---|---|
| `silu` | the queries, keys and values of Gated DeltaNet (Qwen3-Next, Qwen3.5) and of Kimi Delta Attention | ends in SiLU |
| `silu_bf16` | the same with activations in bfloat16 | input and output rounded |
| `gated` | the mixer of LFM2 and LFM3 | one gate before, one after |
| `block` | DFlash 2 drafters, around attention and feed-forward | weights of each token, no history |

The convolution that adds its input to the sum and scales it is [`scaled-convolution`](../scaled-convolution/SPEC.md); the one that looks to both sides
is in [`conformer-convolution`](../conformer-convolution/SPEC.md).

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous, float32 except `segment`. `m` tokens, `taps` inputs in a sum, the token's own included.

| Tensor | Shape | |
|---|---|---|
| **`silu`, `silu_bf16`, `gated`** | | |
| `x` | `[m][channels]` | the new tokens; not in `gated` |
| `bcx` | `[m][3][channels]` | `gated` only: a token's gate before, gate after, and input, in this order, as the input projection leaves them |
| `history` | `[taps - 1][channels]` | the inputs before them, **the oldest first**; zeros before the start of a text. Changed in place |
| `weight` | `[channels][taps]` | **the oldest first**: `weight[c][taps - 1]` belongs to the token itself |
| **`block`** | | |
| `x` | `[m][channels]` | |
| `weight` | `[sides][taps][channels]` | **by lag**: `weight[side][0]` belongs to the token itself |
| `own` | `[m][sides][taps][channels / group]` | by lag as well: each token's own part of the weights, one number for `group` neighbouring channels |
| `segment` | `[m]`, int32 | a block of tokens ends where two neighbouring numbers differ |
| **all** | | |
| `y` | `[m][channels]` | output; not the same memory as an input |

The two orders of `weight` are those of the published checkpoints. For Kimi Delta Attention and Gated DeltaNet the channels are the
queries, keys and values one after another; the operation does not care. In `block`, `group` divides `channels` and channel `c` is in group `c / group`, rounded down. `weight` and `own` hold `sides` sets
of weights, because a drafter computes those of its two convolutions, before a layer's attention (or feed-forward) and after it, in one product; `side` says which is used. The parameters `start`, `size` and `length` only shape
the test data.

## With a history

`in[t]` is the token's input below for `t >= 0` and `history[taps - 1 + t]`, as it is, for `t < 0`.

```
silu:       in[t][c] = x[t][c]
silu_bf16:  in[t][c] = bf16(x[t][c])
gated:      in[t][c] = float32(bcx[t][0][c] * bcx[t][2][c])

z[t][c] = sum over i = 0 .. taps - 1 of weight[c][i] * in[t - (taps - 1) + i][c]

silu:       y[t][c] = z / (1 + exp(-z))
silu_bf16:  y[t][c] = bf16(z / (1 + exp(-z)))
gated:      y[t][c] = bcx[t][1][c] * z

history[i] = in[m - (taps - 1) + i]      for i = 0 .. taps - 2
```

- `bf16(v)` is the nearest bfloat16, of two equally near ones the one whose last bit is 0; numbers below `2^-126` are rounded like the others, not
  to zero. **The rounded numbers stay in float32 tensors.** Nothing between the two roundings is rounded: the sum and the SiLU are float32's.
- `float32(v)` is the product rounded once to the nearest float32, halves to even: what one multiplication gives. The sum takes the rounded product too.
- **The history holds what went into the sum**: rounded inputs in `silu_bf16`, products in `gated`. It is never rounded again; a `history` given to
  `silu_bf16` holds bfloat16 numbers.
- The new history is right to the bit, and the same however the tokens are split into calls. With `m < taps - 1` it still holds some of the old rows, moved up.
- A batch gives the same as its tokens one by one, up to the accuracy below.
- There is no bias: the published models have none here.

## `block`

```
lags    = the largest n <= taps for which tokens t - n + 1 .. t have the same segment number and t - n + 1 >= 0
y[t][c] = sum over lag = 0 .. lags - 1 of (weight[side][lag][c] + own[t][side][lag][c / group]) * x[t - lag][c]
```

A token sees the tokens before it in its own block and nothing else; what lies before the block counts as zero. Only a change of
`segment` matters: the numbers may repeat later. Nothing is kept for the next call.

## Accuracy

Every number of `y` counts for itself: `|y - want|` relative to the size of what was added up, since the sum may cancel.

- `gated`: `|gate after| * sum |weight| |in|`. `block`: `sum (|weight| + |own|) |x|`.
- `silu`: `|y| + |silu'(z)| * sum |weight| |in|`, the error of the sum as the SiLU passes it on.
- `1e-20` is added to each size: far into the negative end of the SiLU a result may be 0 or some tiny number.

The bounds are 3e-7 for `silu`, 4e-7 for `gated` and 3.5e-7 for `block`: 5 to 7 float32 roundings for up to 8 products. In `silu_bf16` each number of `y` has to
be `bf16` of some value within `silu`'s bound of the exact one, so that a number next to a tie may go either way; none may be wrong. `history` is exact.

## Sources

Checked in float64 against Hugging Face Transformers at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (Apache-2.0): `causal_conv1d_fn` and
`causal_conv1d_update` of `modeling_qwen3_next.py`, `modeling_qwen3_5.py` and `modeling_kimi_linear.py` with SiLU, and of `modeling_lfm2.py` and
`modeling_lfm3.py` with the gates that `Lfm2ShortConv` and `Lfm3ShortConv` put around them. Whole batches, single tokens and 2 to 8 taps agree to 1e-14, and the histories exactly.
`block` was checked against `build_dflash2_conv` of llama.cpp (`src/models/dflash2.cpp` at `5090ef2882aa8c665218b633b840ef48afd186c0`, MIT), run in float32 on ggml: 300 random cases agree to 1.6e-7 of
the size above. No code was taken from either.

`silu_bf16` is not in published code: Transformers run in bfloat16 rounds the sum before the SiLU as well. Which numbers are rounded, and that the history keeps the rounded
ones, is what tr-infer does. The rounding itself was compared with PyTorch's.
