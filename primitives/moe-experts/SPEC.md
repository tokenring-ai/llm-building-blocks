# Mixture-of-experts step

The sparse feed-forward layer of models such as DeepSeek-V3 and Qwen3-MoE: from the router's logits
and the hidden states, choose `k` of `n` experts for each token, send the token through the gated
feed-forward network of each, and add up what comes out, weighted.

Papers: [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Qwen3](https://arxiv.org/abs/2505.09388).
This file fixes the exact inference arithmetic. [`reference.py`](reference.py) is the same thing as
code, in float64, and decides any disagreement.

The reference's `experts` gives the numbers of `Qwen3MoeExperts` of
[transformers](https://github.com/huggingface/transformers) 5.27.1 in float64, to 1e-14, for all types, with
the weights decoded by ggml's Python package, by compressed-tensors 0.21.0 (NVFP4, MXFP4, its integers), by PyTorch's own FP8 type, by
AutoAWQ, by MLX, or for GPTQ from its rows read as one long integer (`type` 101 and above with transformers 5.17.0). So does
`experts_f16`, with that class's activations and weights converted by PyTorch. That class has no `act` 1; it was compared with a
separate program in PyTorch, float64 as well. For `experts_quant` the same class with
compressed-tensors' `fake_quantize` and PyTorch's bfloat16 conversion gives the same result, but for
some tokens whose sums lie next to the middle of two bfloat16; those are within what `errors()` accepts.

## Shapes

All tensors are row-major and contiguous. `m` is the number of tokens, `n` the number of experts, `k`
the experts of a token (1 to `n`), `h` the hidden size and `ffn` the experts' intermediate size.

| Tensor | Type and shape | |
|---|---|---|
| `logits` | float32 `[m][n]` | the router's matrix product; finite, or -infinity to rule an expert out |
| `bias` | float32 `[n]` | added to the scores for the choice only; zeros if the model has none |
| `idx` | int32 `[m][k]` | the chosen experts |
| `weight` | float32 `[m][k]` | their weights |
| `x` | float32 `[m][h]` | hidden states |
| `gate`, `up` | uint8 `[n][ffn][row bytes of h columns]`; uint16 for `type` 30; see below for 200 to 204 | weights, expert after expert |
| `down` | uint8 `[n][h][row bytes of ffn columns]`; uint16 for `type` 30; see below for 200 to 204 | |
| `gate_scale`, `up_scale` | uint8 `[n][ffn][h / 16]` | `type` 100: E4M3 codes |
| `down_scale` | uint8 `[n][h][ffn / 16]` | `type` 100 |
| `gate_scale`, `up_scale`, `down_scale` | float32 `[n]`; `[n][rows]`; `[n][ceil(rows / 128)][ceil(columns / 128)]` | `type` 101; 102; 103 |
| `gate_scale`, `up_scale`, `down_scale` | uint8 `[n][rows][columns / 32]` | `type` 104: E8M0 bytes |
| `gate_scale`, `gate_zero`, `gate_bias`, and so for `up`, `down` | see below | `type` 200 to 204 |
| `gate_global`, `up_global`, `down_global` | float32 `[n]` | `type` 100 only: each expert's global scales; they divide |
| `x_scale`, `f_scale` | float32 `[n]` | `experts_quant` only: each expert's static scales of the activations |
| `y` | float32 `[m][h]` | the sum over the token's experts |

`logits` and `x` belong to the same tokens. Nothing is changed in place: `y` is written, not added to.

### Weights

All three tensors have the same `type`. There is no padding between rows, matrices or experts.

| `type` | | Columns are a multiple of | Bytes of a row |
|---|---|---|---|
| 2, 3, 6, 7, 8 | GGUF `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` | 32 | `columns / 32` times 18, 20, 22, 24, 34 |
| 10, 11, 12, 13, 14 | GGUF `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | 256 | `columns / 256` times 84, 110, 144, 176, 210 |
| 30 | bfloat16 | 1 | `columns * 2` |
| 100 | NVFP4 | 16 | `columns / 2`, and `columns / 16` of scales |
| 101, 102, 103 | FP8 with a scale for an expert's matrix, for a row, for 128 x 128 weights | 32 | `columns` |
| 104 | MXFP4 | 32 | `columns / 2`, and `columns / 32` of scales |
| 200, 201, 202, 203, 204 | grouped integers: AWQ, GPTQ, compressed-tensors packed, compressed-tensors int8, MLX | 32, and `group` | `columns * bits / 8` |

The columns are `h` for `gate` and `up`, `ffn` for `down`; the rows are the other one of the two.

- **GGUF blocks** are byte for byte as defined in
  [the block-quantized matrix product](../quantized-matmul/SPEC.md#blocks). This is what
  `ffn_gate_exps.weight`, `ffn_up_exps.weight` and `ffn_down_exps.weight` of a GGUF file hold (ggml's
  `ne` is `[h, ffn, n]`, `[h, ffn, n]`, `[ffn, h, n]`). The numbers are ggml's.
- **bfloat16** (ggml's number 30 too) is the upper half of a float32: sign, 8 bits of exponent, 7 of mantissa.
  All weights are finite.
- **NVFP4** is `format` 0 of [the matrix product with NVFP4 weights](../float-quant-matmul/SPEC.md#shapes), whose
  numbers, order of the nibbles and scales are used here as they are; 100 is this repository's number,
  outside ggml's. With `gate[e]` in place of its `W`, `gate_scale[e]` of `scale` and `gate_global[e]`
  of `global_scale`,

  ```
  weight = e2m1(q) * e4m3(gate_scale[e][r][j / 16]) / gate_global[e]
  ```

  and so for `up` and `down`. Checkpoints store the tensors of each expert by themselves; they are laid one behind the
  other here. Its table of tensor names says which of the checkpoints' global scales multiply and need the
  reciprocal. Scale codes are `0` to `0x7e`: the NaN code and the top bit are not allowed here. The global
  scales are positive and finite, and so are their reciprocals.
- **FP8** are the `format`s 1, 2 and 3 of [the same matrix product](../float-quant-matmul/SPEC.md#shapes): `type` is 100 and its
  `format`. `gate[e]` is its `W` and `gate_scale[e]` its `scale`, which multiplies, and so for `up` and `down`. As there, the blocks
  of 128 x 128 begin at each expert's first row and column, and the last ones may be smaller. The scales are finite; the codes
  `0x7f` and `0xff` (NaN) are not allowed here.
- **MXFP4** is `format` 4 there, in the same way. The scale byte 255 (NaN) is not allowed here. Byte 0 is `2^-127` with any codes, though
  quantizers write it for blocks of zeros only: other weights there are subnormal in float32, which a CPU multiplies many times slower. (Not GGUF's order of the same numbers.)
- **Grouped integers** are the `format`s 0 to 4 of
  [the matrix product with grouped integer weights](../integer-matmul/SPEC.md#weights): `type` is 200 and its `format`. An expert's
  part of `gate`, `gate_scale`, `gate_zero` and `gate_bias` is its `W`, `scales`, `zeros` and `biases`, of the same type and shape, and so
  for `up` and `down`; `gate` is `[n][ffn * h * bits / 32]` int32, or int8 `[n][ffn][h]` for 203. Four more parameters say what they
  are, the same for all three tensors, and only cases of these types have them:

  | Parameter | |
  |---|---|
  | `bits` | 4 for 200; 2, 3, 4, 8 for 201; 2 to 6 and 8 for 202 and 204; 8 for 203 |
  | `group` | columns that share a scale: a multiple of 32 that divides both `h` and `ffn`; 0 for one scale a row |
  | `scale_type` | of the scales and biases: 0 float16, 1 bfloat16, 2 float32 |
  | `zeros` | 1: the `_zero` tensors are given; 0: they are not, and every zero point is the middle of the range. 1 for 204, which has `_bias` in their place |

  GPTQ's reordered columns (`g_idx`) are not covered. Rows (`ffn`, or `h` for `down`) are a multiple of 32 too.

## Operations

### `route`: `logits, bias` -> `idx, weight`

```
score 0 (softmax):  s[t][e] = exp(logits[t][e]) / sum over all n experts i of exp(logits[t][i])
score 1 (sigmoid):  s[t][e] = 1 / (1 + exp(-logits[t][e]))

idx[t]       = the k experts with the largest s[t][e] + bias[e], largest first
w[j]         = s[t][idx[t][j]]                      without the bias
norm = 1:  w = w / (sum over the k picks of w + eps)
weight[t][j] = scale * w[j]
```

Parameters: `m`, `n`, `k`, `score`, `norm`, `eps`, `scale`.

An expert whose logit is -infinity is never chosen, whatever its bias. At least `k` logits of a token must be
finite. NaN and +infinity are not allowed.

**Ties.** Two experts of a token with equal logits and equal biases are equal: the lower index comes
first, and is the one chosen if there is room for one. Every implementation can keep this rule, because
equal inputs give equal scores. Where the inputs differ but the sums `s + bias` are closer than
float32's rounding (two sigmoids that both round to 1, for example), either order is right, and so is
either choice.

A softmax is taken from the logits less their maximum, so logits of any finite size are fine. A score
below float32's smallest normal number (1.2e-38; a sigmoid's for logits below about -87) may become zero. If all
`k` scores of a token may be that small, `eps` must not be 0.

### `experts`: `idx, weight, x, gate, up, down` -> `y`

```
f    = silu(gate[e] x[t]) * (up[e] x[t])            [ffn], silu(v) = v / (1 + exp(-v))
y[t] = sum over j of weight[t][j] * (down[e] f)     with e = idx[t][j]
```

Parameters: `m`, `n`, `k`, `h`, `ffn`, `type`, for grouped integers `bits`, `group`, `scale_type`, `zeros`, and
optionally, with `type` 101 and above, `act` and `limit`.

- **`act`** is the experts' activation: 0, or no such parameter, is the formula above (SwiGLU). 1 is the clamped squared ReLU of
  Mistral Large 5's experts, which have no `gate`; the tensors `gate`, `gate_scale` and so on are not given then:

  ```
  f = (limit * tanh(max(up[e] x[t], 0) / limit))^2
  ```

  `limit` is positive (16 in that model). The cut-off is smooth: with `up[e] x[t]` at `limit` itself, `f` is 0.58 `limit^2`, not `limit^2`.
  The bound holds where `limit` is not far below the sums it cuts off: with `limit` 0.05 and sums of 100 to 1000 the rounding
  of the sums alone, in plain float32, exceeds it.

- **An `idx` outside `0 .. n - 1` adds nothing**, whatever its weight. A caller that holds only some of
  the experts (the rest on another device, say) can mark the others that way. A token whose picks are
  all outside gets zeros.
- An expert may come more than once in a row of `idx`; each adds its share.
- `idx` need not be in any order, and `weight` need not add up to 1.
- `gate x`, `up x` and `down f` are the product `mul` of the two matrix products named above: the
  activations as they are, in about float32 precision, summed in any order. Rounding them to 8 bits, to
  bfloat16 or to NVFP4 first is another, less accurate operation and not allowed here. As there, an
  implementation may hold the activations as 24-bit integers relative to the largest of 32 neighbours,
  or as several bfloat16 that hold float32's digits together: two are too few for the bound.
- **The sum over a token's experts** may be taken in any order, and a token's result may differ in its
  last bits with the other tokens of the batch, as long as it is within the bound. It must not depend on
  a race: the same call gives the same bits. The implementations here add a token's picks in the order
  of `j`.

### `experts_f16`: `idx, weight, x, gate, up, down` -> `y`

`experts` with the weights and the activations of all three products rounded to float16, which GPUs' tensor cores multiply as
they are. It is **another operation**: the test data's median token changes by 0.05%.

```
X    = scaled(x[t])                                 [h]
f    = silu(G X) * (U X)                            [ffn], G = f16(gate[e]), U = f16(up[e])
y[t] = sum over j of weight[t][j] * (D scaled(f))   with e = idx[t][j], D = f16(down[e])
```

Parameters: those of `experts`, with `type` 101 and above. With `act` 1, `f` is that activation of `U X`.

- `f16(v)` is `v` rounded to float32 and that to float16, halves to the even mantissa each time, subnormal numbers included. The inputs
  are such that no weight gets larger than float16's largest number.
- `scaled(v)` is `2^p f16(2^-p v)` with the integer `p` for which `2^13 <= 2^-p max|v| < 2^14`; zeros if all of `v` is zero. The largest
  value is 0 or lies between 1e-30 and 3e38. (These two are what
  [`mul_f16`](../integer-matmul/SPEC.md) does for integer weights.)
- The sums inside the products, the silu and the sum over the experts are in about float32 precision, in any order.
- Everything about `idx` and `weight` is as in `experts`.

As in `experts_quant`, a value of `f` next to the middle between two float16 may be rounded either way, and `errors()` accepts what
that can lead to.

### `experts_quant`: `idx, weight, x, gate, up, down`, their scales, `x_scale, f_scale` -> `y`

NVFP4 experts (`type` 100) with the activations rounded to NVFP4 too, and what lies between the products
to bfloat16: how checkpoints that were calibrated for it are run ("W4A4"). It is **another operation**,
not a faster `experts`: the test data's median token changes by 16%.

```
q    = nvfp4(x[t], x_scale[e])                      [h], for both products
g    = bf16(gate[e] q)                              [ffn]
u    = bf16(up[e] q)
f    = bf16(silu(g) * u)
d    = bf16(down[e] nvfp4(f, f_scale[e]))           [h]
y[t] = sum over j of weight[t][j] * d               with e = idx[t][j]
```

Parameters: those of `experts`, with `type` 100.

- `nvfp4(v, c)` is what [`mul_quant`](../float-quant-matmul/SPEC.md#mul_quant) does to its activations for
  `format` 0 with `c` as its `x_scale`: for every 16 columns `a = max|v|`,
  `s = E4M3(clip(a / 6 * c, 448)) / c`, and each value becomes `s * E2M1(clip(v / s, 6))`, every operation
  in float32 and in this order, halves to the even mantissa; zero where `s` is zero.
- `bf16(v)` is the nearest bfloat16, halves to the even mantissa, subnormal numbers included. The inputs
  are such that nothing gets larger than bfloat16's largest number.
- `x_scale[e]` belongs to the inputs of `gate[e]` and `up[e]`, `f_scale[e]` to those of `down[e]`.
  They are `input_global_scale` of compressed-tensors' checkpoints, or 1 / `input_scale` of ModelOpt's,
  whose `gate_proj` and `up_proj` must have the same one: both products read the same `q`. Positive and
  finite, with a finite reciprocal.
- The sums inside the products, the silu and the sum over the experts are in about float32 precision, in
  any order. The products need no more than that; the roundings are part of the result.
- Everything about `idx` and `weight` is as in `experts`.

**Several results are right.** A sum in float32 has an error of its own, and where the exact value lies
next to the middle between two bfloat16, it may be rounded either way. That single step (1/256 of one
value) can move codes of the next product, and `y` by 1% of its size in the worst test case. `errors()` in
[`cases.py`](cases.py) follows every such value both ways and accepts what they can lead to, and nothing
else: all other values must be within float32's precision.

The test cases also have the parameters `data`, `biased`, `spread`, `peak` and `ties`, which say how the
inputs are drawn. They are not part of the arithmetic.

**Before the operations:** the router's own matrix product. **After them:** the shared experts, which
see the same `x` and are added to `y`.

## How models differ

| | `score` | `bias` | `norm` | `eps` | `scale` | `n` | `k` | `h` | `ffn` |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B | softmax | none | 1 | 0 | 1 | 8 | 2 | 4096 | 14336 |
| Qwen3-30B-A3B | softmax | none | 1 | 0 | 1 | 128 | 8 | 2048 | 768 |
| Qwen3-235B-A22B | softmax | none | 1 | 0 | 1 | 128 | 8 | 4096 | 1536 |
| GLM-4.5 | sigmoid | yes | 1 | 1e-20 | 2.5 | 160 | 8 | 5120 | 1536 |
| Kimi K2 | sigmoid | yes | 1 | 1e-20 | 2.827 | 384 | 8 | 7168 | 2048 |
| DeepSeek-V3 | sigmoid | yes | 1 | 1e-20 | 2.5 | 256 | 8 | 7168 | 2048 |

- `norm` is `norm_topk_prob` in the models' configurations. DeepSeek's code does not normalise when
  `k` is 1, whatever that says.
- `scale` is DeepSeek's `routed_scaling_factor`.
- **DeepSeek-V3 first chooses groups of experts:** 4 of 8 groups of 32, by the sum of each group's two largest
  `s + bias`; the 8 experts then come from those. That step is not part of `route`. Do it before, and set the
  logits of the other groups to -infinity. GLM-4.5 and Kimi K2 have one group and need nothing.
- The order of `idx` is unspecified in DeepSeek's code (`sorted=False`). It does not change `y`.
- Not covered: other scores (the square root of a softplus, a bias in the logits), experts with other
  activations than the two of `experts`, and experts with bias vectors.

## Accuracy

`weight` and `y` are compared with the float64 reference by relative L2 error, one token at a time; for
`experts_quant` and `experts_f16` only what lies outside the range of right results counts. The
weights are judged for the experts that were chosen. `idx` is judged by `errors()` in
[`cases.py`](cases.py): it must hold `k` different experts and keep the rule for ties, and no expert may
come before another, or be chosen over it, whose `s + bias` is larger by more than the bound, in units of
`s + |bias|`. The bounds are there too.

### Two lossy implementations of `experts`

`cuda-strata-kq` and `cuda-strata-fp4` **do not meet the bound** (3e-6) and are marked as lossy. They round `x`, and the gated
activations before `down`, by the largest magnitude of each few columns; nothing is calibrated. The weights are exact.
Relative error of `y` on the benchmark cases, and time against the fastest exact implementation of the same back end, on an RTX PRO 6000:

| | Activations | Median token | Worst token | 1 token | 16 tokens | 256 tokens |
|---|---|---|---|---|---|---|
| `cuda-strata-kq`, `Q4_K` | 8 bits, a scale for 32 columns | 1.2 to 1.7% | 3.0% | 1.5 times the time | 0.59 | 0.62 |
| `cuda-strata-kq`, `Q6_K` | the same | 1.3 to 1.9% | 2.8% | 1.1 | 0.64 | 0.23 |
| `cuda-strata-fp4`, NVFP4 | NVFP4 | 12 to 14% | 32% | 2.7 | 0.77 | 0.37 |

(`n=128 k=8 h=2048 ffn=768`.) On the small test cases single tokens are off by up to 7% and 120%: those whose exact `y` is a small
difference of large terms. If a checkpoint has static scales, `experts_quant` is the better way to 4-bit activations: it is
specified exactly, tested against that, and faster than `cuda-strata-fp4` (299 against 392 microseconds for 256 tokens).

## Speed

Two very different loads:

- **One token** reads `3 k` matrices once each and multiplies each weight once. The memory's bandwidth is
  the limit.
- **A prompt** has `m k` pairs of a token and an expert. Grouped by expert, each matrix is read once for
  all of its tokens; the groups are uneven, and many are small.

Of the benchmark cases, `n=128 k=8 h=2048 ffn=768` is a whole layer of Qwen3-30B-A3B. The
`h=7168 ffn=2048` ones have DeepSeek-V3's sizes but 32 experts instead of 256, to keep the test data
under 1 GB. The time of a batch goes with the pairs and with the experts that are used, so read `m=32` as
an eighth of a batch of 256 on the full layer.

The harness makes the same call again and again. With one token that is the same `k` experts each time:
21 MB (`Q4_K`, NVFP4), 40 MB (`Q8_0`) or 75 MB (bfloat16) for `h=2048`, which stay **in the last-level
cache** of the hardware measured, and 198 MB for `h=7168`, which do not fit in the RTX PRO 6000's 128 MB. A model reads all of its
layers in between, so for a single token its time is that of reading from memory.

`experts_quant` exists for its speed on a prompt: the codes of weights and activations go to the
hardware's narrowest products as they are, 4-bit on some GPUs' tensor cores and 8-bit on a CPU's.
