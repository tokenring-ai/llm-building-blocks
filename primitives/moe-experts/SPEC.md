# Mixture-of-experts step

The sparse feed-forward layer of models such as DeepSeek-V3 and Qwen3-MoE: from the router's logits
and the hidden states, choose `k` of `n` experts for each token, send the token through the gated
feed-forward network of each, and add up what comes out, weighted.

Papers: [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Qwen3](https://arxiv.org/abs/2505.09388).
This file fixes the exact inference arithmetic. [`reference.py`](reference.py) is the same thing as
code, in float64, and decides any disagreement.

The reference's `route` with `score` 2 gives the numbers of the routing in DeepSeek-V4.1-Flash's own code, in float64, to 1e-11 (PyTorch's cut-off, above),
with `score` 3 those of vLLM's Mistral Large 5, to 1e-15, and `route_table` those of SGLang's hash routing.

The reference's `step` gives the numbers of transformers' whole blocks (5.27.1, their source with float64 in the place of
float32): `Qwen3MoeSparseMoeBlock`, `Qwen2MoeSparseMoeBlock` with its gated shared expert, and `DeepseekV3MoE` with one group and its
shared expert, to 5e-14, for all four of its types. The reference's `experts` gives the numbers of `Qwen3MoeExperts` of
[transformers](https://github.com/huggingface/transformers) 5.27.1 in float64, to 1e-14, for all types, with
the weights decoded by ggml's Python package, by compressed-tensors 0.21.0 (NVFP4, MXFP4, its integers), by PyTorch's own FP8 type, by
AutoAWQ, by MLX, or for GPTQ from its rows read as one long integer (`type` 101 and above with transformers 5.17.0). So does
`experts_f16`, with that class's activations and weights converted by PyTorch, and `experts_mxfp8` (transformers 5.16.1, activations rounded with PyTorch's `float8_e4m3fn`). That class has no `act` 1; it was compared with a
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
| `table` | int32 `[rows][k]` | `route_table` only: the experts of each token id (`ffn.gate.tid2eid`, `ffn_gate_tid2eid.weight`) |
| `tokens` | int32 `[m]` | `route_table` only: the tokens' ids, rows of `table` |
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
| `router` | float32 `[n][h]` | `step` only: the router's matrix (`mlp.gate.weight`, `ffn_gate_inp.weight`) |
| `shared` | float32 `[m][h]` | `step` with `shared` 1 or 2: the shared expert's output for the same tokens |
| `shared_gate` | float32 `[h]` | `step` with `shared` 2: the matrix of one row that weighs it (`mlp.shared_expert_gate.weight`) |
| `y` | float32 `[m][h]` | the sum over the token's experts |

`logits` and `x` belong to the same tokens. Nothing is changed in place: `y` is written, not added to.

### Weights

All three tensors have the same `type`. There is no padding between rows, matrices or experts.

| `type` | | Columns are a multiple of | Bytes of a row |
|---|---|---|---|
| 2, 3, 6, 7, 8 | GGUF `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` | 32 | `columns / 32` times 18, 20, 22, 24, 34 |
| 10, 11, 12, 13, 14 | GGUF `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | 256 | `columns / 256` times 84, 110, 144, 176, 210 |
| 20 | GGUF `IQ4_NL` | 32 | `columns / 32` times 18 |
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
score 2 (square root of the softplus):  s[t][e] = sqrt(ln(1 + exp(logits[t][e])))
score 3 (sigmoid, bias in the logits):  s[t][e] as for score 1

idx[t]       = the k experts with the largest s[t][e] + bias[e], largest first; for score 3 the largest logits[t][e] + bias[e]
w[j]         = s[t][idx[t][j]]                      without the bias
norm = 1:  w = w / (sum over the k picks of w + eps)
weight[t][j] = scale * w[j]
```

Parameters: `m`, `n`, `k`, `score`, `norm`, `eps`, `scale`.

An expert whose logit is -infinity is never chosen, whatever its bias. At least `k` logits of a token must be
finite. NaN and +infinity are not allowed.

**Score 2** is DeepSeek-V4's `F.softplus(logits).sqrt()`.

- **There is no cut-off.** PyTorch and llama.cpp return `v` itself for `softplus(v)` above 20. That is less by 2.1e-9, 1e-10 of the value, which
  float32 cannot show: with the cut-off or without, an implementation is right. A maximum with 0, which llama.cpp's and other code take before the root, changes nothing.
- **`ln(1 + exp(v))` as it stands is not good enough in float32** for logits below 0: the sum rounds away what `exp(v)` is there. The
  weights of picks with logits around -9 are then off by up to 7e-4, and below -17 they are 0. PyTorch and llama.cpp use `log1p`.
- `exp(v)` leaves float32's range at -87, but the score is about `exp(v / 2)`, which does so at -174. Scores are right down to there. The implementations here compute, with
  `h = exp(-|v| / 2)` and `t = h * h`,

  ```
  s = sqrt(v + ln(1 + t))  for v > 0        s = h * sqrt(ln(1 + t) / t)  otherwise
  ```

**Score 3** ranks by a sum of logits: the weights are those of the sigmoid of the logit alone. Experts whose sigmoids both round to 1 are still
told apart, so ranking by `sigmoid(logits + bias)` in float32 is wrong, although the sigmoid is monotonic.

**Ties.** Two experts of a token with equal logits and equal biases are equal: the lower index comes
first, and is the one chosen if there is room for one. Every implementation can keep this rule, because
equal inputs give equal scores. Where the inputs differ but the sums `s + bias` are closer than
float32's rounding (two sigmoids that both round to 1, for example), either order is right, and so is
either choice.

A softmax is taken from the logits less their maximum, so logits of any finite size are fine. A score
below float32's smallest normal number (1.2e-38; a sigmoid's for logits below about -87) may become zero. If all
`k` scores of a token may be that small, `eps` must not be 0.

### `route_table`: `logits, table, tokens` -> `idx, weight`

DeepSeek-V4's first layers do not choose: the token's id names its experts (hash routing), and the logits only weigh them.

```
idx[t][j]    = table[tokens[t]][j]
w[j]         = s[t][idx[t][j]]                      as in route, of score 1 or 2
norm = 1:  w = w / (sum over the k picks of w + eps)
weight[t][j] = scale * w[j]
```

Parameters: `m`, `n`, `k`, `rows`, `score`, `norm`, `eps`, `scale`. It is an operation of its own because it takes other inputs and has no choice to make: only `k` of
a token's `n` logits are read, and there is no bias.

- **A token that is not in the table**, below 0 or from `rows` on, is an error of the caller. PyTorch and ggml stop there. Kernels cannot, so the token is refused by itself: all its
  `idx` are -1, which no expert is, and its weights 0. `experts` adds nothing for them, so a caller who cannot rule such tokens out has to look for the -1.
  Nothing outside the table may be read, and no other row may be taken in its place.
- The entries of `table` are 0 to `n - 1`. That is not checked here: check a table once, when it is loaded. An expert may come more than once in a row; each counts.
- `idx` keeps the table's order. Logits are finite, or -infinity, whose score is 0. For very small scores and `eps` the same holds as for `route`.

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
  if it sees to it that a huge one does not take the digits of the others (the tests have cases where it meets only zeros;
  `cuda-grouped`, `cuda-fused`, `cuda-strips`, `rocm-grouped` and `vulkan-grouped` take it out and add its products in float32), or as several bfloat16 that hold float32's digits
  together: two are too few for the bound. Two float16 hold them, but only relative to a largest one that is not many orders larger: `rocm-strips` and
  `vulkan-strips` take out those more than 2^20 times as large as most of their group. The rule of all these,
  and what it costs and gives up, is under [Huge activations](#huge-activations-on-gpus). A weight that is zero must stay so: where codes and an offset are multiplied
  apart (MLX, and formats with minima), a huge activation's two products do not cancel to float32's precision, unless the code nearest to zero is taken off first.
- **The sum over a token's experts** may be taken in any order, and a token's result may differ in its
  last bits with the other tokens of the batch, as long as it is within the bound. It must not depend on
  a race: the same call gives the same bits. The implementations here add a token's picks in the order
  of `j`.

#### Huge activations on GPUs

**The rule.** `cuda-grouped`, `cuda-fused`, `cuda-strips`, `rocm-grouped`, `vulkan-grouped`, `rocm-strips` and `vulkan-strips` take a group's largest activation out only while more than half of the group's non-zero numbers are smaller than it by more than a ratio, and only while there are not many like it:
in `x` no more than 4 of 32 numbers (8 of 64) may reach a 32nd of it, and before `down` no more than 4 of the 8 groups of 32 in the 256 columns around may have a number that does. The ratio is 32 for `x` and 128 before `down`, and 2^20 in `rocm-strips` and `vulkan-strips`.
`cuda-fused` has only 64 columns at hand before `down`: there no more than 4 of the 64 numbers may reach a 32nd.
The second condition is there because activation functions leave many numbers of almost nothing, beside which ordinary ones look huge.

**What it costs**, against the same kernels without it: 0.5 to 3% in the median on ordinary data, up to 9% in single sizes. With `Q4_K` matrices of random bytes, whose block offsets leave many tokens few gates above zero, 256 tokens
of 128 experts of 2048 x 768 took longer by 20% (`vulkan-grouped` on the Radeon 8060S; 17% on the RTX 4070), 13% (`rocm-grouped`), 7% (`vulkan-strips` on the Radeon; 9% on the RTX 4070) and 13% (`rocm-strips`).
On CUDA the benchmark's sizes took at most 7% longer (`cuda-grouped`; 10% on NVIDIA Thor), 6% (`cuda-fused`) and 7% (`cuda-strips`, 11% in single timings), and `Q4_K` of random bytes 9%, 23% and 26%.
The mean of such random weights is far from zero, unlike that of trained ones: [`dense-ffn`](../dense-ffn/SPEC.md#ffn) has the cost with a mean of zero.

**What it gives up.** Several huge numbers that all meet only weights that are zero still take the others' digits if they are too many for the rule. Of 640 random cases made for this, 7 missed the bound with `vulkan-grouped`
and 6 with `rocm-grouped`, all with `Q4_K`, by up to 2.2 times; none with `rocm-strips` and `vulkan-strips`. Of 480, 5 did with `cuda-grouped` and 5 with `cuda-strips`, by up to 2.2 times. In [`dense-ffn`](../dense-ffn/SPEC.md#ffn), whose kernels follow the same rule, it was 11 of 1,920, by up to 2.1 times.

### `experts_f16`: `idx, weight, x, gate, up, down` -> `y`

`experts` with the weights and the activations of all three products rounded to float16, which GPUs' tensor cores multiply as
they are. It is **another operation**: the test data's median token changes by 0.05%.

```
X    = scaled(x[t])                                 [h]
f    = silu(G X) * (U X)                            [ffn], G = f16(gate[e]), U = f16(up[e])
y[t] = sum over j of weight[t][j] * (D scaled(f))   with e = idx[t][j], D = f16(down[e])
```

Parameters: those of `experts`, with `type` 8, 12, 13 and 14 (GGUF `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) or 101 and above. With `act` 1, `f` is that
activation of `U X`.

- `f16(v)` is `v` rounded to float32 and that to float16, halves to the even mantissa each time, subnormal numbers included. The inputs
  are such that no weight gets larger than float16's largest number.
- `scaled(v)` is `2^p f16(2^-p v)` with the integer `p` for which `2^13 <= 2^-p max|v| < 2^14`; zeros if all of `v` is zero. The largest
  value is 0 or lies between 1e-30 and 3e38. (These two are what
  [`mul_f16`](../integer-matmul/SPEC.md) does for integer weights.)
- The sums inside the products, the silu and the sum over the experts are in about float32 precision, in any order.
- Everything about `idx` and `weight` is as in `experts`.

The bound is not met by adding a whole row of products up in one running float32 sum on AMD's matrix instructions (RDNA3), whose
additions lose digits; adding the products of every 32 columns to the sum in ordinary float32 is enough.

As in `experts_quant`, a value of `f` next to the middle between two float16 may be rounded either way, and `errors()` accepts what
that can lead to.

### `experts_mxfp8`: `idx, weight, x, gate, up, down` -> `y`

`experts` with MXFP4 weights (`type` 104) and the activations of all three products rounded to MXFP8, which the tensor cores of NVIDIA's
Blackwell GPUs multiply MXFP4 with as they are. Nothing is calibrated. It is **another operation**: the test data's median token changes by 5%.

```
X    = mxfp8(x[t])                                  [h]
f    = silu(gate[e] X) * (up[e] X)                  [ffn]
y[t] = sum over j of weight[t][j] * (down[e] mxfp8(f))  with e = idx[t][j]
```

- `mxfp8(v)` is what [`mul_mxfp8`](../float-quant-matmul/SPEC.md#mul_mxfp8) does to its activations: for every 32 columns the smallest integer
  `e` with `max|v| <= 448 * 2^e`, and each value becomes `2^e E4M3(v / 2^e)`, halves to the even mantissa; zeros where `e` is below -126.
- Parameters: those of `experts` without `act`, with `type` 104.
- The sums inside the products, the silu and the sum over the experts are in about float32 precision, in any order.
- Everything about `idx` and `weight` is as in `experts`.
- A value of `f` next to the middle between two codes may be rounded either way, and a block's `e` may be either of two where its largest value is next
  to `448 * 2^e`. `errors()` accepts what that can lead to, as in `experts_quant` (below).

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

### `experts_fp4x2`: `idx, weight, x, gate, up, down` -> `y`

`experts` with NVFP4 weights (`type` 100) and the activations of all three products rounded to sums of **two** NVFP4 numbers, without any
calibration. Each of the two goes through a 4-bit product as it is. It is **another operation**: the test data's median token changes by about
1%, against 16% for the one number of `experts_quant`.

```
X    = two(x[t])                                    [h]
f    = silu(gate[e] X) * (up[e] X)                  [ffn]
y[t] = sum over j of weight[t][j] * (down[e] two(f))    with e = idx[t][j]
```

`two(v)` of a row `v`, every operation in float32 and in this order, to the nearest, halves to even:

```
v = float32(v);  M = max|v|;  g = M * float32(1 / 2688), or 0 if M < 2^-100;  two(v) = 0 if g is 0
twice, for every 16 columns:
    a = max|v|;  s = E4M3((a * (1 / g)) * float32(1 / 6));  d = s * g;  q = E2M1(v * (1 / d)), or 0 if s is 0
    two(v) gets the term s * g * q, which is not rounded;  v = v - d * q, rounded once
```

- `E2M1` and `E4M3` are the nearest number of the format, its largest (6 and 448) for anything beyond.
- `|x|` is at most 3e38.
- Parameters: those of `experts` without `act`, with `type` 100. `h` and `ffn` are multiples of 16.
- The sums inside the products, the silu and the sum over the experts are in about float32 precision, in any order.
- Everything about `idx` and `weight` is as in `experts`.
- What a value of `f` next to the middle between two codes may become is left open as in `experts_quant` (below).

**Several results are right.** A sum in float32 has an error of its own, and where the exact value lies
next to the middle between two bfloat16, it may be rounded either way. That single step (1/256 of one
value) can move codes of the next product, and `y` by 1% of its size in the worst test case. `errors()` in
[`cases.py`](cases.py) follows every such value both ways and accepts what they can lead to, and nothing
else: all other values must be within float32's precision.

### `step`: `router, bias, x, gate, up, down`, `shared`, `shared_gate` -> `idx, weight, y`

The whole layer in one call: the router's matrix product, `route`, `experts`, and the shared expert's output on top.

```
logits[t]   = router x[t]                            [n]
idx, weight = route(logits, bias)
y[t]        = experts(idx, weight, x)[t]
shared 1:     y[t] += shared[t]
shared 2:     y[t] += sigmoid(shared_gate . x[t]) * shared[t]
```

Parameters: those of `route`, with `score` 0 or 1, and `experts`, with `type` 8, 12, 14 or 100 (`Q8_0`, `Q4_K`, `Q6_K`, NVFP4) and without `act`; and `shared`: 0 none, 1
added, 2 weighed by a gate first (Qwen2-MoE, Qwen3-Next).

- Nothing is rounded between the steps: `logits` has about float32's precision, summed in any order. It is not an output.
  Routers are stored as bfloat16 or float32; both are float32 here.
- `h` and `ffn` are multiples of 32 for `Q8_0` and NVFP4 (whose rows elsewhere here may end after 16), and of 256 for `Q4_K` and `Q6_K`.
- **Every choice that float32 can lead to is right.** The logits are sums with an error of their own. An expert may come before
  another, or be taken in its place, if errors of the logits, scores and sums within the bound explain it: an error of a logit is
  measured by `sum over j of |router[e][j] x[t][j]|`, and moves the scores by their derivative.
- **Ties.** Experts whose products `router[e][j] * x[t][j]` are the same for every `j` and whose biases are equal are equal: the lower index comes first.
  Equal rows of the router are such a case, and so is a token of zeros. Every row of the router must therefore be added up in the same way.
- `weight` is right if it is that of the picks that came out, within what such errors of the logits do to it, and **`y` is judged for
  the `idx` and `weight` that came out**, by `experts`' measure. An implementation that breaks a near-tie the other way passes; one whose `y`
  does not belong to its `idx` does not.
- `x` is finite, and logits are within some tens, as those of trained routers are: with `norm` 1 and an `eps` of 0, scores that all
  vanish in float32 have no weights.

The test cases also have the parameters `data`, `biased`, `spread`, `peak` and `ties`, which say how the
inputs are drawn. They are not part of the arithmetic.

**Before `route`:** the router's own matrix product. **After `experts`:** the shared experts, which
see the same `x` and are added to `y`. `step` has both, but for the shared experts' own product.

## How models differ

| | `score` | `bias` | `norm` | `eps` | `scale` | `n` | `k` | `h` | `ffn` |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B | softmax | none | 1 | 0 | 1 | 8 | 2 | 4096 | 14336 |
| Qwen3-30B-A3B | softmax | none | 1 | 0 | 1 | 128 | 8 | 2048 | 768 |
| Qwen3-235B-A22B | softmax | none | 1 | 0 | 1 | 128 | 8 | 4096 | 1536 |
| GLM-4.5 | sigmoid | yes | 1 | 1e-20 | 2.5 | 160 | 8 | 5120 | 1536 |
| Kimi K2 | sigmoid | yes | 1 | 1e-20 | 2.827 | 384 | 8 | 7168 | 2048 |
| DeepSeek-V3 | sigmoid | yes | 1 | 1e-20 | 2.5 | 256 | 8 | 7168 | 2048 |
| DeepSeek-V4.1-Flash | sqrt of softplus | yes | 1 | 1e-20 | 1.5 | 384 | 6 | 5120 | 2304 |
| Mistral Large 5 | sigmoid | in the logits | 1 | 0 | 3.16 | 512 | 10 | | |

- `norm` is `norm_topk_prob` in the models' configurations. DeepSeek's code does not normalise when
  `k` is 1, whatever that says.
- `scale` is DeepSeek's `routed_scaling_factor`.
- **DeepSeek-V3 first chooses groups of experts:** 4 of 8 groups of 32, by the sum of each group's two largest
  `s + bias`; the 8 experts then come from those. That step is not part of `route`. Do it before, and set the
  logits of the other groups to -infinity. GLM-4.5 and Kimi K2 have one group and need nothing.
- The order of `idx` is unspecified in DeepSeek's code (`sorted=False`). It does not change `y`.
- **DeepSeek-V4** chooses in its first layers by `route_table`, where the checkpoint has a table; elsewhere by `route` with `score` 2. The
  models that see images have a second bias for the tokens of an image (`bias_vl`), which such tokens use in all layers, also in place of the table: route them in a call of their own.
- **Mistral Large 5** says in its configuration what the bias is added to: `router_bias_space` is `logit` (`score` 3) or `score` (`score` 1).
  Its code has no epsilon.
- Not covered: experts with other activations than the two of `experts`, and experts with bias vectors.

## Accuracy

`weight` and `y` are compared with the float64 reference by relative L2 error, one token at a time; for
`experts_quant`, `experts_f16`, `experts_fp4x2` and `experts_mxfp8` only what lies outside the range of right results counts. The
weights are judged for the experts that were chosen. `idx` is judged by `errors()` in
[`cases.py`](cases.py): it must hold `k` different experts and keep the rule for ties, and no expert may
come before another, or be chosen over it, whose `s + bias` is larger by more than the bound, in units of
`s + |bias|` (for `score` 3 with the logit and its magnitude for `s`). For `route_table` it has to be exactly right. The bounds are there too.

For `step`, `idx` and `weight` are given as the relative error of a logit's sum, of a score and of what follows, one number for all,
that would explain them (see [`step`](#step-router-bias-x-gate-up-down-shared-shared_gate---idx-weight-y)). In plain float32, with numpy, the test cases have 1.1e-8, 1.7e-7 and, for `y`, 2.8e-6.

### Six lossy implementations of `experts`

`cuda-strata-kq`, `cuda-strata-fp4`, `cuda-grouped-lossy`, `cuda-strips-lossy`, `rocm-grouped-lossy` and `vulkan-strips-lossy` **do not meet the bound** (3e-6) and are marked as lossy. Those for CUDA round `x`, and the gated
activations before `down`, by the largest magnitude of each few columns; nothing is calibrated. The weights are exact.
Relative error of `y` on the benchmark cases, and time against the fastest exact implementation of the same back end, on an RTX PRO 6000:

| | Activations | Median token | Worst token | 1 token | 16 tokens | 256 tokens |
|---|---|---|---|---|---|---|
| `cuda-strata-kq`, `Q4_K` | 8 bits, a scale for 32 columns | 1.2 to 1.7% | 3.0% | 1.5 times the time | 0.61 | 0.67 |
| `cuda-strata-kq`, `Q6_K` | the same | 1.3 to 1.9% | 2.8% | 1.3 | 0.74 | 0.72 |
| `cuda-grouped-lossy`, `Q4_K` | the same | 1.2 to 1.7% | 3.0% | 1.5 | 0.71 | 0.61 |
| `cuda-grouped-lossy`, `Q8_0` | the same | 1.2 to 1.4% | 2.7% | 1.6 | 0.88 | 0.69 |
| `cuda-grouped-lossy`, `Q4_0` | the same | 1.0 to 1.2% | 2.1% | 1.7 | 0.84 | 0.67 |
| `cuda-strips-lossy`, `Q4_K` | the same | 1.2 to 1.7% | 3.0% | 1.9 | 0.71 | 0.61 |
| `cuda-strips-lossy`, `Q8_0` | the same | 1.2 to 1.4% | 2.7% | 1.9 | 0.87 | 0.68 |
| `cuda-strips-lossy`, `Q4_0` | the same | 1.0 to 1.2% | 2.1% | 1.8 | 0.68 | 0.59 |
| `cuda-strips-lossy`, `Q6_K` | the same | 1.3 to 1.9% | 2.8% | 1.6 | 0.78 | 0.64 |
| `cuda-strips-lossy`, AWQ of 4 bits | the same | 1.1 to 1.4% | 3.5% | 1.9 | 0.72 | 0.64 |
| `cuda-strips-lossy`, MLX of 4 bits | the same | 1.3% | 3.7% | 1.6 | 0.63 | 0.57 |
| `cuda-strata-fp4`, NVFP4 | NVFP4 | 12 to 14% | 32% | 2.7 | 0.77 | 0.37 |

(`n=128 k=8 h=2048 ffn=768`.) On the small test cases single tokens are off by up to 7% and 120%: those whose exact `y` is a small
difference of large terms. If a checkpoint has static scales, `experts_quant` is the better way to 4-bit activations: it is
specified exactly, tested against that, and faster than `cuda-strata-fp4` (299 against 392 microseconds for 256 tokens).

**Not for activations with huge outliers.** Rounding by the largest magnitude loses the others of the 32 columns beside one that is far larger. Where that one
meets only weights that are zero, little of `y` is left: on the tests' `idle` cases the four for CUDA were off by up to 760%. With codes of 8 bits and zero
points `cuda-strips-lossy` can be off by any amount, up to 10^16 times `y` there: its finer sum (below) then does not match the codes. The tests show
the errors of these cases (`idle` and `huge`), but hold the four to no limit there.
`vulkan-strips-lossy` does not take such activations out either: on the `idle` cases it was off by up to 270% on a Radeon 8060S and 310%
on an RTX 4070, and is held to no limit on these; on the `huge` ones by 0.5% and 1.2%. `rocm-grouped-lossy` rounds each number by itself, so that none takes
another's digits: 0.8% on the `idle` cases. On one `huge` case a token was off by 13%, whose gates are small differences of large sums; it is held to no limit on those.

`cuda-grouped-lossy` rounds as `cuda-strata-kq` does and has the same errors. With `Q4_K` and `Q5_K` it is up to 12% slower than that up
to 64 tokens, 5 to 10% faster at 256 and 1.4 to 1.5 times as fast from 1,024 on. It also takes `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1` and
`IQ4_NL`. From 64 tokens on it takes 0.46 to 0.85 times the time of `cuda-grouped`, which is exact and has the same formats. On other random inputs of the same size single tokens were off by up to 5.4%.

`cuda-strips-lossy` rounds alike and has the same errors with the GGUF formats that both have. What a weight has as an offset (a minimum, a bias, a zero point)
must be multiplied by the sum of the *rounded* activations, the same as the codes: then the rounding errors of the two terms cancel for the most part. A sum of the
activations as they are, or with a second digit, looks better and is worse for codes of 2 to 6 bits: in the test cases it put single tokens off by up to 56%,
where the sum of the same digits stays within 7.6%. Only codes of 8 bits gain by the finer sum
(GPTQ's largest error in the tests is 4.1% with it and 5.1% without), and there it is kept.

`rocm-grouped-lossy` rounds four things to bfloat16, each number by itself, to nearest with halves to even: `x`, the weights, the gated
activations times the pick's `weight` (for `IQ4_NL` `weight` is applied in the last sum instead), and the output of `down` for each pick.
The sums are float32. Error of `y`, and time against `rocm-grouped`, on a Radeon 8060S (`n=128 k=8 h=2048 ffn=768`):

| | Median token | Worst token | 1 token | 16 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|
| `Q4_K` | 0.35 to 0.45% | 0.81% | 3.0 times the time | 0.96 | 0.74 | 0.51 |
| `Q8_0` | 0.44 to 0.45% | 0.86% | 1.1 | 0.99 | 0.87 | 0.59 |
| `IQ4_NL` | 0.35 to 0.43% | 0.85% | 2.8 | 0.81 | 0.68 | 0.50 |

It also takes `Q5_K`, which `rocm-grouped` does not; its errors are the same. On the small test cases single tokens are off
by up to 1.7%: those whose result hangs on a few large numbers, so that the rounding does not average out. Where the format allows it,
look at `experts_f16` in `rocm-slender` first: it is specified exactly, its median error is about 0.05%, and at 256 tokens it takes 1.10
times the time of this one for `Q4_K`, 1.21 for `Q8_0` and 1.08 for `Q5_K`.

`vulkan-strips-lossy` rounds `x`, the weights and the gated activations to float16, each number by itself. On an NVIDIA GPU the sum over a row is
float16 too, on others float32, and most of the error on an RTX 4070 comes from that. A single token, and experts that few tokens picked, are computed in
float32 without rounding. Error of `y` for 256 tokens, and time against the fastest exact Vulkan implementation (`n=128 k=8 h=2048 ffn=768`):

| | Median token | Worst token | 1 token | 16 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|
| RTX 4070, `Q4_K` | 0.37% | 0.57% | 1.00 times the time | 0.88 | 0.64 | 0.55 |
| RTX 4070, `Q8_0` | 0.38% | 0.51% | 1.00 | 0.98 | 0.76 | 0.53 |
| RTX 4070, AWQ of 4 bits | 0.36% | 0.57% | 1.00 | 0.91 | 0.52 | 0.39 |
| Radeon 8060S, `Q4_K` | 0.050% | 0.099% | 1.00 | 0.99 | 0.96 | 0.65 |
| Radeon 8060S, `Q8_0` | 0.050% | 0.082% | 1.00 | 0.99 | 0.95 | 0.59 |
| Radeon 8060S, AWQ of 4 bits | 0.045% | 0.081% | 1.00 | 1.01 | 0.60 | 0.46 |

It takes every type that `vulkan-strips` takes. On the RTX 4070 the error grows with the columns: 0.8% for the worst token with `h=7168`, 1.2% with `h=8192`. In
the test cases single tokens are off by up to 0.8% there and 0.3% on the Radeon, in 600 random cases by up to 2.0% and 0.6%: those whose exact `y` is a small
difference of large terms. No sum can overflow: a power of two for each row of activations brings the sum of their magnitudes to between 2^14 and 2^15, and one for each row
of weights brings those below 1. So the error is the same for activations of 1e-15 and of 1e10. NaN and infinities in `x` make all of that token's `y` not finite.

Float16 sums over 128 or 256 columns, added up in float32, bring the median error on the RTX 4070 from 0.37% to 0.12 or 0.15%, and float32 sums throughout to
0.05%. That takes 9 to 19% more time for 256 and 1,024 tokens on 32 experts, and 31 to 36% more, so it is not done.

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

**One token on a Radeon 8060S, `IQ4_NL`, from memory and from the cache.** 10 of 512 experts, other ones at each call, so that no
weight is in a cache; and the same 10 each time. Microseconds, medians of 15 alternating runs. The first line only reads the weights:

| | `h=2560 ffn=640` (27.6 MB), from memory | the same, from the cache | `h=2048 ffn=768` (26.5 MB), from memory |
|---|--:|--:|--:|
| reading alone, one launch | 118 | 29 | |
| `rocm-grouped` | 141 | 82 | 131 |
| `rocm-one-launch` | 138 | 56 | 131 |

`rocm-one-launch` takes a third less time from the cache, and from memory 2% less or none. What did not help there either: 32-bit
aligned loads, more or fewer rows to a wave, activations in shared memory, reading one matrix after the other (9% slower), and waves that only
bring the weights into the cache ahead of the others (14 to 21% slower).

`rocm-one-launch-direct` is the same kernel started without HIP, by [`launch-chain/rocm-direct`](../launch-chain/SPEC.md). For the benchmark
case (`n=128 k=8 h=2048 ffn=768`, from the cache) the two took 40.7 and 42.7 microseconds a call in a row, and 102 and 125 for a single call and the wait
for it: medians of alternating runs in one process.

`experts_quant` exists for its speed on a prompt: the codes of weights and activations go to the
hardware's narrowest products as they are, 4-bit on some GPUs' tensor cores and 8-bit on a CPU's. `experts_fp4x2` does twice those
products and needs no calibration.

### Routing alone

`cpu-route`, `cuda-route`, `rocm-route`, `vulkan-route` and `metal-route` have `route` with all four scores and
`route_table`, and nothing else. The implementations with experts have `route` with scores 0 and 1 and refuse the others.
Times of one call in microseconds, the medians of alternating runs in one process; the older one is `cuda-grouped`,
`rocm-grouped`, `vulkan-grouped`, `metal-grouped` or, on the CPU, `cpu-avx512`:

| | `score` 0, n=128 k=8, m=1 / 256: older | new | `score` 1, n=256 k=8, m=1 / 256: older | new |
|---|--:|--:|--:|--:|
| RTX PRO 6000 (CUDA) | 5.7 / 5.9 | 2.4 / 2.6 | 5.8 / 6.1 | 3.4 / 3.6 |
| Radeon 8060S (ROCm) | 5.1 / 5.8 | 4.2 / 4.7 | 5.5 / 6.4 | 4.7 / 6.1 |
| RTX 4070 (Vulkan) | 6.9 / 7.0 | 5.4 / 6.2 | 7.1 / 7.3 | 5.7 / 7.1 |
| Radeon 8060S (Vulkan) | 4.0 / 4.4 | 3.0 / 3.4 | 4.9 / 5.7 | 4.7 / 5.0 |
| M5 Ultra (Metal) | 15.0 / 8.1 | 5.4 / 4.3 | 18.8 / 11.2 | 7.3 / 6.5 |
| Xeon Max 9470, one thread | 0.25 / 66 | 0.35 / 44 | 0.37 / 93 | 0.24 / 63 |

**On the CPU the new one is slower for a single token with `score` 0 and 128 experts.** That time is of the same token again and
again, whose branches the processor learns; it varied from 0.22 to 0.39 between runs. With 256 different tokens a token takes 0.17,
against 0.26 of the older one. The time for `score` 1 and 256 tokens varied too, from 63 to 80.

Two ways to find the picks on a GPU:

- **Sort**: every warp sorts 64 experts in its registers, and one warp then merges the best sixteen of each. Its time hardly grows
  with `n`, but it takes a warp for every 64 experts.
- **One after another**: one warp for a token, `k` rounds of a maximum over its lanes. It leaves room for more tokens at once.

On the NVIDIA GPU with CUDA the sort was faster at every size measured. On the others it depends on the number of tokens and
experts; the limits in the sources are measured on one GPU each.

With `norm`, without a bias and with a negligible `eps`, a softmax needs only the logits of the picks: the sum over all experts
cancels. The new implementations use that.

### Blocks or strips

`cuda-grouped` and `cuda-grouped-lossy` read the blocks of a GGUF file as they are. `cuda-strips` and `cuda-strips-lossy` have the same weights
rearranged at load into strips of 16 rows, the layout that `cuda-tr-infer` has for grouped integers. Microseconds on an RTX PRO 6000 (Max-Q) with
`n=128 k=8 h=2048 ffn=768`; what is compared ran in turn in one process, and every number is a median. Exact:

| | m=1 | m=4 | m=16 | m=64 | m=256 | m=1024 | m=2048 |
|---|---|---|---|---|---|---|---|
| `Q8_0`, `cuda-grouped` / `cuda-strips` | 17.8 / 18.9 | 66.7 / 70.1 | 286 / 279 | 481 / 476 | 724 / 738 | 1590 / 1646 | 2816 / 2883 |
| `Q4_K`, `cuda-grouped` / `cuda-strips` | 18.7 / 22.3 | 63.2 / 71.3 | 254 / 248 | 369 / 363 | 621 / 568 | 1402 / 1257 | 2609 / 2244 |
| `Q5_K`, `cuda-grouped` / `cuda-strips` | 21.7 / 28.3 | 74.5 / 87.4 | 220 / 213 | 438 / 413 | 666 / 619 | 1513 / 1362 | 2770 / 2420 |
| `Q6_K`, `cuda-grouped` / `cuda-strips` | 22.4 / 23.4 | 77.3 / 69.4 | 317 / 240 | 583 / 446 | 963 / 738 | 2341 / 1719 | 4310 / 3082 |
| `Q4_0`, `cuda-grouped` / `cuda-strips` | 17.3 / 17.6 | 49.6 / 47.8 | 223 / 213 | 374 / 326 | 630 / 533 | 1393 / 1193 | 2587 / 2117 |
| `IQ4_NL`, `cuda-grouped` / `cuda-strips` | 18.9 / 20.2 | 54.7 / 53.8 | 243 / 228 | 396 / 375 | 647 / 574 | 1431 / 1259 | 2655 / 2245 |

Grouped integers, for which there are no blocks, exact, `cuda-tr-infer` / `cuda-strips`:

| | m=1 | m=4 | m=16 | m=64 | m=256 | m=1024 | m=2048 |
|---|---|---|---|---|---|---|---|
| AWQ, 4 bits, a scale for 128 columns, zero points | 27.6 / 21.0 | 80.1 / 59.5 | 261 / 228 | 627 / 366 | 1250 / 563 | 2550 / 1241 | 4267 / 2187 |
| MLX, 4 bits, a scale for 64 | 26.5 / 20.5 | 77.6 / 59.2 | 415 / 215 | 735 / 375 | 1342 / 578 | 2756 / 1305 | 4620 / 2334 |
| compressed-tensors, 5 bits, 128, zero points | 29.7 / 27.7 | 94.1 / 79.3 | 448 / 193 | 755 / 409 | 1423 / 612 | 2874 / 1315 | 4726 / 2336 |
| GPTQ, 3 bits, 128, zero points | 30.0 / 25.2 | 88.3 / 73.0 | 395 / 167 | 726 / 366 | 1472 / 551 | 2704 / 1254 | 4561 / 2242 |
| compressed-tensors, 8 bits, a scale a row | 20.5 / 19.6 | 74.3 / 66.1 | 278 / 310 | 666 / 532 | 1239 / 751 | 2535 / 1639 | 4269 / 2909 |
| MLX, 8 bits, 64 | 25.4 / 26.8 | 93.7 / 105 | 354 / 364 | 871 / 570 | 1505 / 876 | 2978 / 1866 | 4896 / 3260 |

Activations rounded to 8 bits, with tr-infer's own kernels for both layouts beside them (its tiles for strips begin at 17 picks):

| | m=1 | m=4 | m=16 | m=64 | m=256 | m=1024 | m=2048 |
|---|---|---|---|---|---|---|---|
| `Q8_0`, `cuda-grouped-lossy` / `cuda-strips-lossy` | 29.0 / 33.6 | 82.4 / 81.4 | 231 / 219 | 392 / 387 | 510 / 500 | 903 / 860 | 1536 / 1465 |
| `Q8_0`, tr-infer, blocks / strips | 29.0 / - | 86.6 / 87.9 | 230 / 236 | 391 / 392 | 516 / 513 | 911 / 894 | 1563 / 1541 |
| `Q4_K`, `cuda-grouped-lossy` / `cuda-strips-lossy` | 27.4 / 35.3 | 54.8 / 60.0 | 171 / 180 | 257 / 262 | 374 / 366 | 792 / 735 | 1400 / 1303 |
| `Q4_K`, tr-infer, blocks / strips | 27.6 / - | 77.6 / 105 | 172 / 280 | 261 / 429 | 381 / 596 | 815 / 1212 | 1453 / 2071 |
| `Q5_K`, `cuda-grouped-lossy` / `cuda-strips-lossy` | 28.9 / 38.4 | 55.6 / 56.3 | 160 / 163 | 302 / 310 | 412 / 406 | 875 / 810 | 1515 / 1411 |
| `Q5_K`, tr-infer, blocks / strips | 29.4 / - | 56.7 / 209 | 158 / 507 | 305 / 878 | 416 / 1020 | 887 / 1869 | 1564 / 2989 |
| `Q4_0`, `cuda-grouped-lossy` / `cuda-strips-lossy` | 29.2 / 31.2 | 54.3 / 47.4 | 194 / 148 | 283 / 234 | 377 / 330 | 700 / 655 | 1211 / 1159 |
| `Q4_0`, tr-infer, blocks / strips | 29.1 / - | 54.3 / 105 | 193 / 262 | 280 / 410 | 383 / 541 | 719 / 1042 | 1262 / 1747 |

Grouped integers with activations rounded to 8 bits, tr-infer's tiles / `cuda-strips-lossy`:

| | m=1 | m=4 | m=16 | m=64 | m=256 | m=1024 | m=2048 |
|---|---|---|---|---|---|---|---|
| AWQ, 4 bits, a scale for 128 columns, zero points | - / 40.4 | 117 / 56.1 | 250 / 170 | 405 / 274 | 592 / 354 | 1240 / 717 | 2119 / 1245 |
| MLX, 4 bits, a scale for 64 | - / 34.3 | 97.5 / 51.9 | 231 / 151 | 379 / 250 | 536 / 336 | 1134 / 717 | 1958 / 1273 |
| compressed-tensors, 5 bits, 128, zero points | - / 43.1 | 156 / 53.6 | 408 / 171 | 662 / 313 | 867 / 414 | 1625 / 793 | 2668 / 1357 |
| GPTQ, 3 bits, 128, zero points | - / 42.0 | 159 / 58.5 | 345 / 112 | 652 / 257 | 804 / 353 | 1536 / 715 | 2567 / 1262 |
| compressed-tensors, 8 bits, a scale a row | - / 34.0 | - / 75.0 | - / 237 | - / 388 | - / 482 | - / 812 | - / 1399 |
| MLX, 8 bits, 64 | - / 58.2 | - / 83.3 | - / 263 | - / 409 | - / 550 | - / 971 | - / 1645 |

- **For batches strips cost no time.** From 16 tokens on, `cuda-strips` takes 0.70 to 1.04 times the time of `cuda-grouped`, and `cuda-strips-lossy` 0.76 to
  1.05 times that of `cuda-grouped-lossy`. What makes strips as fast: steps of 64 or 128 columns, not 32; scales read a step ahead, once for a group; and the packed codes copied to
  shared memory as they are.
- **For a single token blocks are faster**, by up to 1.3 times with `Q5_K` and by a few percent with `Q4_0`. 32 columns of a row lie together in a block. In a strip they
  are in two steps, as words of 4 columns, and a fifth bit is in a third place, so a thread makes more loads for the same bytes.
- **Grouped integers**: `cuda-strips` is faster than `cuda-tr-infer`, by 1.2 to 2.7 times from 64 tokens on, except with 8 bits up to 16 tokens, where
  it is up to 12% slower.

**On ROCm and Vulkan**, `rocm-strips` and `vulkan-strips` do `experts` and `experts_f16` from such strips, laid once at load on the CPU (0.01 to 0.5 s for
each 100 to 200 MiB, at most 0.2% more memory). For `experts` they have every type here but bfloat16, among them grouped integers, FP8 and MXFP4. Where a type
needs no laying out, look at the others first. On a Radeon 8060S, `experts` in `rocm-grouped` is up to 15% faster for `Q8_0`, and for `Q4_K` but for 4 tokens.
`experts_f16` with `Q4_K` at 256 tokens is 13% faster in `rocm-slender`. From 256 tokens on, `experts` in `vulkan-grouped` is faster than `vulkan-strips` for
`Q4_K` and `IQ4_NL` by up to 40%, and for `Q8_0` by up to 18% (equal at 256 tokens on an RTX 4070). For 1,024 tokens take `experts_f16` if its rounding is
acceptable: it takes 50 to 75% of the time of `experts`.

**On Apple GPUs**, `metal-strips` does `experts` and `experts_f16` from the same strips, in all the types that `rocm-strips` has. One CPU thread of an
M5 Ultra lays 128 experts of 3 x 2048 x 768 weights (300 to 600 MiB) in 0.4 to 1.5 s, FP8 in 0.03 s; the strips are at most 0.2% larger, and the
original is not needed after that. Microseconds of `experts` on an M5 Ultra, `n=128 k=8 h=2048 ffn=768`, timed in turn in one session:

| Weights | | m=1 | m=4 | m=16 | m=64 | m=256 | m=1024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | `metal-strips` | 34.6 | 131 | 415 | 867 | 1398 | 2798 |
| | `metal-grouped` | **26.2** | **113** | **396** | 1568 | 1544 | 3645 |
| `Q4_K` | `metal-strips` | 34.1 | 93.6 | 339 | 914 | 1462 | 3085 |
| | `metal-grouped` | **30.0** | **73.3** | **238** | 948 | 2252 | 5729 |
| `Q6_K` | `metal-strips` | 35.0 | 99.4 | 339 | 1073 | 1805 | 4175 |
| compressed-tensors, 4 bits, a scale for 32 | `metal-strips` | 29.2 | 76.6 | 265 | 884 | 1357 | 2797 |
| NVFP4 | `metal-strips` | 34.7 | 88.9 | 322 | 838 | 1268 | 2589 |
| FP8, a scale a row | `metal-strips` | 33.1 | 120 | 413 | 830 | 1283 | 2615 |

- **For few tokens with `Q8_0` or `Q4_K` take `metal-grouped`**: it needs no laying out and is up to 1.4 times faster. With DeepSeek-V3's sizes
  (`n=32 h=7168 ffn=2048`) that holds up to 4 tokens. From 64 tokens on, or 16 with those sizes, `metal-strips` takes 0.49 to 0.96 of its time.
- With several tokens to an expert `metal-strips` splits activations into two float16, which hold their digits down to about 2^-17 of the largest in a row. Where that one meets only
  zeros among the weights, results were off by 5e-6 with one of 10^6 among activations around 1, by 5e-5 with 10^7, and wrong altogether with 10^12; before `down` a few
  rows of `gate` and `up` 3,000 times as large as the others were enough for 1e-4. It therefore takes out the largest activations of rows in which more than
  three quarters of the others are less than 2^-18 of them, and multiplies these apart, in float32. Without such activations that takes 0 to 1% of the time, up to 4% for
  experts of 512 x 1024. With one in each token a batch takes 4 to 41% longer. `metal-grouped` multiplies float32 activations and needs nothing of the kind.
- `experts_f16` in `metal-strips` takes 0.54 to 0.63 of the time of `experts` at 256 and 1,024 tokens (`Q8_0`, `Q4_K`, 4-bit integers), and at 16 tokens a little more.

**On Arm CPUs**, `cpu-neon-strips` does `experts` in 18 types (not FP8 and bfloat16) from the same strips on one thread. It is this repository's Arm product for
grouped integers, called for each expert with its picks, up to 8 at a time, and takes as long as those products by themselves. It holds activations as four 8-bit digits relative
to the largest of up to 128 columns that share a scale. While at most twelve, a quarter of these and less than half of those that are not zero reach a 128th of the largest, it is taken out and multiplied
in float32, so that the others keep their digits where it meets zeros. Without such activations that takes no time that could be measured. With one in each token NVFP4 takes 41 to 44% longer,
`Q3_K`, MXFP4 and compressed-tensors with a scale for 32 columns 10 to 18%, and the others as long as before. Milliseconds on one thread of an M5 Ultra, `n=128 k=8 h=2048 ffn=768`:

| Weights | m=1 | m=4 | m=16 | m=64 |
|---|---|---|---|---|
| `Q8_0` | 0.82 | 3.27 | 13.0 | 51.6 |
| `Q4_K` | 1.33 | 5.07 | 18.0 | 64.9 |
| `Q6_K` | 1.86 | 7.14 | 24.3 | 84.6 |
| NVFP4 | 1.52 | 5.74 | 20.9 | 73.4 |
| MXFP4 | 1.10 | 4.24 | 15.3 | 55.8 |
| compressed-tensors, 4 bits, a scale for 32 | 1.01 | 4.02 | 15.5 | 58.4 |
| MLX, 4 bits, a scale for 64 | 0.91 | 3.57 | 13.7 | 51.7 |

### Joined or one after another

`step` in one call against its parts one after another. Each cell has two times: the joined kernels (`cuda-fused`, `cpu-fused`), then the
same arithmetic with single ones of this repository: the router's product with `dense-matmul`'s `cuda-tr-infer` or `cpu-tr-infer`, then
`route`, `experts` with the implementation that is fastest for the type and size, and an addition for the shared expert.

| GPU, microseconds | m=1 | m=4 | m=8 | m=16 | m=256 |
|---|---|---|---|---|---|
| `Q4_K` | 25.2 / 25.7 | 64.6 / 74.7 | 118 / 128 | 193 / 207 | 671 / 703 |
| `Q8_0` | 26.5 / 27.2 | 67.1 / 67.7 | 170 / 174 | 297 / 302 | 856 / 816 |
| `Q6_K` | 30.5 / 33.0 | 93.3 / 104 | 176 / 212 | 304 / 345 | 1246 / 2450 |
| NVFP4 | 21.3 / 23.3 | 50.6 / 59.0 | 96.3 / 118 | 183 / 338 | 812 / 1069 |

| One CPU thread, milliseconds | m=1 | m=4 | m=16 | m=256 |
|---|---|---|---|---|
| `Q4_K` | 2.32 / 2.26 | 10.2 / 10.0 | 34.8 / 34.3 | 201 / 200 |
| `Q8_0` | 2.81 / 2.78 | 11.9 / 11.5 | 40.0 / 39.7 | 225 / 223 |
| `Q6_K` | 4.19 / 4.31 | 14.8 / 15.0 | 47.0 / 47.3 | 221 / 220 |
| NVFP4 | 3.26 / 3.20 | 11.9 / 11.8 | 38.8 / 37.9 | 206 / 203 |

`n=128 k=8 h=2048 ffn=768`, sigmoid scores and `shared` 1. On the RTX PRO 6000 (Max-Q) both ways ran in one process with the same buffers for
`x` and the weights, in turns; every time is that of many calls started on one stream without waiting in between, and the median of 21. On one thread
of the Xeon MAX 9470 likewise, softmax scores, other programs running on its other cores.

- **On the GPU joining mostly pays**: 2 to 9% for one token, 8 to 18% for 4 and 8 (`Q8_0`: 1 to 3%). It saves two to four launches, a kernel that
  only groups the tokens, and passes over numbers that the kernel before had at hand. For `Q8_0` and 256 tokens it lost 5%.
  With DeepSeek-V3's sizes (`n=32 h=7168 ffn=2048`) one token took 2% longer with `Q4_K` and 5% less with NVFP4, 32 tokens 24% and 12% less.
- The table is from before `cuda-grouped` had `Q6_K` tiles. For 256 tokens these take 967 microseconds where the fastest single kernel took 2300,
  so one after another now comes to about 1110, less than joined.
- The larger gains for 16 tokens and more are not from joining alone. NVFP4 at 16 tokens, and `Q6_K` and NVFP4 at 256, run here on other
  kernels than the single ones have: rows by picks, and the float16 tensor cores.
- **On one CPU thread it does not pay**: the joined times are from 3% lower to 3% higher, which is no more than they scatter. The router's product and the choice are at most 2%
  of the time, and there is no launch to save. `cpu-fused` is there for the one call.
