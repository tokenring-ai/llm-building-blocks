# Gated feed-forward block

The dense feed-forward layer of Llama, Qwen, Gemma and most models since, in one call: RMSNorm, the products with `gate` and `up`, the
activation, the product with `down`, and the residual. **The shared expert** of a mixture-of-experts layer is the same block without the
norm, sometimes with a gate for each token; see [below](#as-a-shared-expert).

Papers: [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), [RMSNorm](https://arxiv.org/abs/1910.07467).
[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement. `ffn` gives the numbers of
[transformers](https://github.com/huggingface/transformers) 5.17.0 in float64, to 4e-15: `LlamaMLP` (SiLU, GELU), `Gemma3MLP`,
`Glm5NextTextMLP`, `DeepseekV4MLP` and `MiniMaxM3VLDenseMLP`, with `LlamaRMSNorm` and `Gemma3RMSNorm`, and the shared expert in
`Qwen3NextSparseMoeBlock`; and of `BailingMoeV3MLP` in the code published with Ling 3.2. `ffn_bf16` was checked against the same steps in
PyTorch with its own bfloat16 conversion.

## Shapes

All tensors are row-major and contiguous. `m` is the number of tokens, `h` the hidden size, `ffn` the intermediate size.

| Tensor | Type and shape | |
|---|---|---|
| `x` | float32 `[m][h]` | hidden states |
| `gate`, `up` | the bytes of `[ffn][h]` weights | uint16 for `type` 30, else uint8 |
| `down` | the bytes of `[h][ffn]` weights | the same type |
| `gate_scale`, `up_scale` | uint8 `[ffn][h / 16]` | `type` 100 only |
| `down_scale` | uint8 `[h][ffn / 16]` | `type` 100 only |
| `gate_global`, `up_global`, `down_global` | float32 `[1]` | `type` 100 only; they divide |
| `norm_weight` | float32 `[h]` | `norm` 1 only: the scale of the RMSNorm |
| `token_gate` | float32 `[h]` | `gated` 1 only |
| `r` | float32 `[m][h]` | `add` 1 only: what the result is added to |
| `y` | float32 `[m][h]` | the result |

| `type` | | `h` and `ffn` are multiples of | Layout, byte for byte |
|---|---|---|---|
| 30 | bfloat16 | 16 | [matrix product with float weights](../dense-matmul/SPEC.md#shapes) |
| 8 | GGUF `Q8_0` | 32 | [block-quantized matrix product](../quantized-matmul/SPEC.md#blocks) |
| 12 | GGUF `Q4_K` | 256 | the same |
| 100 | NVFP4 | 16 | `format` 0 of [the product with NVFP4 weights](../float-quant-matmul/SPEC.md#shapes), whose `W`, `scale` and `global_scale` are `gate`, `gate_scale` and `gate_global` here, and so on |

There is no padding. Weights are finite; NVFP4's scale codes are `0` to `0x7e`, its global scales positive and finite with finite reciprocals.
Nothing else is changed in place, but `y` may be the same memory as `r` or `x`.

`x` should be finite. A token with a NaN or an infinity in `x` gets results that are not finite where the formulas give such, and changes no other token: the clamps of `act` 3 to 5
must hand a NaN on, which many functions for a minimum do not.

Parameters: `m`, `h`, `ffn`, `type`, `act`, `limit` (for `act` 3 to 5, positive), `norm`, `eps` (for `norm` 1), `gated`, `add`.
(`spread`, `peak` and `data` only shape the test data.)

## Operations

### `ffn`

```
v = x / sqrt(mean(x^2) + eps) * norm_weight         [m][h], a mean for each token; norm 0: v = x
g = gate v,  u = up v                               [m][ffn]
a = activation(g, u)                                [m][ffn]
d = down a                                          [m][h]
c = sigmoid(sum over j of v[t][j] * token_gate[j])  one for each token; gated 0: c = 1
y = r + c * d                                       add 0: y = c * d
```

| `act` | `activation(g, u)` | |
|---|---|---|
| 0 | `silu(g) * u` | SwiGLU; `silu(v) = v / (1 + exp(-v))` |
| 1 | `gelu(g) * u` | GeGLU; `gelu(v) = v (1 + erf(v / sqrt(2))) / 2` |
| 2 | `gelu_tanh(g) * u` | `gelu_tanh(v) = v (1 + tanh(sqrt(2 / pi) (v + 0.044715 v^3))) / 2` |
| 3 | `silu(min(g, L)) * clamp(u, -L, L)` | `L` is `limit`. The gate is cut off **before** the SiLU |
| 4 | `min(silu(g), L) * clamp(u, -L, L)` | **after** the SiLU |
| 5 | `G * sigmoid(1.702 G) * (clamp(u, -L, L) + 1)`, `G = min(g, L)` | gpt-oss's SwiGLU, with separate `gate` and `up` |

The gate is cut off above only. Acts 3 and 4 are different functions, and models with the same setting `swiglu_limit` use one or the other.

**Nothing is rounded between the steps**: `v`, `g`, `u`, `a` and `d` are in about float32 precision, and sums may be taken in any order. An implementation may
apply the norm's division later, for example to `g` and `u`, because the products are linear. Rounding the activations to
bfloat16 is the other operation; rounding them to 8 bits or fewer is neither. As in the matrix products named above, an implementation
may split an activation into several smaller numbers that together hold float32's digits, or hold it as a 24-bit integer relative to the largest of 32 neighbours.
But a huge activation must not take the digits of the others, which counts where it meets only weights that are zero: with a ratio of 10^7 the 24-bit integers alone were off by 10 to 70%.
`cuda-fused`, `rocm-fused` and `vulkan-cooperative` therefore take such activations out of their group and add their products in float32, on ROCm at the end of each tile and on Vulkan in a dispatch beside the tiles.

**The rule.** A group's largest activation is taken out only while more than half of the group's non-zero numbers are smaller than it by more than a ratio, and only while there are not many like it:
in `x` no more than 4 of 32 numbers (8 of 64 or 128) may reach a 32nd of it, and before `down` no more than 4 of the 8 groups of 32 in the 256 columns around may have a number that does.
The ratio is 32 for `x`, 128 before `down`, 2^20 where two float16 hold a number, as with NVFP4, and 2^15 for `ffn_bf16` on Vulkan, where one float16 does. All is tested again after each one taken out.
The second condition is for ordinary data: SiLU leaves almost nothing of gates far below zero, and beside that the ordinary numbers of a group look huge. A huge column stands alone among its neighbours; the ordinary numbers
of a token with few gates above zero are spread over all of them.

**What it costs**, against the kernels that take nothing out, with 16 to 1,024 tokens. With `Q4_K` weights whose mean is zero, as those of trained matrices about are, and gates of standard deviation 2 and 10, at the three sizes of the tables below:
under 1% longer in the median with `vulkan-cooperative` on either GPU and at most 3%; 1% and at most 5% with `rocm-fused`; 3% and at most 6% with `cuda-fused`. On the test suite's kind of data, with gates of standard deviation 1 to 190, about 1% in the median on ROCm and Vulkan, and up to 7% (`rocm-fused`),
12% (`vulkan-cooperative` on the Radeon 8060S) and 7% (on the RTX 4070) in single sizes; with `cuda-fused` 0.3% in the median and up to 6%.
`Q4_K` costs more on the data of the tables below, whose matrices are random bytes: the mean of such weights is far from zero, so all gates of a token shift together, and many tokens have few gates above zero. With 256 tokens and twelve draws of such data a batch took, in the median for the three sizes of the tables, 2 to 8% longer on the Radeon with Vulkan and 2 to 22% on the RTX 4070; the worst draws took 18% and 32% longer. The draw of the tables
has one point that is worse still: 16.0 ms, not 10.6, for 4096 x 14336 with 256 tokens on the Radeon. With `rocm-fused` such data cost up to 22%, with `cuda-fused` 8 to 24%, and 43% for 16 tokens of 2560 x 768 (6 microseconds). `Q8_0` stays within about 5% everywhere.
Where nine of ten activations of `x` are nearly nothing, but not zero, the ordinary ones do look huge: the results are right, but 64 tokens took up to 28 times as long with Vulkan and 6.6 times with ROCm.

**What it gives up.** Several numbers that are all far larger than the others, and all meet only weights that are zero, still take the others' digits if they are too many for the rule. Of 1,920 random cases
with columns of zeros in `down` and rows of `gate` and `up` up to 3,000 times as large, 11 missed the bound on the Radeon with either kernel, all with `Q4_K`, by up to 2.1 times; on the RTX 4070 10 of 960, by up to 2.2 times. In `x`, three to six huge
columns in one group are enough: 8 of 128 random cases of `Q4_K` with so many missed the bound, by up to 3.4 times; without the condition none did.
Of 1,300 random layouts with activations up to 10^18, those 8 among them, 12 more missed it by far, all with activations above 10^15: squares or products of `gate` and `up` overflow float32, or the outputs are about 1e-32. Two of `Q8_0` with activations
above 10^17 were at 1.5 and 2.0 times the bound, and on Vulkan one of `ffn_bf16` at 1.03 times, without a huge activation: a sum near the middle between two bfloat16, as described under [Vulkan](#on-vulkan-yes-on-both-makes-of-gpu).
Lower ratios would take out much that is ordinary: with 16 for `x` the input of attention took up to twice as long.

For gates far below zero, `gelu` must not be computed as `1 + erf(v)`: the digits cancel. The tests have inputs for this.

### `ffn_bf16`

For `type` 30 and `norm` 0 only: how bfloat16 checkpoints are usually run, with every activation that enters a matrix product rounded.

```
q = bf16(x)
g = bf16(gate q),  u = bf16(up q)
a = bf16(activation(g, u))
d = bf16(down a)
c = sigmoid(sum over j of x[t][j] * token_gate[j])  from x, not from q
y = r + c * d                                       in float32; add 0: y = c * d
```

`bf16(v)` is the nearest bfloat16, halves to the even mantissa, subnormal numbers included. It is **another operation**, not a faster `ffn`: the
result of a test case's worst token changes by 0.4 to 0.6%.

A caller with a norm applies it before. Numbers below 2^-126 in size may be taken as zero where they enter a product.

**Several results are right.** Where the exact sum lies next to the middle between two bfloat16, float32 cannot tell which is nearer, and
either is right. That can change `y` by 0.2%. `errors()` in [`cases.py`](cases.py) follows each such value both ways and accepts what they can lead to, and nothing else.

## As a shared expert

A mixture-of-experts layer adds a dense block to the sum of the routed experts. Call `ffn` or `ffn_bf16` with

- `x`: the same input that the router and the experts see. The layer's norm is applied once, before all of them, so **`norm` is 0**;
- `r`: the experts' sum, `y` of [the mixture-of-experts step](../moe-experts/SPEC.md); `y` may be that memory. Whoever wants the residual of the whole layer adds it to that first;
- `ffn`: `moe_intermediate_size` times the number of shared experts, which checkpoints store as one block;
- `gated` 1 with `token_gate` = `shared_expert_gate.weight` for Qwen2-MoE and Qwen3-Next; `gated` 0 for DeepSeek, GLM and Kimi, which add it as it is.

## How models differ

| | `act` | `h` | `ffn` | |
|---|---|---|---|---|
| Llama 3 8B | 0 | 4096 | 14336 | `eps` 1e-5 |
| Qwen3 4B | 0 | 2560 | 9728 | `eps` 1e-6 |
| Gemma 3 4B | 2 | 2560 | 10240 | safetensors hold `norm_weight - 1`; GGUF files the sum. A second norm follows `down` |
| GLM and DeepSeek-V4 with `swiglu_limit` | 3 | | | |
| Ling 3 (`BailingMoeV3`) with `swiglu_limit` | 4 | | | |
| MiniMax-M3 | 5 | | | |

- **A norm after `down`** (Gemma 2 and 3, before the residual is added) is not part of the block: use `add` 0, then apply it and add.
- Not covered: bias vectors, blocks without a gate (`down act(up x)`), LayerNorm, `gate` and `up` of different types from `down`'s, and the
  capped SwiGLU `min(g, L1) sigmoid(g) clamp(u, L2)`, which tr-infer has for routed experts only.
- `gate` and `up` stored as one matrix are two matrices one behind the other: `gate` is the first `ffn` rows if the model splits the product that way.

## Accuracy

`y` is compared with the float64 reference by relative L2 error, one token at a time; the bounds are in [`cases.py`](cases.py): 3e-6 for `ffn`, and for
`ffn_bf16` 3e-7 for what lies outside the range of right results. They are for the final output, and come from measurement (largest error 1.5e-6). Among the inputs are
tokens with one activation 10,000 times larger than the others, and tokens that are zero.

**With acts 3 to 5 the bound holds where `limit` is not far below the size of the sums it cuts off.** Otherwise nearly all of `a` is constant or almost zero, and the few values
between carry the rounding of sums that were thousands of times larger. Random cases beyond the test suite, with `limit` 0.5 to 25, activations of very
different sizes and no norm, showed it, and only those: 12 of 890 on the CPU were off by 3e-6 to 3e-5, 9 of 517 on the GPU by 3e-6 to 7e-5. Moving the exact `g` and `u` by 2^-24 of the sizes of their terms
changes the exact result by about as much. Four of those on the GPU, with `Q4_K` and up to 7e-5, come from the 24-bit integers: rounding `x` to them and computing the rest exactly gives the same errors.

The sum with `r` hides an error of `d` where `r` is much larger; the cases with `add` 0 are there to show it.

## Speed

**Does joining the steps pay?** The joined block against the same steps one after another, with the library's fastest kernels that compute the same: RMSNorm,
`mul` of [`dense-matmul`](../dense-matmul/SPEC.md), [`quantized-matmul`](../quantized-matmul/SPEC.md) or [`float-quant-matmul`](../float-quant-matmul/SPEC.md)
three times, the activation, the addition. SiLU, with norm and residual. Same inputs, one process, both alternately; the median. The first
number is the joined block, the second the steps, in brackets how many times faster the block is.

### On a GPU: yes, most of all for small blocks

RTX PRO 6000 Blackwell Max-Q, microseconds, `cuda-fused` against the CUDA kernels of those primitives and tr-infer's step kernels for norm, activation and addition. All launches back to back on
one stream, nothing waits in between, after half a second of warming up; 11 rounds:

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens |
|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 237 / 233 (0.98) | 236 / 245 (1.04) | 270 / 281 (1.04) | 516 / 528 (1.02) | 1,432 / 1,505 (1.05) |
| 4096 x 14336 | `Q8_0` | 142 / 150 (1.06) | 185 / 198 (1.07) | 194 / 209 (1.08) | 363 / 382 (1.05) | 1,206 / 1,175 (0.97) |
| 4096 x 14336 | `Q4_K` | 68.7 / 73.2 (1.07) | 88.4 / 94.5 (1.07) | 105 / 112 (1.07) | 304 / 332 (1.09) | 1,076 / 1,117 (1.04) |
| 4096 x 14336 | NVFP4 | 59.6 / 72.1 (1.21) | 102 / 116 (1.14) | 122 / 135 (1.10) | 306 / 329 (1.08) | 1,087 / 1,149 (1.06) |
| 2560 x 9728 | bfloat16 | 91.4 / 99.1 (1.08) | 102 / 115 (1.13) | 125 / 126 (1.01) | 202 / 222 (1.10) | 577 / 582 (1.01) |
| 2560 x 9728 | `Q8_0` | 38.7 / 43.6 (1.13) | 52.9 / 61.9 (1.17) | 61.6 / 71.1 (1.15) | 142 / 159 (1.12) | 526 / 564 (1.07) |
| 2560 x 9728 | `Q4_K` | 34.5 / 35.9 (1.04) | 45.5 / 52.3 (1.15) | 53.5 / 60.7 (1.14) | 140 / 152 (1.09) | 494 / 517 (1.05) |
| 2560 x 9728 | NVFP4 | 27.4 / 39.1 (1.43) | 51.5 / 64.1 (1.24) | 61.4 / 72.8 (1.19) | 136 / 155 (1.14) | 472 / 509 (1.08) |
| 2560 x 640 | bfloat16 | 7.7 / 15.0 (1.95) | 13.8 / 30.8 (2.23) | 16.6 / 45.3 (2.74) | 25.9 / 35.7 (1.37) | 63.9 / 70.0 (1.09) |
| 2560 x 640 | `Q8_0` | 7.0 / 13.7 (1.96) | 13.8 / 23.2 (1.68) | 14.1 / 27.6 (1.97) | 22.2 / 37.0 (1.67) | 52.8 / 67.1 (1.27) |
| 2560 x 768 | `Q4_K` | 8.1 / 13.1 (1.63) | 14.0 / 23.2 (1.65) | 13.7 / 26.3 (1.92) | 23.3 / 36.1 (1.55) | 59.1 / 71.5 (1.21) |
| 2560 x 640 | NVFP4 | 7.3 / 13.4 (1.82) | 12.9 / 23.3 (1.80) | 13.4 / 24.8 (1.85) | 22.5 / 40.8 (1.82) | 53.0 / 68.1 (1.29) |

- **A shared expert (the smallest blocks here) is 1.6 to 2.7 times faster** up to 16 tokens: its products are short, so the launches themselves are a large part of the time, and the block needs two (one token) or five
  where the steps need six or more.
- Blocks with matrices of 4096 x 14336 gain 3 to 21%, except for one token of bfloat16 and 256 tokens of `Q8_0`, where the steps are 2 to 3% faster. There the time is that of the products. With one
  token it is that of reading the weights: 352 MB of bfloat16 in 0.24 ms are 1.5 TB/s, of the 1.8 TB/s of the data sheet.
- `gate` and `up` side by side in one launch are not always better: two bfloat16 matrices that do not fit in the cache together push each other out, and in one launch cost 10 to 16% more than in a launch each (4096 x 14336, 48 to 128 tokens).
  `cuda-fused` gives each its own there.
- The matrices are read again and again here. The smaller ones stay in the card's 128 MB L2 cache, where a model that walks through all of its layers does not find them.

For `ffn_bf16` with 4 to 8 tokens, tensor cores beat a kernel that keeps `x` in shared memory by 1.2 to 3.7 times, more with more tokens. With one token there is no difference
to speak of, and with two it depends on the size (level at `2 h ffn` = 2^24).

### On an Apple GPU: yes, for one token by up to 2.8 times

M5 Ultra with 80 GPU cores, microseconds, `metal-fused` / the steps (quotient). The steps are plain kernels for norm, activation and addition and
the fastest `mul` of those primitives on Metal, for `Q8_0` and `Q4_K` the faster of `metal-strips` and `metal-tensor-ops`. All dispatches are in
one encoder with a barrier after each; two runs with the implementations in opposite order, the median of 7 rounds in each. SiLU, norm and residual, but 2560 x 640 and 2560 x 768 are shared experts, without the norm:

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 327 / 333 (1.02) | 344 / 357 (1.04) | 481 / 514 (1.07) | 679 / 747 (1.10) | 1,955 / 2,255 (1.15) | 7,653 / 7,916 (1.03) |
| 4096 x 14336 | `Q8_0` | 167 / 182 (1.09) | 176 / 227 (1.29) | 323 / 320 (0.99) | 587 / 651 (1.11) | 1,970 / 2,251 (1.14) | 7,360 / 7,666 (1.04) |
| 4096 x 14336 | `Q4_K` | 88.2 / 121 (1.37) | 153 / 183 (1.19) | 266 / 431 (1.62) | 614 / 813 (1.33) | 2,064 / 2,313 (1.12) | 7,783 / 7,951 (1.02) |
| 4096 x 14336 | NVFP4 | 84.9 / 113 (1.33) | 142 / 380 (2.68) | 215 / 370 (1.72) | 524 / 1,157 (2.21) | 1,797 / 3,895 (2.17) | 6,736 / 14,202 (2.11) |
| 2560 x 9728 | bfloat16 | 128 / 139 (1.09) | 135 / 148 (1.10) | 203 / 221 (1.09) | 259 / 300 (1.16) | 834 / 846 (1.01) | 3,329 / 3,530 (1.06) |
| 2560 x 9728 | `Q8_0` | 42.7 / 57.5 (1.35) | 61.7 / 82.8 (1.34) | 147 / 170 (1.16) | 263 / 331 (1.26) | 872 / 992 (1.14) | 3,212 / 3,501 (1.09) |
| 2560 x 9728 | `Q4_K` | 39.7 / 61.3 (1.55) | 67.1 / 84.2 (1.26) | 126 / 184 (1.46) | 273 / 342 (1.25) | 922 / 1,009 (1.09) | 3,472 / 3,610 (1.04) |
| 2560 x 9728 | NVFP4 | 37.6 / 66.4 (1.76) | 73.2 / 227 (3.10) | 107 / 212 (1.99) | 236 / 537 (2.27) | 804 / 1,936 (2.41) | 2,998 / 6,224 (2.08) |
| 768 x 2560 | bfloat16 | 12.6 / 22.3 (1.77) | 18.2 / 28.7 (1.58) | 31.7 / 42.4 (1.34) | 45.9 / 68.7 (1.50) | 97.7 / 134 (1.37) | 293 / 337 (1.15) |
| 768 x 2560 | `Q8_0` | 9.6 / 20.5 (2.12) | 13.2 / 24.7 (1.87) | 35.9 / 78.3 (2.18) | 47.0 / 112 (2.38) | 104 / 159 (1.53) | 324 / 395 (1.22) |
| 768 x 2560 | `Q4_K` | 10.1 / 22.0 (2.17) | 13.5 / 24.8 (1.83) | 38.9 / 86.4 (2.22) | 50.2 / 119 (2.37) | 113 / 171 (1.51) | 368 / 412 (1.12) |
| 768 x 2560 | NVFP4 | 10.0 / 28.4 (2.83) | 13.5 / 72.6 (5.36) | 34.0 / 67.2 (1.98) | 44.8 / 103 (2.31) | 99.3 / 219 (2.21) | 303 / 611 (2.02) |
| 2560 x 640 | bfloat16 | 11.0 / 19.5 (1.77) | 15.1 / 26.2 (1.73) | 29.6 / 41.2 (1.39) | 46.4 / 66.2 (1.43) | 88.6 / 115 (1.30) | 256 / 284 (1.11) |
| 2560 x 640 | `Q8_0` | 8.7 / 17.2 (1.98) | 11.1 / 23.2 (2.09) | 33.5 / 75.6 (2.25) | 43.5 / 113 (2.60) | 98.2 / 149 (1.52) | 293 / 371 (1.27) |
| 2560 x 768 | `Q4_K` | 10.3 / 19.2 (1.86) | 12.6 / 25.2 (2.00) | 37.1 / 84.8 (2.28) | 51.7 / 121 (2.35) | 110 / 169 (1.54) | 366 / 433 (1.18) |
| 2560 x 640 | NVFP4 | 9.7 / 27.4 (2.81) | 12.1 / 72.2 (5.94) | 32.2 / 67.4 (2.09) | 41.7 / 101 (2.41) | 93.3 / 199 (2.13) | 269 / 596 (2.21) |

- **One token: 2 dispatches where the steps take 6** (shared expert: 5). In the small blocks, where dispatches and barriers cost as much as the arithmetic, this
  makes it 1.8 to 2.8 times faster. In the large ones part of the gain is that `x` is read once for two matrices, and part that the lanes share the weights in
  another way. **With bfloat16 there is hardly any**, 2 to 9%: reading the weights takes nearly all the time.
- **The norm need not wait for its sum of squares**: its factor comes after the products. That saves a dispatch, 1 to 3 microseconds at one token. But each group of rows then norms `x` again,
  and with large matrices and 3 to 7 tokens a dispatch before the products is faster after all: without it `Q4_K` takes up to 22% longer. The kernel chooses.
- **4 and 16 tokens: from nothing to 2.3 times**, more for NVFP4, whose kernel in `float-quant-matmul` goes over to tiles early. The least with
  4096 x 14336: 4 to 7% for bfloat16, and nothing for `Q8_0` with 16 tokens, where the steps were 1% faster in these runs and up to 2% in others.
- **Batches: 1.0 to 2.6 times, and with large matrices little of it is from joining.** With bfloat16 the steps' `mul` makes two float16 numbers of an activation as this
  block does, and with 4096 x 14336 and 2560 x 9728 joining gains 1 to 16%. NVFP4 gains 2.0 to 2.4 times, because its weights are
  rearranged at load, which no Metal kernel of `float-quant-matmul` does. `Q8_0` and `Q4_K`, whose steps use such weights already, show what joining as such is worth:
  2 to 14% from 256 tokens on with large matrices, 1.1 to 1.5 times with small ones.
- **What a model fixes is compiled in**: the widths, the epsilon, the limit, and into how many pieces a row is cut, so that the compiler knows how
  often loops run. The host makes a pipeline for each number of pieces it needs, at most five for each of the two products.
- **How a batch is cut decides as much as the kernel.** About 1,024 simdgroups are at work at once; fewer leave cores idle, and a few more leave them idle at the end. bfloat16
  weights are multiplied where they lie, without a copy in threadgroup memory, unless `gate` and `up` are too large for the cache together.
- **Tokens with a few activations more than 100,000 times as large as the rest take long.** If more than three quarters of the activations that a simdgroup splits, 128 for up to 4,096 columns,
  are below 2^-17 of the token's largest, two float16 lose digits, which shows where the large ones meet only zeros. Plain float32 loops then multiply that token again. With
  2560 x 9728 and one such token among 16 to 256 the block takes 4 to 33% longer, and with nothing but such tokens 4 to 13 times as long.

### On an AMD GPU: yes, the same way

Radeon 8060S (a GPU in the processor, about 230 GB/s of memory), microseconds, `rocm-fused` against the ROCm kernels of those primitives and tr-infer's step kernels, measured in the same way:

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 1,601 / 1,611 (1.01) | 1,587 / 1,626 (1.02) | 2,355 / 2,382 (1.01) | 3,227 / 3,285 (1.02) | 6,934 / 7,368 (1.06) | 24,379 / 26,373 (1.08) |
| 4096 x 14336 | `Q8_0` | 864 / 910 (1.05) | 885 / 919 (1.04) | 923 / 975 (1.06) | 2,239 / 2,329 (1.04) | 8,623 / 8,837 (1.02) | 34,564 / 35,295 (1.02) |
| 4096 x 14336 | `Q4_K` | 474 / 520 (1.10) | 631 / 677 (1.07) | 679 / 733 (1.08) | 2,413 / 2,492 (1.03) | 9,387 / 9,656 (1.03) | 37,339 / 38,155 (1.02) |
| 4096 x 14336 | NVFP4 | 447 / 488 (1.09) | 762 / 829 (1.09) | 792 / 868 (1.10) | 1,934 / 2,130 (1.10) | 6,892 / 7,631 (1.11) | 28,170 / 29,608 (1.05) |
| 2560 x 9728 | bfloat16 | 644 / 665 (1.03) | 660 / 684 (1.04) | 713 / 732 (1.03) | 838 / 895 (1.07) | 2,885 / 2,983 (1.03) | 11,473 / 12,110 (1.06) |
| 2560 x 9728 | `Q8_0` | 368 / 389 (1.06) | 406 / 430 (1.06) | 434 / 453 (1.04) | 1,001 / 1,051 (1.05) | 3,986 / 3,933 (0.99) | 14,783 / 15,096 (1.02) |
| 2560 x 9728 | `Q4_K` | 164 / 174 (1.06) | 284 / 319 (1.12) | 312 / 354 (1.14) | 1,070 / 1,132 (1.06) | 4,228 / 4,355 (1.03) | 16,053 / 16,442 (1.02) |
| 2560 x 9728 | NVFP4 | 162 / 185 (1.14) | 257 / 288 (1.12) | 280 / 318 (1.13) | 808 / 960 (1.19) | 2,987 / 3,226 (1.08) | 12,243 / 12,531 (1.02) |
| 2560 x 768 | bfloat16 | 18.9 / 29.8 (1.58) | 25.6 / 34.1 (1.33) | 37.6 / 58.5 (1.56) | 87.7 / 108 (1.24) | 304 / 319 (1.05) | 1,102 / 1,328 (1.20) |
| 2560 x 768 | `Q8_0` | 15.5 / 29.6 (1.91) | 36.4 / 58.2 (1.60) | 39.7 / 60.9 (1.53) | 104 / 135 (1.29) | 352 / 378 (1.07) | 1,361 / 1,549 (1.14) |
| 2560 x 768 | `Q4_K` | 15.2 / 28.4 (1.87) | 37.1 / 58.6 (1.58) | 40.5 / 61.2 (1.51) | 112 / 142 (1.27) | 377 / 403 (1.07) | 1,464 / 1,645 (1.12) |
| 2560 x 768 | NVFP4 | 14.7 / 28.9 (1.97) | 30.1 / 51.8 (1.72) | 33.2 / 56.5 (1.70) | 88.7 / 108 (1.22) | 297 / 346 (1.16) | 1,119 / 1,262 (1.13) |

- **Small blocks are 1.5 to 2 times faster for 1 to 16 tokens** (bfloat16 with 4 tokens 1.3), and 1.05 to 1.3 times for larger batches. When 300 MB of such blocks are gone through in turn, so that no weights are in the cache, one token is still 1.2 to 1.6 times faster.
- Large blocks gain 1 to 19%, except for `Q8_0` at 2560 x 9728 with 256 tokens, which is level (1.04 and 1.05 in other runs). With one token the time is that of the memory: 352 MB of bfloat16 in 1.6 ms are 220 GB/s.
- **A wave should read one matrix.** The first form gave each wave rows of both `gate` and `up`, so that it could go on to the activation alone. It was slower than separate
  launches for some sizes, with eight tokens of bfloat16 more than two times. Waves for `gate` beside waves for `up`, which pass their sums on through shared memory, are not.
- **The table is from before the test for huge activations.** Taken again for `Q8_0` and `Q4_K` with today's block, and with the `quantized-matmul` of that time in the steps, the quotients are the same within 0.05,
  but for 64 tokens of `Q4_K` at 2560 x 768 (1.20, not 1.27); the block's own times are within 3.5% of the table, with three exceptions of 6 to 9%. The steps with today's `quantized-matmul` take 1.2 to 1.5 times as long for 16 or more tokens of `Q4_K`, and as long as before for `Q8_0`: its test for huge activations is the one for `x`, and before `down`, in these tokens with few gates above zero,
  it takes ordinary numbers out. Whoever multiplies the three matrices one after another meets that, with weights as far from a mean of zero as these.
- `gate` and `up` in one launch were never clearly slower than in a launch each here, unlike on the larger GPU above.
- `Q8_0` and `Q4_K` get slower from 16 to 64 tokens by much more than bfloat16: their activations are split into two digits and multiplied twice at full precision. An engine that rounds activations to 8 bits
  needs half the time at 256 tokens (tr-infer's own steps: 2.1 ms for `Q8_0`, 1.9 ms for `Q4_K` at 2560 x 9728) and is off by about 2e-3 and 8e-4 of the result.
- `ffn_bf16`, which is what tr-infer runs for bfloat16 batches, takes 1.5 ms at 2560 x 9728 and 256 tokens, half of `ffn`, and is 0 to 7% faster than tr-infer's own steps with large blocks, 14 to 35% with 2560 x 768.

### On Vulkan: yes, on both makes of GPU

`vulkan-cooperative` against the Vulkan kernels of the same primitives and shaders for norm, activation and addition. All dispatches are in one command buffer with a barrier after each step; 11 rounds, in turns, after half a
second of warming up. The matrices of the steps are the same, but each product there takes activations of its own, which were made beforehand. Microseconds, on a **Radeon 8060S** (driver RADV):

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 1,599 / 1,603 (1.00) | 1,635 / 1,734 (1.06) | 2,302 / 2,312 (1.00) | 3,586 / 3,682 (1.03) | 9,739 / 10,026 (1.03) | 36,442 / 38,440 (1.05) |
| 4096 x 14336 | `Q8_0` | 850 / 946 (1.11) | 911 / 1,120 (1.23) | 1,167 / 1,228 (1.05) | 3,598 / 3,739 (1.04) | 11,059 / 11,258 (1.02) | 42,111 / 42,879 (1.02) |
| 4096 x 14336 | `Q4_K` | 457 / 471 (1.03) | 616 / 1,201 (1.95) | 1,171 / 1,216 (1.04) | 3,376 / 3,855 (1.14) | 16,218 / 10,680 (0.66) | 48,149 / 41,508 (0.86) |
| 4096 x 14336 | NVFP4 | 484 / 493 (1.02) | 782 / 1,347 (1.72) | 1,218 / 1,449 (1.19) | 2,157 / 2,281 (1.06) | 7,770 / 8,256 (1.06) | 29,828 / 30,960 (1.04) |
| 2560 x 9728 | bfloat16 | 638 / 676 (1.06) | 657 / 701 (1.07) | 778 / 849 (1.09) | 1,290 / 1,344 (1.04) | 4,106 / 4,263 (1.04) | 15,005 / 15,673 (1.04) |
| 2560 x 9728 | `Q8_0` | 363 / 368 (1.01) | 444 / 525 (1.18) | 555 / 604 (1.09) | 1,408 / 1,665 (1.18) | 4,981 / 5,164 (1.04) | 18,399 / 19,124 (1.04) |
| 2560 x 9728 | `Q4_K` | 197 / 214 (1.09) | 318 / 520 (1.63) | 572 / 553 (0.97) | 1,514 / 1,811 (1.20) | 5,572 / 5,030 (0.90) | 23,392 / 17,916 (0.77) |
| 2560 x 9728 | NVFP4 | 209 / 200 (0.96) | 304 / 447 (1.47) | 475 / 538 (1.13) | 935 / 1,055 (1.13) | 3,217 / 3,441 (1.07) | 12,521 / 13,063 (1.04) |
| 2560 x 768 | bfloat16 | 17.9 / 27.3 (1.53) | 25.2 / 42.8 (1.70) | 58.6 / 78.8 (1.34) | 137 / 175 (1.28) | 392 / 492 (1.26) | 1,446 / 1,744 (1.21) |
| 2560 x 768 | `Q8_0` | 16.2 / 25.4 (1.56) | 42.2 / 64.2 (1.52) | 58.2 / 73.2 (1.26) | 185 / 221 (1.19) | 474 / 634 (1.34) | 1,921 / 2,231 (1.16) |
| 2560 x 768 | `Q4_K` | 15.1 / 22.9 (1.52) | 34.0 / 74.1 (2.17) | 71.4 / 84.5 (1.18) | 198 / 227 (1.14) | 481 / 621 (1.29) | 2,070 / 2,294 (1.11) |
| 2560 x 768 | NVFP4 | 18.8 / 29.4 (1.56) | 38.5 / 63.3 (1.64) | 59.3 / 75.4 (1.27) | 127 / 164 (1.29) | 346 / 428 (1.24) | 1,237 / 1,538 (1.24) |

and on a **GeForce RTX 4070**:

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 771 / 791 (1.03) | 824 / 854 (1.04) | 1,228 / 1,286 (1.05) | 2,042 / 2,148 (1.05) | 5,844 / 7,011 (1.20) | 23,327 / 27,115 (1.16) |
| 4096 x 14336 | `Q8_0` | 424 / 428 (1.01) | 540 / 991 (1.84) | 950 / 1,017 (1.07) | 1,199 / 1,312 (1.09) | 4,292 / 4,406 (1.03) | 15,602 / 16,121 (1.03) |
| 4096 x 14336 | `Q4_K` | 232 / 240 (1.04) | 462 / 650 (1.41) | 628 / 670 (1.07) | 962 / 996 (1.04) | 3,746 / 3,596 (0.96) | 13,755 / 13,336 (0.97) |
| 4096 x 14336 | NVFP4 | 240 / 256 (1.07) | 583 / 824 (1.41) | 812 / 848 (1.04) | 1,253 / 1,428 (1.14) | 4,726 / 4,993 (1.06) | 18,437 / 19,392 (1.05) |
| 2560 x 9728 | bfloat16 | 328 / 347 (1.06) | 345 / 397 (1.15) | 587 / 674 (1.15) | 1,054 / 1,099 (1.04) | 2,589 / 3,450 (1.33) | 10,220 / 12,616 (1.23) |
| 2560 x 9728 | `Q8_0` | 182 / 197 (1.09) | 249 / 396 (1.59) | 358 / 410 (1.15) | 519 / 591 (1.14) | 1,432 / 1,594 (1.11) | 5,338 / 5,622 (1.05) |
| 2560 x 9728 | `Q4_K` | 105 / 120 (1.14) | 244 / 310 (1.27) | 397 / 339 (0.85) | 489 / 508 (1.04) | 1,668 / 1,587 (0.95) | 5,930 / 5,740 (0.97) |
| 2560 x 9728 | NVFP4 | 103 / 117 (1.13) | 285 / 443 (1.55) | 387 / 470 (1.22) | 604 / 694 (1.15) | 2,114 / 2,292 (1.08) | 8,140 / 8,658 (1.06) |
| 2560 x 768 | bfloat16 | 18.8 / 28.0 (1.49) | 30.6 / 55.4 (1.81) | 70.9 / 83.6 (1.18) | 115 / 145 (1.25) | 295 / 414 (1.40) | 998 / 1,354 (1.36) |
| 2560 x 768 | `Q8_0` | 19.4 / 27.2 (1.40) | 34.7 / 58.9 (1.70) | 34.9 / 58.8 (1.69) | 61.0 / 96.5 (1.58) | 162 / 261 (1.61) | 567 / 724 (1.28) |
| 2560 x 768 | `Q4_K` | 17.7 / 25.2 (1.42) | 32.7 / 57.2 (1.75) | 41.2 / 59.2 (1.44) | 66.8 / 94.1 (1.41) | 182 / 253 (1.39) | 634 / 735 (1.16) |
| 2560 x 768 | NVFP4 | 17.7 / 33.4 (1.89) | 43.4 / 68.9 (1.59) | 45.5 / 71.6 (1.57) | 77.7 / 112 (1.44) | 230 / 316 (1.37) | 793 / 977 (1.23) |

- **A shared expert is 1.4 to 1.9 times faster for one token**, 1.5 to 2.2 for four and 1.1 to 1.7 for batches.
- With one token a large block gains little, 0 to 14%: the time is that of reading the weights. NVFP4 at 2560 x 9728 on the Radeon takes 4% longer than the steps.
- **Large batches of `Q4_K` can lose by joining**: on the RTX 4070 they take 3 to 5% longer than the steps where they do, and 17% with 16 tokens at 2560 x 9728; on the Radeon 3 to 31%, and 52% at 4096 x 14336 with 256 tokens. The random bytes of these matrices have a mean far from zero, which gives many tokens few gates above zero, and
  some of their ordinary numbers are taken out as huge before `down` (see [What it costs](#ffn)). The steps are spared that here, because their product with `down` gets activations made beforehand. The rows of `Q8_0` and `Q4_K` were measured with this
  test for huge activations, those of bfloat16 and NVFP4 before it.
- With four tokens `Q8_0`, `Q4_K` and NVFP4 gain 1.2 to 2.0 times. Much of that is not from joining: the block still multiplies four tokens in float32, row by row, where the separate products already use matrix instructions, which want 16 at a time.
- How many rows a subgroup should take was found by trying, and the wrong number costs up to ten times: with eight rows and four tokens of `Q4_K` the Radeon's registers do not suffice, and one block took 6.7 ms and not 0.6.
- The RTX 4070 reads bfloat16 faster in vectors of 16 bytes than in words: 18.8 microseconds and not 30.2 for one token at 2560 x 768. The Radeon does not.
- **NVIDIA's cooperative matrices add up less exactly than float32 does, always to the same side.** Sums over 64 columns, as in `dense-matmul/vulkan-tr-infer`, were enough for every test there, but far in the tail of GELU, where an error
  of `g` counts many times, they led to 3.3e-6, more than the bound. Sums over 16 columns, or 32 with 33 to 64 tokens, bring at most 2.1e-6, and are up to 17% faster on that card.

Against tr-infer's own Vulkan kernels for one and four tokens (`q8.comp`, `iq_q8.comp`, `bf16_f32.comp`) in place of the products: bfloat16, where both compute the same (5e-7 apart), takes 1.01 to 1.9 times as long there. For `Q8_0` and `Q4_K` it
rounds activations to 8 bits and is off by 0.3 to 1.4%, once by 12% where a sum nearly cancels; it needs 0.99 to 1.7 times the block's time, except with four tokens of `Q4_K` in large blocks on the RTX 4070, where it is faster (0.75 and 0.78). For NVFP4 it needs 1.7 to 4.7 times
as long. Its kernels for larger batches were not compared.

Random cases on both GPUs, 400 with sizes, activations and gates of all kinds: those that missed the bound of `ffn` were 7 on the Radeon and 6 on the RTX 4070, all with acts 3 and 4, no norm and a small `limit`, as described under [Accuracy](#accuracy). One of
`ffn_bf16` missed on the Radeon: a sum lay 2.391e-7 of the sizes of its terms from the middle between two bfloat16, was rounded to the other side, and the test allows that up to 2^-22 = 2.384e-7.

### On a CPU: for batches with AMX

One core of a Xeon Max 9470, milliseconds, `cpu-fused` against the AVX-512 and AMX kernels of those primitives. Three placements of all buffers in memory, 4 rounds each.
The NVFP4 rows are from a second run, and those of 2560 x 9728 from a third: in the runs before, some rounds were up to three times slower, for block and steps alike,
probably because of other work on the machine. The other rows were measured once.

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 256 tokens |
|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 24.8 / 24.6 (0.99) | 27.5 / 27.0 (0.98) | 41.2 / 41.9 (1.02) | 194 / 281 (1.45) |
| 4096 x 14336 | `Q8_0` | 19.3 / 19.4 (1.00) | 31.9 / 31.9 (1.00) | 77.7 / 79.4 (1.02) | 695 / 819 (1.18) |
| 4096 x 14336 | `Q4_K` | 15.8 / 15.3 (0.97) | 27.8 / 26.0 (0.94) | 71.7 / 72.6 (1.01) | 717 / 768 (1.07) |
| 4096 x 14336 | NVFP4 | 15.8 / 15.7 (0.99) | 35.0 / 35.2 (1.01) | 43.8 / 52.4 (1.19) | 197 / 231 (1.17) |
| 2560 x 9728 | bfloat16 | 10.3 / 10.2 (1.00) | 11.9 / 11.6 (0.98) | 16.4 / 17.2 (1.05) | 81.7 / 105 (1.28) |
| 2560 x 9728 | `Q8_0` | 7.73 / 7.79 (1.01) | 10.6 / 10.6 (1.00) | 31.1 / 32.4 (1.04) | 312 / 293 (0.94) |
| 2560 x 9728 | `Q4_K` | 6.68 / 6.73 (1.01) | 9.86 / 9.85 (1.00) | 30.2 / 30.4 (1.01) | 305 / 291 (0.95) |
| 2560 x 9728 | NVFP4 | 6.30 / 6.27 (1.00) | 13.0 / 13.1 (1.00) | 16.4 / 18.7 (1.14) | 77.5 / 85.1 (1.10) |
| 2560 x 768 | bfloat16 | 0.43 / 0.44 (1.00) | 0.62 / 0.61 (0.98) | 2.17 / 2.42 (1.12) | 7.96 / 10.5 (1.31) |
| 2560 x 768 | `Q8_0` | 0.45 / 0.45 (1.00) | 0.72 / 0.72 (1.00) | 2.54 / 2.61 (1.03) | 24.9 / 24.2 (0.97) |
| 2560 x 768 | `Q4_K` | 0.52 / 0.52 (1.00) | 0.76 / 0.76 (1.00) | 2.39 / 2.28 (0.95) | 23.3 / 22.8 (0.98) |
| 2560 x 768 | NVFP4 | 0.44 / 0.44 (1.00) | 0.95 / 0.94 (0.99) | 1.36 / 1.38 (1.01) | 7.07 / 8.47 (1.20) |

- **For bfloat16 and NVFP4 batches the block is 1.1 to 1.5 times faster at 256 tokens**: the activations are turned into tiles once for both `gate` and `up`, and the result of the activation goes straight into tiles.
- **For one token or a few it does not pay**: the time is that of reading the weights, and with 4 tokens of bfloat16 the block is 2% slower, of `Q4_K` up to 6%.
- With `Q8_0` and `Q4_K` joining brings nothing dependable: most sizes are within 6% either way, and the 256-token rows scatter by about as much as they differ. Decoding the weights and the float32 products take nearly all the time, and joining saves neither.

For several threads, give each its own tokens of a batch; of a single token, each its own rows: `cpu-fused` has functions for that.
