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

### On an Apple GPU: yes, for one token by up to 2.7 times

M5 Ultra with 80 GPU cores, microseconds, `metal-fused` / the steps (quotient). The steps are plain kernels for norm, activation and addition and
the fastest `mul` of those primitives on Metal, for `Q8_0` and `Q4_K` the faster of `metal-strips` and `metal-tensor-ops`. All dispatches are in
one encoder with a barrier after each; the median of 5 rounds. SiLU, norm and residual, but 2560 x 640 and 2560 x 768 are shared experts, without the norm:

| `h` x `ffn` | Weights | 1 token | 4 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|
| 4096 x 14336 | bfloat16 | 327 / 334 (1.02) | 352 / 358 (1.01) | 480 / 506 (1.05) | 730 / 869 (1.19) | 2,125 / 2,814 (1.32) | 8,055 / 10,869 (1.35) |
| 4096 x 14336 | `Q8_0` | 167 / 185 (1.11) | 177 / 226 (1.28) | 318 / 320 (1.01) | 587 / 651 (1.11) | 2,032 / 2,249 (1.11) | 7,389 / 7,686 (1.04) |
| 4096 x 14336 | `Q4_K` | 89.1 / 122 (1.37) | 162 / 183 (1.13) | 266 / 430 (1.62) | 615 / 808 (1.31) | 2,158 / 2,315 (1.07) | 7,886 / 8,005 (1.02) |
| 4096 x 14336 | NVFP4 | 87.6 / 112 (1.28) | 139 / 381 (2.74) | 224 / 376 (1.68) | 523 / 1,159 (2.22) | 1,883 / 3,896 (2.07) | 6,832 / 14,179 (2.08) |
| 2560 x 9728 | bfloat16 | 128 / 138 (1.08) | 136 / 148 (1.09) | 210 / 225 (1.07) | 322 / 361 (1.12) | 898 / 1,333 (1.48) | 3,326 / 4,778 (1.44) |
| 2560 x 9728 | `Q8_0` | 44.2 / 56.8 (1.29) | 61.7 / 83.6 (1.35) | 153 / 171 (1.12) | 268 / 328 (1.22) | 871 / 994 (1.14) | 3,240 / 3,496 (1.08) |
| 2560 x 9728 | `Q4_K` | 40.0 / 61.2 (1.53) | 70.2 / 83.8 (1.19) | 129 / 186 (1.44) | 290 / 342 (1.18) | 964 / 1,012 (1.05) | 3,488 / 3,615 (1.04) |
| 2560 x 9728 | NVFP4 | 37.8 / 66.1 (1.75) | 72.9 / 227 (3.12) | 110 / 213 (1.93) | 245 / 537 (2.19) | 833 / 1,937 (2.32) | 3,004 / 6,222 (2.07) |
| 768 x 2560 | bfloat16 | 13.7 / 22.3 (1.63) | 18.8 / 28.7 (1.53) | 39.9 / 42.4 (1.06) | 48.9 / 78.4 (1.60) | 108 / 170 (1.58) | 318 / 446 (1.40) |
| 768 x 2560 | `Q8_0` | 10.2 / 20.7 (2.03) | 13.8 / 24.8 (1.80) | 40.5 / 78.5 (1.94) | 49.4 / 112 (2.26) | 114 / 159 (1.40) | 327 / 394 (1.21) |
| 768 x 2560 | `Q4_K` | 11.1 / 21.7 (1.95) | 14.8 / 25.1 (1.70) | 44.9 / 86.8 (1.93) | 53.9 / 119 (2.20) | 122 / 170 (1.39) | 374 / 409 (1.09) |
| 768 x 2560 | NVFP4 | 10.7 / 28.7 (2.68) | 14.0 / 72.7 (5.19) | 39.1 / 67.7 (1.73) | 47.8 / 103 (2.16) | 107 / 219 (2.05) | 307 / 611 (1.99) |
| 2560 x 640 | bfloat16 | 11.6 / 19.4 (1.67) | 18.9 / 25.9 (1.37) | 39.1 / 40.9 (1.05) | 46.3 / 76.3 (1.65) | 106 / 141 (1.33) | 290 / 379 (1.31) |
| 2560 x 640 | `Q8_0` | 9.4 / 17.3 (1.84) | 12.0 / 23.0 (1.92) | 40.1 / 75.5 (1.88) | 47.6 / 113 (2.38) | 116 / 149 (1.28) | 308 / 370 (1.20) |
| 2560 x 768 | `Q4_K` | 11.3 / 19.2 (1.70) | 14.1 / 25.1 (1.78) | 44.6 / 84.9 (1.90) | 56.2 / 121 (2.15) | 136 / 169 (1.24) | 375 / 430 (1.15) |
| 2560 x 640 | NVFP4 | 10.3 / 27.5 (2.67) | 11.9 / 72.5 (6.09) | 38.6 / 67.1 (1.74) | 45.2 / 100 (2.21) | 106 / 199 (1.87) | 289 / 595 (2.06) |

- **One token: 2 dispatches where the steps take 6** (shared expert: 5). In the small blocks, where dispatches and barriers cost as much as the arithmetic, this
  makes it 1.6 to 2.7 times faster. In the large ones part of the gain is that `x` is read once for two matrices, and part that the lanes share the weights in
  another way. **With bfloat16 there is hardly any**, 2 to 8%: reading the weights takes nearly all the time.
- **The norm need not wait for its sum of squares**: its factor comes after the products. That saves a dispatch, 1 to 3 microseconds at one token. But each group of rows then norms `x` again,
  and with large matrices and 3 to 7 tokens a dispatch before the products is faster after all, for `Q4_K` by up to 18%. The kernel chooses.
- **4 and 16 tokens: from nothing to 2 times**, more for NVFP4, whose kernel in `float-quant-matmul` goes over to tiles early. The least with
  4096 x 14336: 1% for bfloat16 with 4 tokens and for `Q8_0` with 16.
- **Batches: 1.0 to 2.4 times, but with large matrices little of it is from joining.** bfloat16 gains 1.3 to 1.6 times from 256 tokens on, because activations become two float16 numbers,
  which the M5 multiplies with bfloat16 weights, where `dense-matmul/metal-tensor-ops` makes three bfloat16 numbers. NVFP4 gains 2 times, because its weights are
  rearranged at load, which no Metal kernel of `float-quant-matmul` does. `Q8_0` and `Q4_K`, whose steps use such weights already, show what joining as such is worth:
  2 to 14% from 256 tokens on with large matrices, 1.1 to 1.4 times with small ones.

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
