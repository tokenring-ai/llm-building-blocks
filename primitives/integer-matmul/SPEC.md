# Matrix product with grouped integer weights

A weight matrix of integers of 2 to 8 bits, a scale for every group of columns of a row, multiplied by float32
activations: every linear layer of a model published in the formats of AWQ, GPTQ, compressed-tensors (`W4A16`, `W8A8`) or
MLX. All of them hold the same thing and pack it differently.

There is no paper for the formats. They are defined here by the code that writes and reads them, and the
reference was compared with that code ([below](#how-the-reference-was-checked)):

- [AutoAWQ](https://github.com/casper-hansen/AutoAWQ) at `88e4c76b` (`awq/utils/packing_utils.py`,
  `awq/modules/linear/gemm.py`: its `GEMM` version);
- [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) at `9f7d3707` (`auto_gptq/nn_modules/qlinear/qlinear_cuda.py`) and
  [GPTQModel](https://github.com/ModelCloud/GPTQModel) at `5fdd53ee` (`gptqmodel/nn_modules/qlinear`);
- [compressed-tensors](https://github.com/vllm-project/compressed-tensors) at `96e0b4dd`
  (`compressors/pack_quantized`, `quantization/lifecycle/forward_helpers.py`, `quantization/utils/helpers.py`);
- [MLX](https://github.com/ml-explore/mlx) at `3495c554` (`mx.quantize`, `mx.dequantize`).

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

`n` rows (outputs), `k` columns (inputs), `m` tokens. Nothing is changed in place. All arrays are row-major and without
padding.

| Tensor | Type and shape | |
|---|---|---|
| `W` | see below | the integers |
| `scales` | see below | the scales |
| `zeros` | see below | the zero points; only with `zeros` = 1, and never for `format` 4 |
| `biases` | as `scales` | `format` 4 only |
| `g_idx` | int32 `[k]` | the group of each column; only with `order` = 1 |
| `x` | float32 `[m][k]` | activations |
| `x_scale`, `x_zero` | float32 `[1]`, int8 `[1]` | `mul_a8` with static scales only |
| `y` | float32 `[m][n]` | the result |

| Parameter | |
|---|---|
| `m`, `n`, `k` | `k` is a multiple of 32 |
| `bits` | of a weight: 2, 3, 4, 5, 6 or 8 |
| `group` | columns that share a scale: a multiple of 32 that divides `k`; `k` itself for one scale a row |
| `format` | 0 to 4, below |
| `scale_type` | of `scales` and `biases`: 0 float16 and 1 bfloat16, both given as uint16 bits, 2 float32 |
| `zeros` | 1: zero points are stored; 0: they are not, and every one is the middle of the range. 1 for `format` 4 |
| `order` | 1: `g_idx` is given; `format` 1 only |
| `act` | `mul_a8` only |

(`spread`, `peak`, `gain` and `ties` only shape the test data.)

## Weights

With `g = k / group` and column `j` in group `G = j / group` (or `G = g_idx[j]`):

```
w[r][j] = s[r][G] * (q[r][j] - z[r][G])          formats 0 to 3
w[r][j] = s[r][G] * q[r][j] + b[r][G]            format 4
```

`q` is unsigned, `0` to `2^bits - 1`, but for `format` 3. Where `q`, `s`, `z` and `b` lie:

| `format` | | `bits` | `W` | `scales` | `zeros` |
|---|---|---|---|---|---|
| 0 | AWQ | 4 | int32 `[k][n / 8]`, AWQ's nibble order | `[g][n]` | int32 `[g][n / 8]`, AWQ's nibble order, holds `z` |
| 1 | GPTQ | 2, 3, 4, 8 | int32 `[k * bits / 32][n]`, dense along `k` | `[g][n]` | int32 `[g][n * bits / 32]`, dense along `n`, holds `z - 1` |
| 2 | compressed-tensors, `pack-quantized` | 2 to 6, 8 | int32 `[n][k * bits / 32]`, dense along `k` | `[n][g]` | int32 `[ceil(n * bits / 32)][g]`, dense along `n`, holds `z` |
| 3 | compressed-tensors, `int-quantized` | 8 | int8 `[n][k]`: `q` is signed | `[n][g]` | int8 `[n][g]`, holds `z` |
| 4 | MLX | 2 to 6, 8 | uint32 `[n][k * bits / 32]`, given as int32; dense along `k` | `[n][g]` | (`biases` `[n][g]`) |

Where `zeros` = 0, `z` is `2^(bits - 1)`, and 0 for `format` 3.

**Dense** along an index `i`: code `i` occupies the bits `i * bits` to `i * bits + bits - 1`, counted from the lowest bit of
word 0; a code of 3, 5 or 6 bits may begin in one word and end in the next. Note which index it is and how the words of
one line lie: GPTQ's word `w` of row `r` is `W[w][r]`, and it packs its zero points along the *outputs*, as
compressed-tensors does. (Seen as bytes, little-endian, code `i` of 4 bits is in byte `i / 2`, the even one in the low half.)

**AWQ's nibble order**: both `W` and `zeros` are packed along the *outputs*, eight a word, and nibble `i` from the lowest is
output `8 * word + [0, 2, 4, 6, 1, 3, 5, 7][i]`.

**Sizes**: `n` is a multiple of 8 for `format` 0. For `format` 1, `n * bits` is a multiple of 32 (so `n` of `32 / bits`, or of 32
for 3 bits). Otherwise `n` may be anything.

**GPTQ's zero points** are stored one too small, so `z` goes from 1 to `2^bits`: `z = stored + 1`, not cut to `bits` bits. (Checkpoints of
GPTQModel's second version store `z` itself; add nothing there, or subtract one before calling this.)

**`g_idx`** comes from GPTQ's `desc_act`: columns were quantized in another order, and a group's columns lie anywhere. Every
group has exactly `group` columns.

### What the tensors are called

| `format` | `W` | `scales` | `zeros` | |
|---|---|---|---|---|
| 0 | `qweight` | `scales` | `qzeros` | |
| 1 | `qweight` | `scales` | `qzeros` | `g_idx` |
| 2 | `weight_packed` | `weight_scale` | `weight_zero_point` | `weight_shape` is `[n, k]`; `q` and `z` are its int8 values plus `2^(bits - 1)` |
| 3 | `weight` | `weight_scale` | `weight_zero_point` | static activations: `input_scale`, `input_zero_point` |
| 4 | `weight` | `scales` | | `biases` |

### Limits

Scales and biases are finite. `scales` may be zero or, for `format` 4, negative.

## Operations

Each implementation has some of them. `mul` is the product; **every other one is a different operation that rounds
the activations or the weights first**, defined here to the last bit of every integer, because that is what the fast
kernels of inference engines compute.

### `mul`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

An implementation computes with about float32 precision and may order the sums as it likes. It may split a number into
several of a smaller format as long as together they hold float32's digits.

Two float16 relative to the largest of 32 or 64 activations do not, if that one is many orders larger than the others and meets
only weights that are zero: then the others' digits are all that counts. `rocm-wmma` and `vulkan-tr-infer` therefore take out those more than 2^20
times as large as most of their group, and add their products in float32, as long as no more than 4 of 32 numbers (8 of 64 on ROCm) reach a 32nd of the largest.
More than that stay, and can take the others' digits; without the limit a batch in which half of the activations are nearly nothing took up to 32 times as long.
Where nine of ten are, the ordinary ones still look huge: the results are right, but took up to 27 times as long with `rocm-wmma` and 13 times with `vulkan-tr-infer`. Of 400 random cases on Vulkan two missed the bound for the limit, by far:
five huge activations in one group of 32. With raw biases (MLX) codes and bias are multiplied apart, and a huge
activation's two products do not cancel where its weight is zero. So the code nearest to zero, `rint(-bias / scale)`, is taken off all codes first: then both
terms are zero there.

### `mul_q8x1`, `mul_q8x2`, `mul_q8x2_own`, `mul_q8x1_offset`

The activations rounded to one or two 8-bit digits, by 32 columns. With `order` = 1 the columns are first sorted by their
group, those of a group staying in their order, and each 32 of that sequence are one block. For each token and block:

```
a  = max |x[j]|
s1 = a / 127
u  = 127 / a                         0 where a is 0
q1 = round(x[j] * u)                 halves to even, then held to -127 .. 127
r  = x[j] - q1 * s1                  one rounding: a fused multiply-add
```

and then a second digit in one of two ways. With the first digit's scale:

```
q2 = round(r * (256 * u))            halves to even, then held to -128 .. 127
```

or with a scale of its own:

```
a' = max |r|     s2 = a' / 127     u' = 127 / a'  (0 where a' is 0)
p2 = round(r * u')                   halves to even, then held to -127 .. 127
```

Everything here is float32, each operation rounded once, so that every implementation gets the same integers. The products:

```
mul_q8x1:         y[t][r] = sum over j of w[r][j] * s1 * q1[j]
mul_q8x2:         y[t][r] = sum over j of w[r][j] * s1 * (q1[j] + q2[j] / 256)
mul_q8x2_own:     y[t][r] = sum over j of w[r][j] * (s1 * q1[j] + s2 * p2[j])
mul_q8x1_offset:  y[t][r] = sum over j of w[r][j] * s1 * q1[j] + o[r][j] * s1 * q2[j] / 256
```

`mul_q8x1_offset` is the operation of a kernel that multiplies the integers by the first digit only, but the offset
of each group by the sum of both, which costs nothing. `o` is what its weight has beside the scaled integer:

```
o[r][j] = s * (c - z)     formats 0 to 3
o[r][j] = s * c + b       format 4
```

with `c` = 128 for 8 bits, but 0 for `format` 3 (the kernel's integers are signed: `q - 128`), and `c` = 0 for fewer bits.

`x` is finite, and a block's largest value zero or between 1e-30 and 1e36.

### `mul_f16`

The product of weights and activations rounded to float16, which is what a GPU's float16 tensor cores multiply:

```
W' = f16(f32(w))                     w exact, rounded to float32, then to float16

p  = the integer with 2^13 <= 2^-p * max |x[t][j]| < 2^14, over all k columns of the token
X' = f16(2^-p * x[t][j])

y[t][r] = 2^p * sum over j of W' * X'
```

`f16` and `f32` round to the nearest number, halves to even, subnormals included. A token of zeros gives zeros. With scales of
16 bits, `f32` changes nothing in formats 0 to 3. In `format` 4 it does only where a scale is so much smaller than its bias that
their sum needs more than 24 bits; an implementation may then round once, to float16.

Every `W'` must be finite (`|w|` below 65504), and the largest activation zero or between 1e-30 and 3e38. A bias in bfloat16 is
zero or at least 2^-14 in magnitude.

### `mul_a8`

The product with the activations rounded as **compressed-tensors** rounds them for a `W8A8` checkpoint, whose configuration has
`input_activations` of 8 bits. Only for `format` 3 with one scale a row (`group` = `k`) and `zeros` = 0. The parameter `act`:

| `act` | | `s`, `z` for a token |
|---|---|---|
| 0 | dynamic, symmetric (llm-compressor's `W8A8` preset) | `s = max(-low, high) / 127.5`, `z = 0` |
| 1 | dynamic, asymmetric | `s = (high - low) / 255`, `z = round(clip(-128 - low / s))` |
| 2 | static, symmetric | `s = x_scale`, `z = 0` |
| 3 | static, asymmetric | `s = x_scale`, `z = x_zero` |

```
low = min(0, min x[t][j])     high = max(0, max x[t][j])     over the token's k columns
p[j] = round(clip(x[t][j] / s + z))
y[t][r] = sum over j of w[r][j] * s * (p[j] - z)
```

`clip(v)` is `min(max(v, -128), 127)`, `round` takes halves to even. Each division, sum and difference up to `p` is float32,
rounded once, in the order written. (The symmetric scale divides by 127.5 and not 127, so the largest activation becomes 127 when it is
positive and -128 when it is negative.) A token of zeros gives zeros. `x` is finite, and the largest value of a token zero or between 1e-30 and
1e36; `x_scale` is a positive normal number.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error. The bounds and where they come from
are in [`cases.py`](cases.py). The measure is of the whole row: it does not show an error in a small output beside large ones.

What the rounded operations lose against `mul`, for 4096 columns of normally distributed activations and weights; the second
number of each pair is with one column 100 times larger than the others:

| Weights | `mul_q8x1` | `mul_q8x1_offset` | `mul_q8x2` | `mul_q8x2_own` | `mul_f16` | `mul_a8` (`act` 0) |
|---|---|---|---|---|---|---|
| 4 bits, `group` 32, no zero points stored | 5e-3, 1e-2 | 1.2e-2, 1.7e-2 | 2e-5, 4e-5 | 2e-5, 4e-5 | 2e-4, 2e-4 | |
| 4 bits, `group` 64, MLX | 5e-3, 9e-3 | 9e-3, 1.6e-2 | 2e-5, 4e-5 | 2e-5, 3e-5 | 3e-4, 3e-4 | |
| 8 bits, a scale a row | 5e-3, 9e-3 | 5e-3, 9e-3 | 2e-5, 4e-5 | 2e-5, 4e-5 | 3e-4, 3e-4 | 9e-3, 9e-2 |

So the second digit in the offsets does not help: where there is an offset, `mul_q8x1_offset` is about twice as far from the product as
`mul_q8x1`, because the rounding error of an activation is then multiplied by the unsigned code and not by the weight.

## Speed

**The implementations do not read the tensors above but strips**, the same integers, scales and zero points in another order and of
the same size, which their `pack` writes once when a model is loaded (`strips.h` in each). The benchmarks time the product from
packed strips. Packing 4096 x 4096 weights takes one CPU core 25 to 130 ms; that code is written to be read.

The recorded times are for one matrix multiplied again and again. The largest one here has 28 MB and fits in the last-level cache
of the hardware measured, so **these are times for a matrix in cache**. A model walks through all of its matrices for every
token; there, a call with one token or a few takes as long as reading the matrix from memory, if that is more.

**On NVIDIA Thor**, `cuda-tcgen05` computes `mul_f16` with that GPU's own tensor core instructions, from the strips of `cuda-tr-infer`.
Microseconds for 4096 x 4096, both timed in turn in one session:

| Weights | Tokens | `cuda-tcgen05` | `cuda-tr-infer` |
|---|---|---|---|
| 4 bits, `group` 32, bfloat16 scales | 1 | 82 | 124 |
| | 16 | 83 | 127 |
| | 256 | 137 | 438 |
| | 2048 | 1043 | 2983 |
| 8 bits, a float32 scale a row | 1 | 82 | 102 |
| | 16 | 83 | 106 |
| | 256 | 160 | 384 |
| | 2048 | 1096 | 2578 |
| 4 bits, `group` 64, MLX | 1 | 69 | 127 |
| | 16 | 70 | 131 |
| | 256 | 131 | 453 |
| | 2048 | 1009 | 3118 |

It was the faster of the two at every size tried, down to 64 x 256 weights. It has no other operation.

Tensor cores of that generation cut off digits towards zero where they add up, so one sum over thousands of columns drifts. `cuda-tcgen05`
starts a new one every 256 columns. That leaves no room for tiles of 512 tokens, which would be faster from 512 tokens on.

## How the reference was checked

Against code its author did not write, on the CPU, in float64 unless said otherwise, for every layout of the test cases up to 1200
columns:

- `format` 0: the weights equal AutoAWQ's `dequantize_gemm`, to the bit.
- `format` 1: they equal AutoGPTQ's formula for 2, 4 and 8 bits (`qlinear_cuda.py`), written out in PyTorch, with and without `g_idx`; for 3 bits,
  AutoGPTQ's own packing loop turns the codes back into the same words. No model was loaded with AutoGPTQ or GPTQModel.
- `format` 2 and 3: they equal compressed-tensors 0.21.0's `unpack_from_int32` and `dequantize`.
- `format` 4: they equal MLX 0.33.0's `mx.dequantize`, which is float32, to 1e-6.
- `mul_a8`: the rounded activations equal those of compressed-tensors' `fake_quantize`, in float32, to the bit.

The other rounded operations are kernels' own definitions; no independent implementation of them exists to compare with. The two
implementations, which follow this file, agree with the reference.
