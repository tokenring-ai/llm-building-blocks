# Matrix product with NVFP4, FP8, MXFP4 or MXFP8 weights

A weight matrix of 4-bit or 8-bit floating-point numbers, as public checkpoints store it, multiplied
by float32 activations: every linear layer of a model that is published as "NVFP4", "FP8", "MXFP4"
(gpt-oss, for one) or "MXFP8". Other operations first round the activations to a small format: to the
weights' kind of number, which is what most of these checkpoints were calibrated for, or to 8-bit integers.

There is no paper. The formats are defined here by what writes and reads them, and were checked
against the tensors of published checkpoints:

- [compressed-tensors](https://github.com/vllm-project/compressed-tensors) at `c5128863`
  (`compressors/nvfp4/helpers.py`, `quantization/lifecycle/forward_helpers.py`,
  `quantization/utils/helpers.py`, `quantization/quant_scheme.py`), the format of llm-compressor;
- [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer) at `ccc70515`
  (`modelopt/torch/quantization/qtensor/nvfp4_tensor.py`, `fp8_tensor.py`);
- [`DeepSeek-V3`](https://huggingface.co/deepseek-ai/DeepSeek-V3)'s own FP8 format, which Qwen's FP8
  checkpoints share;
- for MXFP4 and MXFP8 the [OCP Microscaling Formats specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
  1.0, which defines the numbers but not their order in memory; compressed-tensors, same commit
  (`compressors/mxfp4/base.py`, `mxfp8/base.py`, `mx_utils.py`, `quantization/utils/mxfp_utils.py`); and
  [transformers](https://github.com/huggingface/transformers) at `00e4be20` (`integrations/mxfp4.py`), which reads gpt-oss.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Numbers

**E2M1** ("FP4"), 4 bits: sign (8), exponent, mantissa. Codes 0 to 7 are
`0, 0.5, 1, 1.5, 2, 3, 4, 6`, codes 8 to 15 the same with a minus sign. No NaN, no infinity.

**E4M3** ("FP8", PyTorch's `float8_e4m3fn`), 8 bits: sign (128), 4 bits of exponent `E`, 3 bits of
mantissa `M`.

```
E = 0:  M * 2^-9                    subnormal numbers, and zero
E > 0:  (8 + M) * 2^(E - 10)        up to 448, code 0x7e
0x7f, 0xff: NaN                     there is no infinity
```

**E8M0**, the scale of the MX formats, 8 bits, no sign: byte `b` is `2^(b - 127)`, from `2^-127` (0, a subnormal number
in float32) to `2^127` (254). 255 is NaN. There is no zero.

## Shapes

`n` rows (outputs), `k` columns (inputs), `m` tokens. Everything is row-major and without padding;
nothing is changed in place.

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n][k / 2]` for NVFP4 and MXFP4, else `[n][k]` | the codes |
| `scale` | see below | the weights' scales |
| `global_scale` | float32 `[1]` | NVFP4 only |
| `x` | float32 `[m][k]` | activations |
| `x_scale` | float32 `[1]` | `mul_quant` only, and only for `format` 0 and 1: the activations' static scale |
| `y` | float32 `[m][n]` | the result |

Parameters: `m`, `n`, `k` and `format`:

| `format` | | `scale` | Weight |
|---|---|---|---|
| 0 | NVFP4 | uint8 `[n][k / 16]`, E4M3 codes | `w[r][j] = e2m1(q) * e4m3(scale[r][j / 16]) / global_scale` |
| 1 | FP8, a scale for the matrix | float32 `[1]` | `w[r][j] = e4m3(W[r][j]) * scale[0]` |
| 2 | FP8, a scale a row | float32 `[n]` | `w[r][j] = e4m3(W[r][j]) * scale[r]` |
| 3 | FP8, a scale for 128 x 128 | float32 `[ceil(n / 128)][ceil(k / 128)]` | `w[r][j] = e4m3(W[r][j]) * scale[r / 128][j / 128]` |
| 4 | MXFP4 | uint8 `[n][k / 32]`, E8M0 bytes | `w[r][j] = e2m1(q) * e8m0(scale[r][j / 32])` |
| 5 | MXFP8 | uint8 `[n][k / 32]`, E8M0 bytes | `w[r][j] = e4m3(W[r][j]) * e8m0(scale[r][j / 32])` |

(Divisions of indices round down. The parameters `spread`, `peak`, `gain`, `nan`, `ties` and
`real` only shape the test data.)

**NVFP4:** `k` is a multiple of 16. Byte `W[r][i]` holds column `2 i` in its **low** nibble and column
`2 i + 1` in its high one. The global scale **divides**. It is a large number: a quantizer makes it
`448 * 6 / max|w|`.

**FP8:** the scale **multiplies**, also where the checkpoint calls it `weight_scale_inv`. `n` and `k`
may be anything; for `format` 3 the last blocks are then smaller.

**MXFP4, MXFP8:** `k` is a multiple of 32, and not always one of 128: gpt-oss has 2880 columns. MXFP4 has its two
columns in a byte as NVFP4 has them, the first in the **low** nibble. There is no global scale. (GGUF's `MXFP4`
type holds the same numbers in another order and is not read here: 17 bytes for 32 columns, first the scale byte, then 16
bytes whose low nibbles are columns 0 to 15 and whose high nibbles are columns 16 to 31.)

### What the tensors are called

| `format` | | `W` | `scale` | `global_scale` | `x_scale` |
|---|---|---|---|---|---|
| 0 | compressed-tensors (`nvfp4-pack-quantized`) | `weight_packed` | `weight_scale` | `weight_global_scale` | `input_global_scale` |
| 0 | ModelOpt (`NVFP4`) | `weight` | `weight_scale` | **1 /** `weight_scale_2` | **1 /** `input_scale` |
| 1 | both (`FP8`) | `weight` | `weight_scale` | | `input_scale` |
| 2 | compressed-tensors (`FP8_DYNAMIC`) | `weight` | `weight_scale`, `[n][1]` | | |
| 3 | DeepSeek, Qwen (`weight_block_size` 128 x 128) | `weight` | `weight_scale_inv` | | |
| 3 | compressed-tensors (`FP8_BLOCK`), ModelOpt (`FP8_PB_WO`, `[.][1][.][1]`) | `weight` | `weight_scale` | | |

| 4 | gpt-oss | `weight_blocks`, `[n][k / 32][16]` | `weight_scales` | | |
| 4 | compressed-tensors (`mxfp4-pack-quantized`) | `weight_packed` | `weight_scale` | | |
| 5 | compressed-tensors (`mxfp8-quantized`) | `weight` | `weight_scale` | | |

gpt-oss' tensors have one dimension more in front, the experts. ModelOpt's second scales multiply, compressed-tensors' global scales divide. Taking the float32
reciprocal is what compressed-tensors' converter does (`converters/modelopt.py`). Scales stored as
bfloat16 are widened; that is exact.

### Special values

| | |
|---|---|
| A NaN code in `W`, or a NaN scale (0x7f) of an NVFP4 group | `y[t][r]` is NaN for every token `t` and that row `r`, even where the activation is zero. No other output is touched |
| Byte 255 in the `scale` of an MX format | the same, also where all 32 codes are zero |
| Every other byte there | is used at its value, 0 (`2^-127`) included. The weights and results are finite in float32 |
| A zero scale | those weights are zero |
| Subnormal codes and scales | are used at their value |
| The top bit of an NVFP4 scale | is never set by a writer. The result for one that has it is not defined |
| `global_scale`, `x_scale` | positive, finite, and their reciprocal is a normal float32 |
| FP8 scales, `x` | finite |

## Operations

### `mul`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are. An implementation computes with about float32 precision and may
order the sums as it likes. It may split an activation into several numbers of a smaller format as
long as together they hold float32's digits.

Two float16 relative to the largest of a group of activations do not, if that one is many orders larger than the others and
meets only weights that are zero: then the others' digits are all that counts. `rocm-wmma` and `vulkan-cooperative` therefore
take out those more than 2^20 times as large as most of their group, and add their products in float32, as long as no more than 4 of 32 numbers (8 of 64 or 128)
reach a 32nd of the largest. More than that stay, and can take the others' digits; without the limit a batch in which half of the activations are nearly nothing took up to 640 times as long. Where nine of ten are, the ordinary ones still look huge:
the results are right, but took up to 437 times as long (256 tokens of 4096 x 4096 with `vulkan-cooperative` on the Radeon 8060S), and up to 16 times with `rocm-wmma`. The tests have cases for
this.

### `mul_quant`

The same product with the activations first rounded, as the checkpoint's scheme says. This is
**another operation**, not a faster way to compute `mul`: on the random test data it changes the
result of the median token by 9% for NVFP4 and by 2% for FP8. Use it for checkpoints whose
configuration has `input_activations`, or where that loss is known to be acceptable.

```
y[t][r] = sum over j of w[r][j] * s * p[t][j]
```

`s` is a scale and `p[t][j]` an E2M1 or E4M3 number. They are float32 arithmetic by definition: the
operations below are done in this order, each rounded to float32, so that every implementation gets
the same codes. `clip(v, a)` is `min(max(v, -a), a)`; `E4M3(v)` and `E2M1(v)` are the nearest number of the
format, **halves to the one with the even mantissa** (E2M1: 0.25 -> 0, 0.75 -> 1, 1.25 -> 1, 1.75 -> 2,
2.5 -> 2, 3.5 -> 4, 5 -> 4), subnormal ones included.

**`format` 0**, for each token and 16 columns, a dynamic scale under the static `x_scale`:

```
a = max |x[t][j]|
s = E4M3(clip(a / 6 * x_scale, 448)) / x_scale
p[t][j] = E2M1(clip(x[t][j] / s, 6))
```

**`format` 1**, static:

```
s = x_scale
p[t][j] = E4M3(clip(x[t][j] / s, 448))
```

**`format` 2**, for each token, and **`format` 3**, for each token and 128 columns (the last group may be
smaller), dynamic:

```
s = max |x[t][j]| / 448
p[t][j] = E4M3(clip(x[t][j] / s, 448))
```

Where `s` is zero, `p` is zero. (compressed-tensors puts a small number in place of a zero scale. The
codes are then zero as well.)

Not defined for `format` 4 and 5; see `mul_mxfp8`.

This is the arithmetic of **compressed-tensors**' forward pass (`fake_quantize` with the presets
`NVFP4`, `FP8`, `FP8_DYNAMIC` and `FP8_BLOCK`), which its checkpoints are calibrated with. For
`FP8_BLOCK` it refuses a `k` that is no multiple of 128; the smaller last group is this file's addition.
Others round a little differently:

- **vLLM**'s CUDA kernels (at `1962218a`: `csrc/quantization/fp4/nvfp4_utils.cuh`,
  `csrc/quantization/w8a8/fp8/common.cuh`) multiply by a reciprocal where the formulas divide. For NVFP4
  the reciprocals are the hardware's approximate ones: `s' = E4M3(x_scale * (a * rcp(6)))`, and `x` is
  multiplied by `rcp(s' * rcp(x_scale))`. A code differs now and then, where a quotient is next to a tie.
- **ModelOpt** computes `a / (6 * input_scale)` with its multiplying scale, and multiplies `x` by the
  correctly rounded reciprocal of `s`.

### `mul_mxfp8`

For `format` 4 and 5: the product with the activations rounded to MXFP8, by 32 columns, which is what the tensor cores of
NVIDIA's Blackwell GPUs multiply MX weights with. **It rounds**: on the test data the result of the median token changes by 2.5%.
For each token and group of 32 columns:

```
a = max |x[t][j]|
e = the smallest integer with a <= 448 * 2^e
p[t][j] = E4M3(x[t][j] / 2^e)        halves to the even mantissa, as above
y[t][r] = sum over j of w[r][j] * 2^e * p[t][j]
```

All of it is exact but for `E4M3`. `x / 2^e` is at most 448, so nothing is cut off. Where `e` is below -126, or `a` is zero, the
group's `p` are zero: the scale byte is `e + 127`, and byte 0 stands for a group of zeros. (So `a <= 448 * 2^-127`, about 2.6e-36,
rounds to zero.)

compressed-tensors' preset `MXFP8` rounds activations the same way, but for one case: where `a` is exactly `448 * 2^e` it takes twice
the scale, which only changes elements that become subnormal. Its preset `MXFP4` rounds the activations to MXFP4 instead;
that is not here. (The OCP specification suggests another scale, the largest power of two not above `a`, divided by 256,
and lets larger values be cut off; it leaves the choice open.) vLLM's and FlashInfer's CUDA kernels take the rule above with
an approximate reciprocal of 448.

### `mul_mxfp8x2`

For `format` 4 and 5: the activations as the sum of two MXFP8 numbers. The first is that of `mul_mxfp8`; the second rounds, by the same rule,
what the first left over, with a scale of its own for each token and group of 32 columns:

```
P1[t][j] = 2^e1 * p1[t][j]           x rounded to MXFP8, as in mul_mxfp8
P2[t][j] = 2^e2 * p2[t][j]           x - P1 rounded to MXFP8
y[t][r] = sum over j of w[r][j] * (P1[t][j] + P2[t][j])
```

`x - P1` is exact in float32. **It still rounds**, and is not `mul`: on the test data the result of the median token changes by 5e-4,
that of the worst of 10,498 tokens by 2e-3, against 2.4e-2 and 7e-2 with one number. That is because a scale serves 32 columns: a small activation
beside a large one keeps fewer than the eight digits the two numbers have at best. It is for hardware that multiplies FP8 but not float32, where one number is not enough.

### `mul_q8x1`, `mul_q8x2_own`

For `format` 4: the activations rounded to one or two 8-bit integers, **by 256 columns** (the last block may be
smaller: 32 to 256), for the integer tiles of CPUs. MXFP4's weights are integers times a power of two, so one integer sum can run over
several groups. On the test data the median token changes by 2% with one digit and by 1e-4 with two. For each token and block:

```
a  = max |x[j]|
s1 = a / 127
u  = 127 / a                         0 where a is 0
q1 = round(x[j] * u)                 halves to even, then held to -127 .. 127
r  = x[j] - q1 * s1                  one rounding: a fused multiply-add

a' = max |r|     s2 = a' / 127     u' = 127 / a'  (0 where a' is 0)
p2 = round(r * u')                   halves to even, then held to -127 .. 127

mul_q8x1:      y[t][r] = sum over j of w[r][j] * s1 * q1[j]
mul_q8x2_own:  y[t][r] = sum over j of w[r][j] * (s1 * q1[j] + s2 * p2[j])
```

Everything up to `s2` and `p2` is float32, each operation rounded once, so that every implementation gets the same integers. A
block's `a` is zero or between 1e-30 and 1e36. ([`integer-matmul`](../integer-matmul/SPEC.md) has operations of the same names with blocks of
32 columns.)

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error over the outputs
that are numbers; the NaN must be exactly where the reference has them. The bounds and where they come
from are in [`cases.py`](cases.py). The measure is of the whole row: it does not show an error in a
small output beside large ones.

## How the MX formats were checked

[`reference.py`](reference.py) was compared with code its author did not write:

- `format` 4: the weights equal those of transformers' `_convert_moe_packed_tensors` and of compressed-tensors' decompressor, to the bit,
  for random codes and scale bytes with 2880 columns. Those of a published checkpoint (`olka-fi/Qwen3.5-4B-MXFP4`, one matrix) are within 13% of the
  original model's weights (relative L2, what 4 bits leave), but 139% away with the two nibbles of a byte exchanged.
- `format` 5: they equal compressed-tensors' decompressor, which computes in bfloat16, except where a weight below `2^-126` is not a
  bfloat16 number.
- `mul_mxfp8`: the rounded activations equal compressed-tensors' `fake_quantize` with the preset `MXFP8`, to the bit, for random
  values and ties, and differ in the one case above.
- `mul_mxfp8x2`: that the sum of the two numbers is what the text says was checked with PyTorch's own conversion to `float8_e4m3fn`, to the bit, for random
  values, ties of either number and small ones. The operation is a kernel's own definition; no library has it to compare with.
- `mul_q8x1` and `mul_q8x2_own` are a kernel's own definitions. No independent implementation of them exists to compare with.

Neither of the two libraries treats scale byte 255 as NaN (they read `2^128`); that follows the OCP specification.

## Speed

**Huge activations.** `cuda-tensor-core` holds the activations relative to the largest of 128 columns. Where that one meets only weights that are zero, the digits
of the others are all that counts, and too few were left. So while more than half of the 128 that are not zero are less than 2^-20 of the largest, and no
more than 8 of them reach a 32nd of it, it is taken out and multiplied apart, in float32. Looking takes 2% of the time with 256 tokens and up to 9% with 16. More than 8 huge ones in
one group stay in the digits, and if they all meet zeros, `y` is less accurate. Where nine of ten activations are nearly nothing but not zero, the ordinary ones look
like huge ones among them: the results are right, but took up to 13 times as long.

The recorded times are for one matrix multiplied again and again. The largest one here has 28 MB,
which fits in the last-level cache of the hardware measured (128 MB on the RTX PRO 6000), so **these
are times for a matrix in cache**. A model walks through all of its matrices for every token; there,
a call with one token or a few takes as long as reading the matrix from memory, if that is more.

On one thread, `cpu-avx512` is the faster one for a few tokens, `cpu-amx` for more: from 4 to 8 on.

On NVIDIA Thor (`cuda-tcgen05`), MXFP4 and MXFP8 weights of 4096 x 4096 take 1.1 to 1.4 times as long as NVFP4's `mul_quant` with one number for each
activation, and 1.7 to 1.9 times with two.

`cpu-tr-infer` and `cuda-tr-infer` have the MX formats. Except for `cpu-tr-infer` with MXFP8, they do not read the
checkpoint's bytes but strips of 16 rows, which their `pack` writes once at load, on the CPU; that is not part of the
times. `cuda-tcgen05` reads the checkpoint's bytes, only packed anew. The products with rounded activations (`mul_mxfp8` on CUDA, `mul_q8x1` and `mul_q8x2_own` on the CPU) are there
for their speed with batches.
