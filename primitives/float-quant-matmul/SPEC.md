# Matrix product with NVFP4 or FP8 weights

A weight matrix of 4-bit or 8-bit floating-point numbers, as public checkpoints store it, multiplied
by float32 activations: every linear layer of a model that is published as "NVFP4" or "FP8". A second
operation first rounds the activations to the same kind of number, which is what most of these
checkpoints were calibrated for.

There is no paper. The formats are defined here by what writes and reads them, and were checked
against the tensors of published checkpoints:

- [compressed-tensors](https://github.com/vllm-project/compressed-tensors) at `c5128863`
  (`compressors/nvfp4/helpers.py`, `quantization/lifecycle/forward_helpers.py`,
  `quantization/utils/helpers.py`, `quantization/quant_scheme.py`), the format of llm-compressor;
- [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer) at `ccc70515`
  (`modelopt/torch/quantization/qtensor/nvfp4_tensor.py`, `fp8_tensor.py`);
- [`DeepSeek-V3`](https://huggingface.co/deepseek-ai/DeepSeek-V3)'s own FP8 format, which Qwen's FP8
  checkpoints share.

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

## Shapes

`n` rows (outputs), `k` columns (inputs), `m` tokens. Everything is row-major and without padding;
nothing is changed in place.

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n][k / 2]` for NVFP4, else `[n][k]` | the codes |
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

(Divisions of indices round down. The parameters `spread`, `peak`, `gain`, `nan` and `ties` only shape
the test data.)

**NVFP4:** `k` is a multiple of 16. Byte `W[r][i]` holds column `2 i` in its **low** nibble and column
`2 i + 1` in its high one. The global scale **divides**. It is a large number: a quantizer makes it
`448 * 6 / max|w|`.

**FP8:** the scale **multiplies**, also where the checkpoint calls it `weight_scale_inv`. `n` and `k`
may be anything; for `format` 3 the last blocks are then smaller.

### What the tensors are called

| `format` | | `W` | `scale` | `global_scale` | `x_scale` |
|---|---|---|---|---|---|
| 0 | compressed-tensors (`nvfp4-pack-quantized`) | `weight_packed` | `weight_scale` | `weight_global_scale` | `input_global_scale` |
| 0 | ModelOpt (`NVFP4`) | `weight` | `weight_scale` | **1 /** `weight_scale_2` | **1 /** `input_scale` |
| 1 | both (`FP8`) | `weight` | `weight_scale` | | `input_scale` |
| 2 | compressed-tensors (`FP8_DYNAMIC`) | `weight` | `weight_scale`, `[n][1]` | | |
| 3 | DeepSeek, Qwen (`weight_block_size` 128 x 128) | `weight` | `weight_scale_inv` | | |
| 3 | compressed-tensors (`FP8_BLOCK`), ModelOpt (`FP8_PB_WO`, `[.][1][.][1]`) | `weight` | `weight_scale` | | |

ModelOpt's second scales multiply, compressed-tensors' global scales divide. Taking the float32
reciprocal is what compressed-tensors' converter does (`converters/modelopt.py`). Scales stored as
bfloat16 are widened; that is exact.

### Special values

| | |
|---|---|
| A NaN code in `W`, or a NaN scale (0x7f) of an NVFP4 group | `y[t][r]` is NaN for every token `t` and that row `r`, even where the activation is zero. No other output is touched |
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

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error over the outputs
that are numbers; the NaN must be exactly where the reference has them. The bounds and where they come
from are in [`cases.py`](cases.py). The measure is of the whole row: it does not show an error in a
small output beside large ones.

## Speed

The recorded times are for one matrix multiplied again and again. The largest one here has 28 MB,
which fits in the last-level cache of the hardware measured (128 MB on the RTX PRO 6000), so **these
are times for a matrix in cache**. A model walks through all of its matrices for every token; there,
a call with one token or a few takes as long as reading the matrix from memory, if that is more.

On one thread, `cpu-avx512` is the faster one for a few tokens, `cpu-amx` for more: from 4 to 8 on.
