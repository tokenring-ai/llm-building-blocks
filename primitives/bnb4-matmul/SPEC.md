# Matrix product with bitsandbytes' 4-bit weights

A weight matrix of 4-bit codes that stand for entries of a table of 16 numbers, with a scale for every block of 32 or
more columns, multiplied by float32 activations: every linear layer of a model saved by
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) in 4 bits (`load_in_4bit`; QLoRA). The two types,
NF4 and FP4, differ only in the table, which the checkpoint holds.

NF4 is described in [QLoRA](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023), the bytes nowhere: they are defined
here by what bitsandbytes 0.51.0 writes and reads. [`reference.py`](reference.py) is this file as code, in float64, and
decides any disagreement.

## Shapes

`n` rows (outputs), `k` columns (inputs), `m` tokens, `block` columns that share a scale. All arrays are row-major and
without padding. Nothing is changed in place.

| Tensor | Type and shape | Name in the checkpoint | |
|---|---|---|---|
| `W` | uint8 `[n][k / 2]` | `<layer>.weight` | the codes |
| `code` | float32 `[16]` | `<layer>.weight.quant_map` | the table |
| `absmax` | float32 `[n][k / block]` | `<layer>.weight.absmax` | the scales, unless they are in 8 bits: see `scales` |
| `x` | float32 `[m][k]` | | activations |
| `y` | float32 `[m][n]` | | the result |
| `w` | float32 `[n][k]` | | the weights |

`block` is 64 in every checkpoint that `transformers` writes; bitsandbytes also has 32, 128 and further powers of two up to
4096. **It must divide `k`.** bitsandbytes cuts the matrix into blocks as one long row, so with another `k` a block would
go on in the next row; that is not covered here.

(The parameters `table`, `spread` and `peak` only shape the test data.)

## Weights

```
q[r][j] = W[r][j / 2] >> 4       for even j              the first of two columns is the HIGH half
          W[r][j / 2] & 15       for odd j
w[r][j] = code[q[r][j]] * absmax[r][j / block]
```

Read the table from the checkpoint. An implementation may not assume one: NF4 is in ascending order from -1 to 1 with a
zero at 7, FP4 has its sign in bit 3 and is in no order. Both are in [`cases.py`](cases.py). The third table of
the tests is random.

## Operations

### `mul`: `code, W, absmax, x` -> `y`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

An implementation computes with about float32 precision and may order the sums as it likes, so it may multiply by a
block's scale after summing the block. bitsandbytes instead makes `w` in its compute type and calls a dense product: with
float16 or bfloat16 as that type (`bnb_4bit_compute_dtype`) it rounds weights and activations further, which is not allowed here.

### `mul_f16`: `code, W, absmax, x` -> `y`

The product of weights and activations rounded to float16, which is what a GPU's float16 matrix units multiply:

```
W' = f16(f32(w))                     w exact, rounded to float32, then to float16

p  = the integer with 2^13 <= 2^-p * max |x[t][j]| < 2^14, over all k columns of the token
X' = f16(2^-p * x[t][j])

y[t][r] = 2^p * sum over j of W' * X'
```

`f16` and `f32` round to the nearest number, halves to even, subnormals included. A token of zeros gives zeros. Every `W'` must be
finite (`|w|` below 65504), and the largest activation zero or between 1e-30 and 3e38. It is the operation of the same name of
[the product with integer weights](../integer-matmul/SPEC.md#mul_f16). With float16 as its compute type bitsandbytes also rounds both, but
without the power of two for a token.

### `decode`: `code, W, absmax` -> `w`

The weights as float32: the product above with one rounding, bit for bit.

### `scales`: `codes, code2, absmax2, offset` -> `absmax`

With double quantization (`bnb_4bit_use_double_quant`) the scales are 8-bit codes themselves. `count` scales, those of the
blocks `first` to `first + count - 1` of the matrix, counted along its rows:

| Tensor | Type and shape | In the checkpoint |
|---|---|---|
| `codes` | uint8 `[count]` | `<layer>.weight.absmax`, from element `first` on |
| `code2` | float32 `[256]` | `<layer>.weight.nested_quant_map` |
| `absmax2` | float32 `[(first + count - 1) / block2 + 1]` | `<layer>.weight.nested_absmax`, from its beginning |
| `offset` | float32 `[1]` | `nested_offset` in `<layer>.weight.quant_state.bitsandbytes__nf4` (or `__fp4`) |

```
absmax[i] = f32(f32(code2[codes[i]] * absmax2[(first + i) / block2]) + offset)
```

in float32 with **two roundings**: a fused multiply-add gives other bits. `block2` is 256. The second-level blocks do not end
with rows, which is why an implementation that starts at a later row needs `first`.

## How the reference was checked

With bitsandbytes 0.51.0 on a CPU: 40 matrices of normal random numbers were quantized by its `quantize_4bit` (both types; blocks of
32, 64, 128, 256 and 4096; with and without double quantization) and `decode`, after `scales` where there were codes, gave
every bit of its `dequantize_4bit`. `mul` is the exact product with those weights.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error, `decode` and `scales` exactly. The
bounds and where they come from are in [`cases.py`](cases.py).

`mul_f16` is compared with the exact product of the *rounded* numbers, so its bound says nothing about the rounding. That error is
3e-4 for a typical token of the tests (4096 columns), 7e-4 at most, with either table.

## Speed

The GPU implementations but `metal-tensor-ops`, which reads the checkpoint's own rows, read strips: the same bytes and scales in
another order and of the same size, which their `pack` writes once when a model is loaded (`strips.h` in each). The benchmarks time the
product alone.

A number of the table needs more digits than one float16 has, so `mul` on matrix units takes three to five products of 16-bit numbers
where `mul_f16` takes one. For up to 4 to 32 tokens, depending on the hardware, `mul` is a float32 product without matrix units.

The recorded times are for one matrix multiplied again and again. The largest one here has 25 MB and fits in the
last-level cache of some CPUs. A model walks through all of its matrices for every token.
