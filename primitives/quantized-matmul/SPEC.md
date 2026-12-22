# Block-quantized matrix product

A weight matrix in one of GGUF's block formats, multiplied by float32 activations: every linear
layer of a model that runs from a GGUF file. The formats here are `Q8_0`, `Q4_K`, which most
matrices of a `Q4_K_M` file have, and the `IQ` formats of two to four bits, whose codes stand for
entries of a table. An implementation may handle some of them only: see `type` in its `impl.json`.

The formats are defined by [ggml](https://github.com/ggml-org/llama.cpp) (`ggml/src/ggml-common.h`,
`ggml/src/ggml-quants.c`) and described in the
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). There is no paper.
[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement. The
tables are in [`ggml_tables.py`](ggml_tables.py), which is ggml's work and carries ggml's own MIT
notice: keep that notice with any copy of them.

## Shapes

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n][row bytes]` | the tensor's bytes, exactly as in the GGUF file |
| `x` | float32 `[m][k]` | one row of activations for each of `m` tokens |
| `y` | float32 `[m][n]` | the result |

`k` is the number of columns (inputs; ggml's `ne[0]`), `n` the number of rows (outputs; `ne[1]`).
Rows follow each other without padding. Nothing is changed in place.

Parameters: `m`, `n`, `k`, and `type`, ggml's number of the format:

| `type` | Format | Columns a block | Bytes a block |
|---|---|---|---|
| 8 | `Q8_0` | 32 | 34 |
| 12 | `Q4_K` | 256 | 144 |
| 16 | `IQ2_XXS` | 256 | 66 |
| 17 | `IQ2_XS` | 256 | 74 |
| 18 | `IQ3_XXS` | 256 | 98 |
| 21 | `IQ3_S` | 256 | 110 |
| 22 | `IQ2_S` | 256 | 82 |
| 23 | `IQ4_XS` | 256 | 136 |

`k` must be a multiple of the block's columns. (The parameters `spread` and `peak` only shape the
test data.)

## Blocks

Numbers are little-endian. `f16` is IEEE half precision, subnormals included.

**`Q8_0`**

| Bytes | |
|---|---|
| 0-1 | `d`, f16 |
| 2-33 | `q[0..31]`, int8; -128 is valid although ggml's quantizer does not write it |

```
w[j] = d * q[j]
```

**`Q4_K`**: a super-block of 8 sub-blocks `i` of 32 columns.

| Bytes | |
|---|---|
| 0-1 | `d`, f16 |
| 2-3 | `dmin`, f16 |
| 4-15 | `s[0..11]`: a 6-bit scale `sc[i]` and a 6-bit minimum `mn[i]` for each sub-block |
| 16-143 | the 4-bit codes, 32 bytes for each pair of sub-blocks |

```
i < 4:   sc[i] = s[i] & 63                               mn[i] = s[i + 4] & 63
i >= 4:  sc[i] = (s[i + 4] & 15) | (s[i - 4] >> 6) << 4  mn[i] = (s[i + 4] >> 4) | (s[i] >> 6) << 4

c = the byte 16 + 32 * (i / 2) + j                        for column j = 0..31 of sub-block i
q = c & 15 if i is even, c >> 4 if i is odd
w[32 i + j] = d * sc[i] * q - dmin * mn[i]
```

The minimum is subtracted.

### The IQ formats

A block has 256 columns: 8 groups `i` of 32. In each of them

```
w[32 i + j] = d * scale * sign[j] * g[j]          for column j = 0..31 of group i
```

with `d` the f16 in bytes 0-1. It may be negative (ggml's quantizer writes such for `IQ4_XS`) and
subnormal. **Every bit pattern with a finite `d` is a valid block**: each index is inside its table.
For every weight, `d * scale * g` is exact in float32.

**Tables.** `g[j]`, a positive integer, comes from a table of 8 columns an entry (`IQ2`) or 4 (`IQ3`).
`ggml_tables.py` has an entry as one integer: 2 bits for each of 8 columns or 3 bits for each of 4, the
first column in the lowest bits. The code `c` found there stands for

| | bits | entries | `g` |
|---|---|---|---|
| `IQ2_XXS`, `IQ2_XS`, `IQ2_S` | 2 | 256, 512, 1024 | 8, 25, 43 for `c` = 0, 1, 2 (3 does not occur) |
| `IQ3_XXS` | 3 | 256 | 4, 12, 20, 28, 36, 44, 52, 62 for `c` = 0..7 |
| `IQ3_S` | 3 | 512 | 2 `c` + 1 |

These are the bytes of ggml's `iq2xxs_grid` and the others in `ggml-common.h`; the packed integers are
the `kgrid` arrays of `ggml-quants.c`.

**Signs.** A sign byte belongs to 8 columns `8 l .. 8 l + 7` of a group, `l = 0..3`: bit `b` set means
that column `8 l + b` is negative. `IQ2_XXS`, `IQ2_XS` and `IQ3_XXS` store only its lower 7 bits; bit 7
is their parity (exclusive or), so that the number of minuses is even. That is ggml's `ksigns_iq2xs`.

In the following, `u32` and `u16` are little-endian, and bit 0 is the lowest.

**`IQ2_XXS`**

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 8 i .. 5 + 8 i | the index of columns `8 l .. 8 l + 7` is byte `l` of these |
| 6 + 8 i .. 9 + 8 i | u32 `s`: 7 sign bits for each `l` at bit `7 l`; a 4-bit `e` at bit 28 |

`scale = (2 e + 1) / 8`.

**`IQ2_XS`**

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 8 i + 2 l, two bytes | u16: the index in bits 0-8, the 7 sign bits in bits 9-15 |
| 66 + i | two 4-bit `e`: the low one for `l` = 0, 1 (16 columns), the high one for `l` = 2, 3 |

`scale = (2 e + 1) / 8`.

**`IQ2_S`**

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 4 i + l | the low 8 bits of the index |
| 34 + 4 i + l | the sign byte, all 8 bits |
| 66 + i | bits 8 and 9 of the index of `l` are bits `2 l` and `2 l + 1` of this byte |
| 74 + i | two 4-bit `e`, as for `IQ2_XS` |

`scale = (2 e + 1) / 8`.

**`IQ3_XXS`**

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 8 i + h | the index of columns `4 h .. 4 h + 3`, `h = 0..7` |
| 66 + 4 i, four bytes | u32: signs and `e` as `s` of `IQ2_XXS` |

`scale = (2 e + 1) / 4`.

**`IQ3_S`**

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 8 i + h | the low 8 bits of the index of columns `4 h .. 4 h + 3` |
| 66 + i | bit 8 of the index of `h` is bit `h` of this byte |
| 74 + 4 i + l | the sign byte, all 8 bits |
| 106 + i / 2 | a 4-bit `e`: the low one for even `i`, the high one for odd |

`scale = 2 e + 1`.

**`IQ4_XS`**: no signs apart; the code of a single column looks up a signed value.

| Bytes | |
|---|---|
| 0-1 | `d` |
| 2-3 | u16 `h`: bits 4 and 5 of `e` of group `i` are its bits `2 i` and `2 i + 1` |
| 4 + i / 2 | bits 0-3 of `e`: the low half for even `i`, the high half for odd |
| 8 + 16 i + b | the code of column `b` in the low half, of column `b + 16` in the high half, `b = 0..15` |

```
scale = e - 32                                    -32 .. 31, zero included
sign[j] * g[j] = one of -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
```

## Operations

### `mul`: `W, x` -> `y`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are. An implementation computes with about float32 precision and may
order the sums as it likes.

It may also hold the activations in another form of that precision. `cuda-tensor-core` does for two
or more tokens, `cuda-tables` always, and `cpu-avx512-tables` for a few tokens: each 32 of them become
integers of 24 bits or more relative to the largest of the 32. Their headers say what that means for
outputs which that largest activation has no part in.

### `mul_q8`: `W, x` -> `y`

The same product with the activations first rounded to 8 bits, as llama.cpp does on a CPU. This is
**another, less accurate operation**, not a faster way to compute `mul`. On random data as in the test
cases (96 rows, 16 tokens, up to 2048 columns) the worst token's results differ by 1% (`Q8_0`), 4%
(`Q4_K`) and 2% to 4% (the IQ formats), and by 2% to 7% when a token has one activation 300 times the
usual size. Use it to reproduce llama.cpp's arithmetic or where that loss is known to be acceptable.

```
y[t][r] = sum over j of w[r][j] * e * p[j]
```

The codes `p` and the scale `e` are float32 arithmetic by definition, with a rounding after each
operation, so that every implementation gets the same integers. The format of `W` decides which:

**`Q8_0`**, by 32 columns (ggml's `quantize_row_q8_0_ref`):

```
a = max |x[j]| / 127
p[j] = round(x[j] * (1 / a))     halves away from zero
e = a rounded to f16
```

**`Q4_K` and the IQ formats**, by 256 columns (ggml's `quantize_row_q8_K_ref`):

```
v = the first x[j] of the largest magnitude, with its sign
u = -127 / v
p[j] = min(127, round(u * x[j])) halves to even
e = 1 / u
```

Where all of a group is zero, `p` and `e` are zero. `x` must be finite; for `Q8_0` below 8.3e6 in
magnitude, or `e` overflows. llama.cpp's own x86 code for `Q8_0` computes `127 / max |x[j]|` and
rounds halves to even, which changes a code now and then. Its GPU back ends round differently again.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error. The bounds and
where they come from are in [`cases.py`](cases.py). The measure is of the whole row: it does not show
an error in a small output beside large ones.

## Speed

The recorded times are for one matrix multiplied again and again. The largest one here (`Q8_0`) has 53 MB,
which fits in the last-level cache of the hardware measured (128 MB on the RTX PRO 6000), so **these
are times for a matrix in cache**. A model walks through all of its matrices for every token; there,
a call with one token or a few takes as long as reading the matrix from memory, if that is more.
