# Block-quantized matrix product

A weight matrix in one of GGUF's block formats, multiplied by float32 activations: every linear
layer of a model that runs from a GGUF file. The formats here are the `K` formats of two to six bits
(most matrices of a `Q4_K_M` file are `Q4_K`, the rest `Q6_K`), the older `Q4_0`, `Q4_1`, `Q5_0`,
`Q5_1` and `Q8_0`, and the `IQ` formats of one to four bits, whose codes stand for entries of a table.
An implementation may handle some of them only: see `type` in its `impl.json`.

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
| 2 | `Q4_0` | 32 | 18 |
| 3 | `Q4_1` | 32 | 20 |
| 6 | `Q5_0` | 32 | 22 |
| 7 | `Q5_1` | 32 | 24 |
| 8 | `Q8_0` | 32 | 34 |
| 10 | `Q2_K` | 256 | 84 |
| 11 | `Q3_K` | 256 | 110 |
| 12 | `Q4_K` | 256 | 144 |
| 13 | `Q5_K` | 256 | 176 |
| 14 | `Q6_K` | 256 | 210 |
| 16 | `IQ2_XXS` | 256 | 66 |
| 17 | `IQ2_XS` | 256 | 74 |
| 18 | `IQ3_XXS` | 256 | 98 |
| 19 | `IQ1_S` | 256 | 50 |
| 20 | `IQ4_NL` | 32 | 18 |
| 21 | `IQ3_S` | 256 | 110 |
| 22 | `IQ2_S` | 256 | 82 |
| 23 | `IQ4_XS` | 256 | 136 |
| 29 | `IQ1_M` | 256 | 56 |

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

**`Q5_K`**: as `Q4_K`, with a fifth bit for each code.

| Bytes | |
|---|---|
| 0-15 | `d`, `dmin` and `s` as in `Q4_K` |
| 16-47 | `h[0..31]`: bit `i` of `h[j]` is the fifth bit of column `j` of sub-block `i` |
| 48-175 | the low 4 bits, placed as the codes of `Q4_K` |

```
q = (c & 15 if i is even, c >> 4 if i is odd) + 16 * (h[j] >> i & 1)       c = the byte 48 + 32 * (i / 2) + j
w[32 i + j] = d * sc[i] * q - dmin * mn[i]
```

In `Q6_K`, `Q3_K` and `Q2_K` a scale belongs to 16 columns, and the codes to quarters: column `c` of the
block is column `j = c % 32` of quarter `p = c / 32 % 4` of half `a = c / 128`, and its scale has the
number `u = c / 16`.

**`Q6_K`**

| Bytes | |
|---|---|
| 0-127 | the low 4 bits |
| 128-191 | the high 2 bits |
| 192-207 | `sc[0..15]`, int8 |
| 208-209 | `d`, f16 |

```
q = (byte 64 a + 32 (p % 2) + j) >> 4 (p / 2) & 15  |  ((byte 128 + 32 a + j) >> 2 p & 3) << 4
w[c] = d * sc[u] * (q - 32)
```

**`Q3_K`**

| Bytes | |
|---|---|
| 0-31 | the third bit of each code |
| 32-95 | the low 2 bits |
| 96-107 | `s[0..11]`: sixteen 6-bit scales |
| 108-109 | `d`, f16 |

```
q  = (byte 32 + 32 a + j) >> 2 p & 3  |  ((byte j) >> (4 a + p) & 1) << 2
lo = s[u] & 15 if u < 8, s[u - 8] >> 4 otherwise
sc = (lo | (s[8 + u % 4] >> 2 (u / 4) & 3) << 4) - 32
w[c] = d * sc * (q - 4)
```

**`Q2_K`**

| Bytes | |
|---|---|
| 0-15 | `s[0..15]`: a 4-bit scale (low) and a 4-bit minimum (high) |
| 16-79 | the 2-bit codes |
| 80-81 | `d`, f16 |
| 82-83 | `dmin`, f16 |

```
q = (byte 16 + 32 a + j) >> 2 p & 3
w[c] = d * (s[u] & 15) * q - dmin * (s[u] >> 4)
```

**`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`**: 32 columns. The 16 bytes of codes hold column `b` in the low half and column
`b + 16` in the high half of byte `b`. The fifth bit of column `j` is bit `j` of a u32.

| | `d`, f16 | `e`, f16 | fifth bits | codes | `w[j]` |
|---|---|---|---|---|---|
| `Q4_0` | 0-1 | | | 2-17 | `d * (q - 8)` |
| `Q4_1` | 0-1 | 2-3 | | 4-19 | `d * q + e` |
| `Q5_0` | 0-1 | | 2-5 | 6-21 | `d * (q - 16)` |
| `Q5_1` | 0-1 | 2-3 | 4-7 | 8-23 | `d * q + e` |
| `IQ4_NL` | 0-1 | | | 2-17 | `d * v[q]`, with the 16 values `v` of `IQ4_XS` below |

### The IQ formats of 256 columns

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

**`IQ1_S` and `IQ1_M`** have no signs apart either. An index `x` of 11 bits stands for 8 columns `8 l .. 8 l + 7`
with values -1, 0 and 1: `t[b]` is the 2-bit code `b` of entry `x` of the table `IQ1`, minus 1 (3 does not occur). One more
bit moves all eight by an eighth, up when it is 0 and down when it is 1:

```
w[32 i + 8 l + b] = d * (2 e + 1) * (t[b] + 1/8)      or   ... (t[b] - 1/8)
                  = d * (2 e + 1) / 8 * (8 t[b] + 1)       ... (8 t[b] - 1)
```

| `IQ1_S` bytes | |
|---|---|
| 0-1 | `d` |
| 2 + 4 i + l | the low 8 bits of the index |
| 34 + 2 i, two bytes | u16: bits 8-10 of the index of `l` are its bits `3 l .. 3 l + 2`; `e` is bits 12-14; bit 15 is the eighth's |

| `IQ1_M` bytes | |
|---|---|
| 4 i + l | the low 8 bits of the index |
| 32 + 2 i + l / 2 | four bits for each `l`, the low ones for even `l`: bits 8-10 of the index, then the eighth's bit |
| 48-55 | four u16 `z`: `e` of columns `16 u .. 16 u + 15` is bits `3 (u % 4)` to `3 (u % 4) + 2` of `z[u / 4]`; the upper 4 bits of `z[0]`, `z[1]`, `z[2]`, `z[3]` are bits 0-3, 4-7, 8-11, 12-15 of `d` |

## Operations

### `mul`: `W, x` -> `y`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are. An implementation computes with about float32 precision and may
order the sums as it likes.

It may also hold the activations in another form of that precision. `cuda-tensor-core`, `rocm-wmma` and
`vulkan-cooperative` do for two or more tokens, `cuda-tables` and `cpu-strips` always, and `cpu-avx512-tables` for a few tokens: each 32 of
them become integers of 24 bits or more relative to the largest of the 32. But where that largest one meets only weights
that are zero, the others' digits are all that counts, and with one 1,000 times as large results were off by 4e-5, with
10^7 by a third. `cuda-tensor-core`, `rocm-wmma`, `vulkan-cooperative` and `cpu-strips` therefore take such activations out
(those more than 32 times as large as most of the 32 on GPUs, 128 times on x86, where the integers have 29 bits) and add their products in
float32, which costs 2 to 7% of the time, `rocm-wmma` up to 2.1%, and `vulkan-cooperative` 1 to 5% with 256 tokens and 3 to 10% with 16.
The GPU kernels do so only while no more than four of the 32 reach a 32nd of the largest. Where half of the activations are nearly nothing, the other half was taken out before that limit, and
a batch took up to 38 times as long. Where nine of ten are, the ordinary ones still look huge: the results are right, but
a batch took up to 19 times as long on the Radeon 8060S and 27 times on the RTX 4070, and 6 times with `cuda-tensor-core`. In return, more than four huge ones in one group that all meet only zeros still take the others' digits.
The products of a gate with SiLU can look like that too: as the last step of a dense block with few gates above zero, `rocm-wmma` took 1.2 to 1.5 times as long with `Q4_K` ([`dense-ffn`](../dense-ffn/SPEC.md#on-an-amd-gpu-yes-the-same-way)), and `cuda-tensor-core` up to 8 times
when all gates of a token were shifted together, by about 100. With gates around zero, of standard deviation 2 or 10, `cuda-tensor-core` took 0 to 13% longer, 5% in the median.
`cuda-tables`, `rocm-tables` and `vulkan-tables` need not: their formats have no code for zero, so the largest activation
takes part in every sum. The tests have cases for every format that can hold zeros.

### `mul_q8`: `W, x` -> `y`

The same product with the activations first rounded to 8 bits, as llama.cpp does on a CPU. This is
**another, less accurate operation**, not a faster way to compute `mul`. On random data as in the test
cases (96 rows, 16 tokens, up to 2048 columns) the worst token's results differ by 1% (`Q8_0`), 4%
(`Q4_K`) and 2% to 4% (the IQ formats), and by 2% to 7% when a token has one activation 300 times the
usual size; for the formats described after those, 1% to 5% and 2% to 8%. Use it to reproduce llama.cpp's arithmetic or where that loss is known to be acceptable.

```
y[t][r] = sum over j of w[r][j] * e * p[j]
```

The codes `p` and the scale `e` are float32 arithmetic by definition, with a rounding after each
operation, so that every implementation gets the same integers. The format of `W` decides which:

**`Q8_0` and the other formats of 32 columns**, by 32 columns (ggml's `quantize_row_q8_0_ref`):

```
a = max |x[j]| / 127
p[j] = round(x[j] * (1 / a))     halves away from zero
e = a rounded to f16
```

**The formats of 256 columns**, by 256 columns (ggml's `quantize_row_q8_K_ref`):

```
v = the first x[j] of the largest magnitude, with its sign
u = -127 / v
p[j] = min(127, round(u * x[j])) halves to even
e = 1 / u
```

Where all of a group is zero, `p` and `e` are zero. `x` must be finite; for `Q8_0` below 8.3e6 in
magnitude (the formats of 32 columns), or `e` overflows. For `Q4_1` and `Q5_1`, llama.cpp also stores the sum
of `a * p` as f16 and multiplies the block's `e` by that: one more rounding, which this operation leaves out. On random
matrices it moved a token's results by 6e-4 (`Q4_1`) and 1e-4 (`Q5_1`). llama.cpp's own x86 code for `Q8_0` computes `127 / max |x[j]|` and
rounds halves to even, which changes a code now and then. Its GPU back ends round differently again.

### `mul_q8x1` and `mul_q8x2`: `W, x` -> `y`

The product with the activations rounded to one or two 8-bit digits, by 32 columns for every format:

```
a  = max |x[j]|                      over the 32 columns
s  = a / 127
u  = 127 / a                         0 where a is 0
q1 = round(x[j] * u)                 halves to even, then held to -127 .. 127
r  = x[j] - q1 * s                   one rounding: a fused multiply-add
q2 = round(r * (256 * u))            halves to even, then held to -128 .. 127

mul_q8x1:  y[t][r] = sum over j of w[r][j] * s * q1[j]
mul_q8x2:  y[t][r] = sum over j of w[r][j] * s * (q1[j] + q2[j] / 256)
```

`s`, `u`, `x[j] * u`, `256 * u` and `r * (256 * u)` are float32, each rounded once; the integers are by
definition, as in `mul_q8`. `x` must be finite, and a group's largest value zero or between 1e-33 and 1e36.

Both are less accurate than `mul`. On the data of the last section's figures, `mul_q8x1` is off by 1% to 2%, and 2% to 7%
with the one large activation: like `mul_q8`, but better for the formats of 256 columns, where that takes one scale for
all 256. `mul_q8x2`, with about 15 bits, is off by 3e-5 to 2e-4.

### `mul_f16`: `W, x` -> `y`

The product of weights and activations rounded to float16, which is what a GPU's float16 tensor cores multiply. Each weight
is an integer code times a scale, plus an offset, both the same for at least 16 columns:

```
W' = f16(f16(s) * q + f16(o))        the product and the sum exact, then one rounding

p  = the integer with 2^13 <= 2^-p * max |x[t][j]| < 2^14, over all k columns of the token
X' = f16(2^-p * x[t][j])

y[t][r] = 2^p * sum over j of W' * X'
```

`f16` rounds to the nearest float16, halves to even, subnormals included. A token of zeros gives zeros. `s`, `q` and `o` are:

| Format | `s` | `q` | `o` |
|---|---|---|---|
| `Q8_0` | `d` | `q` | 0 |
| `Q4_0`, `Q5_0` | `d` | `q - 8`, `q - 16` | 0 |
| `Q4_1`, `Q5_1` | `d` | `q` | `e` |
| `IQ4_NL` | `d` | `v[q]` | 0 |
| `Q4_K`, `Q5_K` | `d * sc[i]` | `q` | `-dmin * mn[i]` |
| `Q6_K`, `Q3_K` | `d * sc` | `q - 32`, `q - 4` | 0 |
| `Q2_K` | `d * (s[u] & 15)` | `q` | `-dmin * (s[u] >> 4)` |
| `IQ2`, `IQ3`, `IQ4_XS` | `d * scale` | `sign[j] * g[j]` | 0 |
| `IQ1_S`, `IQ1_M` | `d * (2 e + 1) / 8` | `8 t[b] + 1` or `8 t[b] - 1` | 0 |

`s` and `o` are exact in float32. Every `W'` must be finite (below 65504), and the largest activation zero or between 1e-33 and
3e38. The result is off from `mul`'s by 4e-4 to 9e-4 on the same data, whether or not one activation is large. That is for scales
near 1e-4 and above: float16 has 11 bits down to 6e-5 and fewer below, and scales smaller than that are rounded more.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error. The bounds and
where they come from are in [`cases.py`](cases.py). The measure is of the whole row: it does not show
an error in a small output beside large ones.

## Speed

The recorded times are for one matrix multiplied again and again. The largest one here (`Q8_0`) has 53 MB,
which fits in the last-level cache of the hardware measured (128 MB on the RTX PRO 6000), so **these
are times for a matrix in cache**. A model walks through all of its matrices for every token; there,
a call with one token or a few takes as long as reading the matrix from memory, if that is more.

### Strips on x86 CPUs

`cpu-strips` does not multiply the file's bytes. At load it writes the matrix once more, as strips of 16 rows whose codes
lie side by side, and the original is then not needed. The strips are as large as the original (each is rounded up to 64
bytes, and the last one filled up to 16 rows) and hold the same numbers. For 4096 x 4096 weights that takes one thread of a
Xeon Max 9470 2 to 4 ms, as long as 4 to 12 products with one token, and 17 ms, or about 50 products, for `Q5_0` and
`Q5_1`. For a matrix that is used only a few times, take one of the others.

After that it was the fastest implementation there (one thread, 4096 x 4096, 1 to 512 tokens, against the fastest of the others at
each size), with one exception:

| | 1 token | 4 tokens | 16 to 512 tokens |
|---|---|---|---|
| `mul`, `Q8_0`, `Q4_K`, `IQ4_XS` | 2.0 to 3.5 times as fast | 1.8 to 2.5 | 1.2 to 2.2 |
| `mul`, `Q6_K` | 2.8 | 1.2 | **0.98 to 1.0, and 0.93 with 1536 x 3840: take `cpu-vnni-rows`** |
| `mul`, the other eight | 2.9 to 5.7 | 2.1 to 2.4 | 1.9 to 2.0 |
| `mul_q8` | 1.4 to 2.5 | 1.6 or more | 1.0 to 5.1 |

No other implementation for x86 has `mul_q8x1` and `mul_q8x2` for these formats. `mul_q8x2` takes about as long as `mul_q8x1` with one token, up to 1.4 times
as long, and 1.2 to 1.9 times with 16 or more.

On a CPU without AMX the results are the same bits, but batches take longer. Measured on the same CPU with the tiles switched off
(2048 x 4096, 16 and 256 tokens), these are slower than another implementation, and the rest of `mul` is faster:

| `mul` without AMX | Tokens | Time against the other's | Take instead |
|---|---|---|---|
| `Q6_K` | 16, 256 | 1.37, 1.44 | `cpu-vnni-rows` |
| `Q3_K` | 16, 256 | 1.13, 1.19 | `cpu-vnni-rows` |
| `Q4_K` | 256 | 1.34 | `cpu-avx512` |
| `Q8_0` | 256 | 1.21 | `cpu-avx512` |
| `IQ4_XS` | 256 | 1.19 | `cpu-avx512-tables` |

For `mul_q8` there, 64 and 256 tokens take 1.17 and 1.37 times as long as in `cpu-avx512-tables` with `IQ4_XS`, and 1.08 and 1.17 times
as long as in `cpu-avx512` with `Q4_K`; with `Q8_0`, 256 tokens take 1.07 times as long as in `cpu-avx512`.

### Strips on NVIDIA Thor

`cuda-tcgen05-strips` computes `mul_f16` from strips of 16 rows, laid out once from the file's blocks at the same size, and
`cuda-tcgen05` from the blocks as they are. Microseconds for 4096 x 4096, timed in turn in one session:

| Weights | Tokens | `cuda-tcgen05-strips` | `cuda-tcgen05` | `cuda-codes` |
|---|---|---|---|---|
| `Q8_0` | 1 | 64 | 129 | 152 |
| | 16 | 67 | 131 | 162 |
| | 256 | 147 | 216 | 676 |
| | 2048 | 1006 | 1452 | 4582 |
| `Q4_K` | 1 | 73 | 111 | 124 |
| | 16 | 74 | 112 | 129 |
| | 256 | 144 | 173 | 532 |
| | 2048 | 1097 | 1285 | 3509 |
| `Q2_K` | 16 | 70 | - | 157 |
| | 256 | 138 | - | 381 |
| | 2048 | 1060 | - | 3443 |

The strips were the fastest at every size tried. Take `cuda-tcgen05` to keep the blocks as they are, or for `IQ3_XXS` and
`IQ3_S`, which the strips do not have.

Tensor cores of that generation cut off digits towards zero where they add up, so one sum over thousands of columns drifts.
`cuda-tcgen05-strips` starts a new one every 256 columns, or every 128 where there are few columns or rows. That leaves no room
for tiles of 512 tokens, which would be faster for some formats from 512 tokens on.

### Strips on Apple GPUs

`metal-strips` does `mul` and `mul_f16` on an M5's tensor operations from strips of 16 rows, laid out once from the file's blocks at the same
size (each section is rounded up to 64 bytes). One CPU thread of an M5 Ultra lays 4096 x 4096 weights in 2 ms (`Q8_0`) or 11 to 21 ms, as
long as a hundred to 1,600 products with one token. After that the original is not needed. Microseconds of `mul` for 4096 x 4096 on an M5 Ultra, timed in turn
in one session:

| Weights | Tokens | `metal-strips` | `metal-tensor-ops`, or for `IQ4_XS` `metal-tables` |
|---|---|---|---|
| `Q8_0` | 1 | 13.9 | **12.1** |
| | 4 | 19.0 | 38.6 |
| | 16 | 41.4 | **38.6** |
| | 64 | 76.3 | 111 |
| | 256 | 230 | 391 |
| | 1024 | 759 | 1259 |
| `Q4_K` | 1 | 14.7 | 15.9 |
| | 4 | 20.7 | 51.4 |
| | 16 | 44.5 | 46.6 |
| | 64 | 80.3 | 126 |
| | 256 | 243 | 442 |
| | 1024 | 775 | 1515 |
| `IQ4_XS` | 1 | 13.6 | **12.2** |
| | 4 | 22.8 | 50.1 |
| | 16 | 42.5 | 50.6 |
| | 64 | 78.6 | 137 |
| | 256 | 238 | 437 |
| | 1024 | 755 | 1301 |

**Where the strips are slower, take `metal-tensor-ops` or `metal-tables`:** for one token (up to 1.8 times as fast for 1024 x 12288, and equal or behind only for
`Q4_K` with 4096 rows or more), for 9 to 32 tokens of 1024 x 4096, 4096 x 1024 and 1024 x 12288 (1.1 to 1.5 times), and for 8 tokens of 1024 x 12288
(1.2 to 1.4 times). `Q6_K`, whose whole numbers do not fit float16 with their scales, needs 1.6 times the time of the others from 256 tokens on.

`mul_f16` takes 55 to 60% of the time of `mul` from 256 tokens on (133 to 136 us for 256 tokens and 418 to 438 for 1,024, all formats), and 29 to 34 us for up to 16
tokens, where `mul` is faster for up to 4.

Up to 8 tokens `metal-strips` computes `mul` in float32. For more, two float16 hold the digits of an activation down to about 2^-17 of the largest in its token.
That is enough where the largest one meets ordinary weights. Where it meets only zeros, results were off by 5e-6 with one of 10^6 among activations around 1,
by 5e-5 with 10^7, and wrong altogether with 10^12. `metal-strips` therefore looks for tokens in which more than three quarters of
the activations that are not zero are less than 2^-18 of the largest, takes out the large ones and multiplies them apart, in float32. Looking takes 0 to 4% of the time and
5 to 7% for 9 tokens of 256 x 512: about 1 us, and 4 where one token needs a second look. With one huge activation in each token, 4096 x 4096 takes 9 to 16% longer with 256 tokens
and 33 to 43% with 16. `metal-tables` and `metal-tensor-ops` multiply float32 activations and need nothing of the kind.

**On NVIDIA GPUs and x86 CPUs** `cuda-tensor-core` and `cpu-strips` do the same by groups of 32 columns, while more than half of those that are not zero are less than a
32nd of the largest (`cpu-strips`: a 128th) and no more than four reach a 32nd of it. More than four huge ones in one group stay in the digits, and if they all meet
zeros, `y` is less accurate. Looking takes `cuda-tensor-core` 2 to 7% of the time. Where nine of ten activations are nearly nothing but not zero, the
ordinary ones look like huge ones among them: the results are right, but `cuda-tensor-core` took up to 6 times as long.

**On Arm CPUs** `cpu-neon` holds the activations of `mul` as three 8-bit digits (`Q8_0`, `IQ4_NL` and `IQ4_XS`: four) relative to the largest of 32 columns. Where that one met only
zeros, results were off by up to 4e-4 with 10^5 among activations around 1, and by 3e-2 with 10^7. While at most four of the 32, and less than half of those that are not zero, reach a 32nd
of the largest (`Q8_0`: a 2048th), it is therefore taken out and multiplied apart, in float32. More than four that large in one group stay in the digits: they are left there because the values between
a feed-forward layer's matrices are spread as wide by nature. The IQ formats have no zeros but for whole groups of 32 columns, and need none of this. It takes
0 to 2% of the time at 1024 x 4096 (one of 30 sizes measured 7%) and 4 to 5% for 40 tokens of 256 x 512.

### Strips on Arm's matrix unit

`cpu-sme-strips` does `mul_q8x1` and `mul_q8x2` with `Q8_0` on SME2, which Apple's M4 and M5 have: outer products of 8-bit digits, 16 rows by 32
lines of digits at a time. Milliseconds for 4096 x 4096 on one thread of an M5 Ultra, timed in turn in one session:

| | m=1 | m=4 | m=8 | m=16 | m=32 | m=64 | m=256 |
|---|---|---|---|---|---|---|---|
| `mul_q8x1`, `cpu-sme-strips` | 0.68 | 0.70 | 0.66 | 0.63 | 1.23 | 2.46 | 9.83 |
| `mul_q8x1`, `cpu-neon` | **0.16** | **0.45** | 0.77 | 1.51 | 2.98 | 5.94 | 23.7 |
| `mul_q8x2`, `cpu-sme-strips` | 0.69 | 0.71 | 0.67 | 1.22 | 2.44 | 4.89 | 19.5 |
| `mul_q8x2`, `cpu-neon` | **0.17** | **0.65** | 1.26 | 2.49 | 4.98 | 9.98 | 39.9 |

**For up to 4 tokens take `cpu-neon`**, which needs no matrix unit: the unit takes as long for one line of digits as for 16. The cores of a cluster share one
unit, so several threads will not gain as much from it as they do from NEON; that was not measured.
