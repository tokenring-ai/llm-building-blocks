# Matrix product and experts with Strata's S_K weights

`y = W x` for a matrix `W` in one of the nine S_K formats of [Strata](https://github.com/Niko1221/Strata)'s `.strata` files,
1.5 to 8.2 bits a weight, and the mixture-of-experts step of the models Strata ships in them: each expert has formats of its own,
and activations are rotated by a Hadamard matrix before each product.

This file fixes the exact arithmetic. [`reference.py`](reference.py) is the same thing as code, in float64, and decides any
disagreement. Its decoder gives the weights of Strata's own `tools/squant/codecs.py` for random blocks and for blocks which that
file encoded, for the eight formats it has, to the last bits of float32; the ninth (`S2_E8P`) and its table were compared with
Strata's C++ and Metal code. The two operations on experts were compared with Strata's scalar C++ expert.

## Shapes

All tensors are contiguous, matrices row-major.

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n * k / 256 * B]`; for experts, all their matrices in one array | blocks |
| `x` | float32 `[m][k]`; for experts `[m][h]` | activations; finite |
| `y` | float32 `[m][n]`; for experts `[m][h]` | the result, written and not added to |

and for experts, `n` of them, `k` for each token, `h` the hidden size and `ffn` the intermediate size:

| Tensor | Type and shape | |
|---|---|---|
| `at` | int64 `[n][2]` | where in `W` the expert's two matrices begin, in bytes; even |
| `codes` | int32 `[n][2]` | their formats |
| `s` | uint16 `[n][ffn]` | float16 bits, positive; only with `scaled` = 1 |
| `idx` | int32 `[m][k]` | the experts of each token; one may occur twice |
| `weight` | float32 `[m][k]` | their weights |

The first matrix of an expert is `[2 ffn][h]`, the rows of `gate` and then those of `up`; the second is `down`, `[h][ffn]`. Bytes of `W`
that belong to no matrix mean nothing.

| Parameter | |
|---|---|
| `m`, `n`, `k`, `h`, `ffn` | `k` of a product, `h` and `ffn` are multiples of 128; the weights of a matrix are a multiple of 256 |
| `code` | of the matrix, for `mul` and `mul_a8` |
| `scaled` | 1: `s` is given |

(`wild`, `data`, `gate_up` and `down` only shape the test data. The last two are the formats of all experts, or -1 for mixed ones;
`codes` has them in any case.)

## Blocks

A block holds 256 weights in 4 groups of 64. Blocks run through the matrix row by row without a gap: weight `i` of block `b` is
element `256 b + i` of the row-major matrix. Where `k` is not a multiple of 256, every other row begins in the middle of a block.

| `code` | Name | Bytes `B` | Bits a weight |
|---|---|---|---|
| 0 | `S1.25` | 48 | 1.5 |
| 1 | `S1.5` | 58 | 1.81 |
| 2 | `S2_K` | 70 | 2.19 |
| 3 | `S3_K` | 102 | 3.19 |
| 4 | `S4_K` | 134 | 4.19 |
| 5 | `S5_K` | 166 | 5.19 |
| 6 | `S6_K` | 198 | 6.19 |
| 7 | `S2_E8P` | 70 | 2.19 |
| 8 | `S8_K` | 262 | 8.19 |

All begin with the same 6 bytes: a little-endian float16 `D`, finite, of either sign, and four unsigned bytes `u[g]`. Weight `i`, in
group `g = i / 64`, is

```
w[i] = q[i] * D * u[g] / 255                          and for S1.25     q[i] * D * u[g] / 255 * (1/2 + f[g] / 15)
```

What follows, counted from byte 6:

- **`S2_K`**: 64 bytes, four weights each, the first in the lowest two bits. `q = bits - 1.5`.
- **`S3_K`**: 64 bytes with the lower two bits as in `S2_K`, then 32 bytes with the third, eight weights each, the first in the
  lowest bit. `q = bits - 3.5`.
- **`S4_K`**: 128 bytes, two weights each, the first in the lower half. `q = bits - 7.5`.
- **`S5_K`**: 128 bytes as in `S4_K`, then 32 bytes with the fifth bit, as in `S3_K`. `q = bits - 15.5`.
- **`S6_K`**: 128 bytes as in `S4_K`, then 64 bytes with the upper two bits, as in `S2_K`. `q = bits - 31.5`.
- **`S8_K`**: 256 signed bytes, `q` itself. -128 does not occur.
- **`S1.5`**: 52 bytes, five weights each: weight `5 b + j` is `q = (byte[b] / 3^j) % 3 - 1`, in integers. Of the last byte only `j = 0` is
  used. Bytes above 242 do not occur.
- **`S2_E8P`**: 32 pairs of bytes, eight weights each. The first is an entry of the table `E8P`, eight integers from 0 to 4; bit `j` of the
  second makes the `j`th of them negative.
- **`S1.25`**: 40 bytes, eight little-endian numbers of 40 bits with eight fields of 5 bits each, the lowest first. A field is an entry of
  the table `S125`, four integers from -2 to 2. Then 2 bytes with `f[0]` to `f[3]`, 4 bits each: `f[0]` is the lower half of the first.

Both tables are in [`strata_tables.py`](strata_tables.py). `E8P` has points of the lattice E8, doubled and without their signs.

### Versions of the container

The formats have the same number and the same bytes in every version of the file and in every engine of Strata at commit
`464a7bde8c67`. What differs is which formats occur, and what else a model does:

| Container | Formats | Rotation | Layout |
|---|---|---|---|
| 1.0 (Hy4-Flash) | 0 to 6, 8 | 64 columns | rows of whole blocks |
| 1.1, 1.2 (Ling-3.2-Air, Qwen4-35B-A3B, Inkling-2-Mini) | 1 to 8 | 128 columns | the last model has rows of `k % 256 = 128`, two of which share a block ("paired") |
| 3.1 | 3 to 8 | | blocks run through the matrix |

The container's other numbers (9 and 15 for four-bit floats, 16, 20) are not S_K formats. `experts` is what versions 1.1 and 1.2 need. With
version 1.0 use `mul` or `mul_a8` for each matrix.

## Operations

### `mul`: `W, x` -> `y`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are. An implementation computes with about float32 precision and may order the sums as it likes.
It may hold the activations of a group of 64 as two float16 numbers each, of 22 bits relative to the group's largest.
But where that largest one meets only weights that are zero, the others' digits are all that counts: in `rocm-strata` one 10^7 times as
large as they are made results wrong by 4e-5, and one 10^12 times by 0.2. It therefore takes out those more than 2^15 times as large as most
of the 64 and adds their products in float32, as long as no more than 8 reach a 32nd of the largest. More than that stay, and can take the others' digits;
without the limit a batch in which half of the activations are nearly nothing took up to 89 times as long. Where nine of ten are, the ordinary ones
still look huge: the results are right, but took up to 96 times as long.

### `mul_a8`: `W, x` -> `y`

The same product with the activations first rounded to 8 bits by 64 columns. **Another, less accurate operation**, and what Strata runs
by default on most hardware. On random data as in the benchmark its results differ from `mul`'s by 0.7%, and by 0.2% to 7%
where one activation is 300 times the usual size.

```
a    = max |x[j]|                    over the 64 columns
p[j] = round(x[j] * (127 / a))       halves to even, then held to -127 .. 127
y[t][r] = sum over j of w[r][j] * p[j] * a / 127
```

`127 / a` and its product with `x[j]` are float32, each rounded once, so that every implementation gets the same `p`. A group of zeros
gives zeros. `a` is zero or between 1e-33 and 1e36. (Strata's version 1.0 code multiplies by `1 / (a / 127)`, with one more
rounding, which changes a code now and then.)

### `experts`: `W, at, codes, s, idx, weight, x` -> `y`

```
R(v)  = every 128 numbers of v times H, H[i][j] = (-1)^(number of ones in i & j) / sqrt(128)

a = silu(gate_e R(x)) * (up_e R(x)) / s_e         silu(v) = v / (1 + exp(-v));  without the division for `scaled` = 0
y = sum over the token's experts e of  weight * down_e R(a)
```

for each token, products and quotients of vectors by element. This is one operation and not a loop over `mul` because of
how it is made fast: all tokens of an expert are computed together, and all experts, whatever their formats, in the same call.

### `experts_a8`: the same -> `y`

As `experts`, with `R(x)` and `R(a)` rounded to 8 bits as in `mul_a8`.

`R(x)` is float32 arithmetic by definition, so that its codes are: for `d` = 1, 2, 4, 8, 16, 32, 64 in turn, every pair `v[i]`, `v[i + d]` with bit
`d` of `i` zero becomes `v[i] + v[i + d]` and `v[i] - v[i + d]`; at the end each number is multiplied by the float32 nearest to `1 / sqrt(128)`. What
follows up to `R(a)` is computed with about float32 precision. A number of `R(a)` within 3e-4 of the middle of two codes may therefore
be rounded either way; `errors()` in [`cases.py`](cases.py) accepts both.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error. The bounds are in [`cases.py`](cases.py). The
measure is of the whole row: it does not show an error in a small output beside large ones.

The bound is close to what float32 can do. On inputs made to be extreme (weights and activations of very different sizes, which cancel) a
few rows go past it: 4 of about 4,800 random cases, the worst 7.7e-7; and with S8_K, 16,384 columns and 520 tokens of such data
the first CPU, CUDA and ROCm implementations measured 6.1e-7 to 7.0e-7. A plain float32 sum measured 1.0e-6 to 1.5e-6 and 8.2e-6 there. The suite's
case of that size has ordinary data for this reason.

## Speed

**Huge activations.** `cuda-strata` holds the activations relative to the largest of 64 columns. Where that one meets only weights that are zero, the digits
of the others are all that counts, and too few were left. So while more than half of the 64 that are not zero are less than 2^-15 of the largest, and no
more than 8 of them reach a 32nd of it, it is taken out and multiplied apart, in float32. Looking takes 2% of the time, and at most 4%. More than 8 huge ones in
one group stay in the digits, and if they all meet zeros, `y` is less accurate. Where nine of ten activations are nearly nothing but not zero, the ordinary ones look
like huge ones among them: the results are right, but took up to 95 times as long.

The recorded times are for the same weights again and again. One matrix of the benchmark has 4 to 17 MB and is read from a cache. The 256 experts have
200 MB to 800 MB, but the tokens' experts are the same in every call: with few tokens most of what is read comes from a cache too, where a
model would read it from memory.
