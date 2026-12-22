# Block-quantized matrix product

A weight matrix in one of GGUF's block formats, multiplied by float32 activations: every linear
layer of a model that runs from a GGUF file. The formats here are `Q8_0`, and `Q4_K`, which most
matrices of a `Q4_K_M` file have.

The formats are defined by [ggml](https://github.com/ggml-org/llama.cpp) (`ggml/src/ggml-common.h`,
`ggml/src/ggml-quants.c`) and described in the
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). There is no paper.
[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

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

## Operations

### `mul`: `W, x` -> `y`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are. An implementation computes with about float32 precision and may
order the sums as it likes.

It may also hold the activations in another form of that precision. `cuda-tensor-core` does for two
or more tokens: each 32 of them become 24-bit integers relative to the largest of the 32. Its header
says what that means for outputs which that largest activation has no part in.

### `mul_q8`: `W, x` -> `y`

The same product with the activations first rounded to 8 bits, as llama.cpp does on a CPU. This is
**another, less accurate operation**, not a faster way to compute `mul`: on the random test data the
results differ by 1.6% (`Q8_0`) and 3.2% (`Q4_K`) for the worst token. Use it to reproduce llama.cpp's
arithmetic or where that loss is known to be acceptable.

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

**`Q4_K`**, by 256 columns (ggml's `quantize_row_q8_K_ref`):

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

The recorded times are for one matrix multiplied again and again. The largest one here has 53 MB,
which fits in the last-level cache of the hardware measured (128 MB on the RTX PRO 6000), so **these
are times for a matrix in cache**. A model walks through all of its matrices for every token; there,
a call with one token or a few takes as long as reading the matrix from memory, if that is more.
