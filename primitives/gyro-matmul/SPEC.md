# Gyro matrix product

A weight matrix in one of the Gyro trellis formats (`TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6`, `TQP7`), multiplied by
float32 activations. They are GGUF tensor types of 1.6 to 3.6 bits a weight, made for the experts of large
mixture-of-experts models. A weight is not stored by itself: a window of 15 bits, which slides over a ring of bits by 5 to
8 bits a step, names the next 2 or 4 weights in a fixed codebook.

The formats are [AgentionAI](https://gitlab.com/agentionai-group/agention-gyro)'s, by Laurent Zuijdwijk; they are in the family of
[QTIP](https://arxiv.org/abs/2406.11235). This file describes the bytes in the GGUF file.
[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement. The codebook is in
[`gyro_codebook.py`](gyro_codebook.py), which is AgentionAI's work and carries its MIT notice: keep that notice with any
copy of it.

## Tensors

`k` is the number of columns (inputs), a multiple of 128, `n` the number of rows (outputs), `m` the number of tokens.
Everything is contiguous and little-endian, the last index the fastest.

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n][k / 128][bytes]` | the matrix: blocks of 128 columns of one row |
| `x` | float32 `[m][k]` | activations |
| `y` | float32 `[m][n]` | the result |
| `w` | float32 `[n][k]` | the weights |

`type` is ggml's number of the type:

| `type` | Name | new bits a step `K` | steps `S` | weights a step | bytes a block | bits a weight |
|---|---|---|---|---|---|---|
| 144 | TQ2_T | 8 | 32 | 4 | 34 | 2.125 |
| 145 | TQK6 | 6 | 32 | 4 | 26 | 1.625 |
| 146 | TQK7 | 7 | 32 | 4 | 30 | 1.875 |
| 147 | TQP5 | 5 | 64 | 2 | 42 | 2.625 |
| 148 | TQP6 | 6 | 64 | 2 | 50 | 3.125 |
| 149 | TQP7 | 7 | 64 | 2 | 58 | 3.625 |

An implementation may handle some of the types only. `spread` and `peak` only shape the test data.

These numbers are not in upstream ggml, and other programs use some of the same numbers for other types: go by the file's
metadata as well. Types 150 (TQK5) and 151 (TQK4) also exist and are not covered.

**Rotation.** Gyro files store many matrices rotated, which the file's `prism.hadamard.*` metadata lists. The activations of such a
matrix are first multiplied by a vector of signs and by the Hadamard matrix of each 128 columns
([`kv-cache-quant`](../kv-cache-quant/SPEC.md) has that transform, `hadamard`). It is not part of the operations here: `x` is what the
stored weights are multiplied by.

## From bytes to weights

A block is a float16 scale `d` in 2 bytes, then `S K / 8` bytes `q[0], q[1], ...`. **Every bit pattern is a valid block**;
`d` must be finite, and may be negative, zero or subnormal.

**States.** Each step `t = 0 .. S - 1` has a state `s` of 15 bits.

- TQ2_T: `s = (q[t - 1] << 8 | q[t]) & 0x7fff`, where step 0 takes `q[31]` for `q[-1]`.
- The others: bit `i` of the ring is bit `i % 8`, counted from the lowest, of `q[i / 8]`, and after the last bit follows bit 0. The state is
  the 15 bits from bit `(S - 1 - t) K` on, the first of them the lowest. So the last step begins at bit 0, and the first steps
  reach over the end of the ring.

**Codebook.** With `C[2048][2]` the points of [`gyro_codebook.py`](gyro_codebook.py), float16 numbers up to 3.984375,

```
h = s * 0x9E3779B1  modulo 2^32
p = C[h >> 21]                                     the first two weights
r = C[h >> 10 & 2047]                              the next two; TQ2_T, TQK6 and TQK7 only

w = d p[0], d p[1], d r[0], d r[1]                 weights 4 t .. 4 t + 3 of the block
w = d p[0], d p[1]                                 weights 2 t, 2 t + 1 of the block: TQP5, TQP6, TQP7
```

float32 holds the product of two float16 numbers exactly.

## Operations

### `decode`: `W` -> `w`

The weights as float32, all exact. (The sign of a zero is not looked at.)

### `mul`: `W, x` -> `y`

```
y[t][i] = sum over j of  w[i][j] x[t][j]
```

with float32 activations. An implementation computes with about float32 precision and may order the sums as it likes.

### `mul_f16`: `W, x` -> `y`

`mul` with each activation rounded to the nearest float16, ties to even, for matrix instructions that multiply float16 numbers. The
weights stay exact: an implementation multiplies by the codebook's own numbers and applies `d` to the sums. **Every `|x[j]|` must be below
65520.** On the test data the rounding gives an error of 0.02% to 0.07% (relative L2
error of a token).

### `mul_q8`: `W, x` -> `y`

The same with rounded activations and a rounded codebook, so that a CPU's 16-bit integer instructions can form the sums. The
activations are rounded as in `mul_q8` of the
[ggml matrix product](../quantized-matmul/SPEC.md): for each 32 columns of a token, in float32 arithmetic,

```
a = max |x[j]| / 127
x'[j] = f16(a) * round(x[j] * (1 / a))             halves away from zero; all 0 if a is 0
C'    = round(C * 8192) / 8192                     halves away from zero
y     = W' x'                                      W' as W above, with C' for C
```

`f16(a)` is rounded to the nearest float16, ties to even. **Every `|x[j]|` must be below 8.3e6**, where `f16(a)` becomes infinite.
Nearly all of the error comes from the activations: on the test data 0.6% to 1.6% (relative L2 error of a token) against 0.002%
from the codebook.

### `mul_q8x1`: `W, x` -> `y`

The same in 8 bits, for the 8-bit dot products and tensor cores of a GPU. For each 32 columns of a token, in float32
arithmetic,

```
a = max |x[j]|
x'[j] = (a / 127) * round(x[j] * (127 / a))        halves to even; all 0 if a is 0
C'    = round(C * 127 / 3.984375) * 3.984375 / 127
y     = W' x'
```

`a / 127` stays float32. This is **a less accurate operation** than `mul_q8`: the codebook alone gives an error of 0.8% to 1.7% on the
test data, about as much as the activations do.

The products and sums of the two rounded operations are to have about float32 precision, in any order.

## What other programs do

Strata at `464a7bde8c67` computes `mul_q8` on the CPU, `mul_q8x1` with CUDA and HIP, `mul` for few tokens with Metal, and for
prompts with Metal `mul_f16` with the weights rounded to float16 as well. Its GPU kernels round `a / 127` to float16 where they are fed by the
kernels for few tokens. A model therefore gives slightly different numbers on each of them.
