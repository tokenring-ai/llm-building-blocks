# Matrix product with float weights

A weight matrix of float32, float16 or bfloat16 numbers, as a checkpoint stores it, multiplied by
float32 activations: the linear layers of a model that is not quantized, and the layers that a
quantized checkpoint leaves alone. Two more operations first round the activations to one or two
bfloat16, the type that the matrix units of CPUs and GPUs take.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement. It was
checked against PyTorch 2.16 (its reading of the three types, its conversion to `bfloat16` and its
product in float64).

## Shapes

`n` rows (outputs), `k` columns (inputs), `m` tokens. Any `n`, `k` and `m` from 1 on. Everything is
row-major, little-endian and without padding; nothing is changed in place.

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8, the bytes of `[n][k]` numbers | the weights |
| `x` | float32 `[m][k]` | activations |
| `y` | float32 `[m][n]` | the result |

Parameters: `m`, `n`, `k` and `type`, which has ggml's numbers as in
[`quantized-matmul`](../quantized-matmul/SPEC.md):

| `type` | | A weight | safetensors | GGUF |
|---|---|---|---|---|
| 0 | float32 | 4 bytes, IEEE binary32 | `F32` | `F32` |
| 1 | float16 | 2 bytes, IEEE binary16: 11 significant bits, up to 65504, steps of 2^-24 below 2^-14 | `F16` | `F16` |
| 30 | bfloat16 | 2 bytes, the upper half of a float32: 8 significant bits, float32's range | `BF16` | `BF16` |

(The parameters `spread`, `peak`, `gain`, `bad` and `ties` only shape the test data.)

An implementation may put the weights in another order for its own use. If it does so within the
call, that is part of its time. If it wants them so beforehand, that is a step of its own, with its
own function and its own time.

## Operations

### `mul`

```
y[t][r] = sum over j of w[r][j] * x[t][j]
```

with the activations as they are, whatever their size: they may be larger than 65504, where float16
ends. An implementation computes with about float32 precision and may order the sums as it likes. It
may split an activation into several numbers of a smaller type as long as together they hold
float32's digits: three bfloat16 do, each the nearest to what the ones before leave.

### `mul_bf16`

```
y[t][r] = sum over j of w[r][j] * bf16(x[t][j])
```

`type` 30 only. `bf16(v)` is the bfloat16 nearest to `v`, **halves to the one with the even
mantissa**: `v = 1 + 2^-8` gives 1, `v = 1 + 3 * 2^-8` gives `1 + 2^-6`. Every activation is rounded, those in the
last, odd columns too, and for every `m`, so that the result does not depend on how many tokens go
together. The products and the sums are not rounded to bfloat16: they are as precise as `mul`'s.

### `mul_bf16x2`

```
h = bf16(x[t][j])
y[t][r] = sum over j of w[r][j] * (h + bf16(x[t][j] - h))
```

`type` 30 only. Two bfloat16 for an activation. The difference is exact in float32. Together they hold
16 of its 24 bits or more.

These two are **other operations**, not faster ways to compute `mul`. On the test data (4096 x 4096) rounding to
one bfloat16 changes the result of the median token by 0.16%, to two by 0.0002%; an implementation of `mul`
must stay below 1e-6.

## Special values

| | |
|---|---|
| Subnormal weights of `type` 1 | are used at their value |
| Numbers below 2^-126 in size | An operation may take as zero: a weight, an activation, one of the numbers an activation is split into or rounded to, and a product, if it is smaller than that. (The bfloat16 instructions of x86 CPUs do.) So `mul` may lose the last digits of activations below 2^-102 |
| A NaN or an infinity in row `r` of `W` | `y[t][r]` is NaN or an infinity for every `t`, even where the activation is zero. Which of the two is open |
| A NaN or an infinity in token `t` of `x` | `y[t][r]` is NaN or an infinity for every `r`, the same way |
| All other outputs | are what they would be without it |
| Finite activations from 2^128 - 2^119 on | round to infinity as bfloat16. `mul_bf16` and `mul_bf16x2` take them as infinite; for `mul` the input must not have them |
| Sums | the caller's numbers are such that no partial sum, in any order, exceeds float32's range |

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error, each output
first divided by the length of its row of `W`, so that rows of small weights count as much as rows
of large ones. An output must be finite exactly where the reference's is. The bounds are in
[`cases.py`](cases.py). They are close to what the implementations reach, and **a plain float32 sum over all columns
does not always meet them**: with one activation 100,000 times larger than the others it reaches
4e-6. New sums every 256 columns, added together at the end, do meet them.

Some matrix units cut their sums off instead of rounding them (the tensor cores of NVIDIA's GPUs do). Those errors
all point the same way and grow with the number of columns: one sum over 2048 to 6144 columns was off by
2e-6 to 7e-6. A new sum every 64 columns, added to the total in ordinary float32, was enough, but not for
matrices of fewer than 16 rows: there, what is cut off within a single instruction can show.

The measure is of the whole row: it does not show an error in a small output beside large ones.
Where a row of `W` and a token nearly cancel, no float32 sum is accurate in that output alone.


## Speed

The recorded times are for one matrix multiplied again and again. Those here have 32 to 192 MB. On the
RTX PRO 6000 that is on both sides of its 128 MB L2 cache: 4096 x 4096 fits, and **a model that walks through
all its matrices for each token will not find it there**. With one token or a few, the time is then that of
reading the matrix from memory, whatever the operation. The CPU reads most of these matrices from memory in any case.

For batches with bfloat16 weights, `mul` costs 1.4 to 3 times as much as `mul_bf16` from 16 tokens on: both implementations
then multiply three bfloat16 for each activation. For float32 and float16 weights they have no such units, and from 64 tokens
on `mul` takes 5 to 10 times as long with these as `mul_bf16` does.

**On an NVIDIA Thor the times at 4096 x 4096 have two levels**, up to 2.5 times apart, and one program stays on one of them for a
given case. That matrix is about as large as the card's cache, and the level probably follows from where it lies in memory. In eight
runs of `cuda-tcgen05`, in microseconds: `mul` with one activation 39 to 41 twice and 100 to 105 six times; `mul_bf16` with 4
activations 41 or 42 four times and 135 to 142 four times; with 256 the spread was 5% (`mul`) to 17%. The recorded times are from
one run. Compare implementations there over several runs, or with a larger matrix.
