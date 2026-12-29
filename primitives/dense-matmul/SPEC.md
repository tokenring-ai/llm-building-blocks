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

(The parameters `spread`, `peak`, `gain`, `bad`, `ties`, `idle` and `lift` only shape the test data.)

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
float32's digits: three bfloat16 do, each the nearest to what the ones before leave. So do two float16, if groups of
activations are first multiplied with a power of two that brings the largest of a group near the top of float16's range.
But an activation far below the largest of its group loses digits then, which counts where the largest one meets only zeros
among the weights. With one of 10^12 among ordinary ones results were off by 0.0001 to 0.001, and in a `mul_bf16` whose one float16 holds the 8 bits,
but not the range, by half. The implementations that split activations so therefore look for groups in which most numbers lose digits, and compute
such a token again in float32. `rocm-wmma` and `vulkan-tr-infer` do so only if no more than 8 numbers of the group (64 or 128) reach a 32nd of its largest: what this gives up is groups with more huge activations than that, all
meeting only zeros, where the others still lose digits. Without the limit a batch in which half of the activations are nearly nothing took up to 8 times as long,
and one in which nine of ten are still takes up to 8 times as long; the results are right.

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

Cooperative matrices of Vulkan have the same trait on an RTX 4070. `vulkan-tr-infer` adds up 16 columns at a time there, and not 64, where that is not slower. In the
tests whose results that changed the largest error fell from 7.9e-7 to 4.6e-7, and the errors to 0.70 of what they were in the geometric mean; `mul` became 7 to 15% faster
from 65 tokens on. `mul_bf16` would be up to 5% slower with it from 65 tokens on, and `mul` up to 8% with 33 to 64, so these still add up 64, and the largest error of
`mul_bf16` is still 6.6e-7. On a Radeon 8060S sums of 16 columns are 8 to 43% slower than those of 64, which it keeps.

The measure is of the whole row: it does not show an error in a small output beside large ones.
Where a row of `W` and a token nearly cancel, no float32 sum is accurate in that output alone.


## Speed

The recorded times are for one matrix multiplied again and again. Those here have 32 to 192 MB. On the
RTX PRO 6000 that is on both sides of its 128 MB L2 cache: 4096 x 4096 fits, and **a model that walks through
all its matrices for each token will not find it there**. With one token or a few, the time is then that of
reading the matrix from memory, whatever the operation. The CPU reads most of these matrices from memory in any case.

For batches with bfloat16 weights, `mul` costs 1.4 to 3 times as much as `mul_bf16` from 16 tokens on: `cpu-tr-infer` and `cuda-tr-infer`
then multiply three bfloat16 for each activation. For float32 and float16 weights they have no such units, and from 64 tokens
on `mul` takes 5 to 10 times as long with these as `mul_bf16` does.

**On an Apple M5** float16 and bfloat16 numbers can be multiplied with each other, and `metal-tensor-ops` makes two float16 of an activation.
M5 Ultra with 80 GPU cores, microseconds, two float16 / what the same implementation took before, with three bfloat16 or, for up to 8 tokens
(32 with bfloat16 weights), float32 activations (quotient); in turns in one process, the median of 9 rounds:

| `n` x `k` | Weights | 1 token | 4 tokens | 8 tokens | 16 tokens | 64 tokens | 256 tokens | 1,024 tokens |
|---|---|---|---|---|---|---|---|---|
| 512 x 576 | bfloat16 | 4.0 / 4.0 (1.00) | 4.9 / 5.0 (1.02) | 13.8 / 13.7 (0.99) | 11.1 / 10.9 (0.98) | 14.6 / 19.6 (1.34) | 17.6 / 23.3 (1.32) | 25.6 / 40.7 (1.59) |
| 512 x 576 | float16 | 3.9 / 4.0 (1.03) | 4.7 / 4.8 (1.02) | 6.8 / 6.9 (1.01) | 15.0 / 19.8 (1.32) | 15.0 / 20.0 (1.33) | 17.4 / 23.2 (1.33) | 25.5 / 40.9 (1.60) |
| 2560 x 2560 | bfloat16 | 10.1 / 10.1 (1.00) | 14.5 / 14.5 (1.00) | 20.2 / 20.0 (0.99) | 20.2 / 20.0 (0.99) | 33.5 / 40.9 (1.22) | 106 / 148 (1.39) | 276 / 364 (1.32) |
| 2560 x 2560 | float16 | 10.0 / 10.0 (1.00) | 14.0 / 13.9 (0.99) | 20.0 / 22.9 (1.15) | 21.3 / 26.4 (1.24) | 32.8 / 39.7 (1.21) | 107 / 146 (1.37) | 277 / 365 (1.32) |
| 4096 x 4096 | bfloat16 | 19.8 / 19.7 (0.99) | 28.1 / 28.0 (1.00) | 30.4 / 32.7 (1.08) | 33.4 / 33.6 (1.01) | 57.7 / 75.5 (1.31) | 178 / 276 (1.55) | 718 / 1,049 (1.46) |
| 4096 x 4096 | float16 | 19.5 / 19.4 (0.99) | 27.7 / 27.7 (1.00) | 30.7 / 47.6 (1.55) | 32.9 / 44.3 (1.35) | 57.1 / 75.4 (1.32) | 191 / 256 (1.34) | 718 / 1,032 (1.44) |
| 2560 x 9728 | bfloat16 | 28.5 / 28.4 (1.00) | 45.3 / 45.1 (1.00) | 42.4 / 47.6 (1.12) | 45.4 / 46.4 (1.02) | 80.3 / 107 (1.33) | 283 / 571 (2.02) | 1,094 / 1,481 (1.35) |
| 2560 x 9728 | float16 | 27.8 / 27.8 (1.00) | 43.8 / 44.0 (1.00) | 43.0 / 86.0 (2.00) | 45.6 / 64.6 (1.42) | 80.9 / 106 (1.32) | 288 / 582 (2.02) | 1,129 / 1,402 (1.24) |
| 12288 x 4096 | bfloat16 | 60.2 / 60.2 (1.00) | 72.5 / 72.2 (1.00) | 98.8 / 105 (1.06) | 103 / 113 (1.09) | 181 / 242 (1.34) | 619 / 842 (1.36) | 2,180 / 3,136 (1.44) |
| 12288 x 4096 | float16 | 58.1 / 58.1 (1.00) | 72.4 / 71.2 (0.98) | 91.4 / 132 (1.45) | 102 / 135 (1.33) | 182 / 244 (1.34) | 632 / 851 (1.35) | 2,231 / 3,121 (1.40) |

With 1 and 4 tokens nothing changed: a row is multiplied in float32 there. With smaller matrices or fewer tokens bfloat16 weights still meet float32
activations, because two numbers are more to read than one: up to 16 tokens below 2^24 weights, up to 32 below 2^22. The quotient of 2.0 with 2560 x 9728 and 256 tokens is partly from
another cut of the columns: more than 1,024 simdgroups, but not twice as many, had left most of the GPU idle at the end.
Tiles where more than three quarters of 128 activations are below 2^-17 of the largest are multiplied again with the float32 activations, because two float16 would lose
digits. If that is so in every token, 4096 x 4096 takes 2.4 to 2.9 times as long with 64 and 256 tokens; one such token among them costs up to 2%.

**What it costs to compute tokens again in float32**, where activations are split into float16 (see `mul`): looking for such tokens takes up to 2% of the
time of a small matrix (512 x 576, 10 to 60 microseconds) and less than 1% of a large one, but up to 9% for 16 tokens of bfloat16 of 4096 x 4096 with `vulkan-tr-infer` on the Radeon 8060S. If all of 64 tokens have to be computed again, a bfloat16 matrix of 2560 x 9728 takes
10 times as long with `rocm-wmma` on a Radeon 8060S, and 3.7 times (the same GPU) or 3.5 times (RTX 4070) with `vulkan-tr-infer`.

**On an NVIDIA Thor the times at 4096 x 4096 have two levels**, up to 2.5 times apart, and one program stays on one of them for a
given case. That matrix is about as large as the card's cache, and the level probably follows from where it lies in memory. In eight
runs of `cuda-tcgen05`, in microseconds: `mul` with one activation 39 to 41 twice and 100 to 105 six times; `mul_bf16` with 4
activations 41 or 42 four times and 135 to 142 four times; with 256 the spread was 5% (`mul`) to 17%. The recorded times are from
one run. Compare implementations there over several runs, or with a larger matrix.
