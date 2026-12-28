# Greedy head

The token with the largest logit, without its logit and without the others. The output matrix of a
model (the "LM head") has a row for each token of the vocabulary, often 100,000 to 250,000 of them,
and greedy decoding only asks which row has the largest product with the last hidden state. Checking a
drafter's tokens greedily asks the same for several positions at once.

An implementation may skip rows, but only rows it has proved cannot win. That is the point of the
primitive: a cheap bound on every logit, then the exact product of the few rows that are left. A method
that can miss the winner (a shortlist, an approximate search) is not an implementation of it.

The same bound serves sampling with `min_p`, which asks for every token that is at least `min_p` times as likely as the likeliest:
`within_f32` returns those rows and their logits.

There is no paper. The operation is an ordinary matrix product and an argmax;
[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

| Tensor | Type and shape | |
|---|---|---|
| `W` | uint8 `[n][row bytes]` | the matrix's bytes, exactly as in the GGUF file |
| `xq` | int8 `[m][k]` | the hidden states as 8-bit codes, -127 to 127 |
| `xd` | uint16 `[m][k / 32]` | the bits of a float16 scale for every 32 codes; finite, not negative |
| `x` | float32 `[m][k]` | `argmax_f32`: the hidden states, in place of `xq` and `xd` |
| `row` | int32 `[m]` | the result: a row number for each token |
| `gap` | float32 `[m]` | `within_f32`: how far below the largest logit a row may be; finite, not negative |
| `count` | int32 `[m]` | `within_f32`, a result: how many rows that are |
| `row`, `logit` | int32 and float32 `[m][most]` | `within_f32`, results: the rows' numbers and logits |

`k` is the width of the hidden state, `n` the number of rows, `m` the number of tokens. Nothing is
changed in place. Everything is finite.

Parameters: `m`, `n`, `k`, and `type`, ggml's number of the matrix's format: 8 `Q8_0`, 12 `Q4_K`, 13
`Q5_K`, 14 `Q6_K`. [Block-quantized matrix product](../quantized-matmul/SPEC.md) describes their blocks.
`k` must be a multiple of 256, or of 32 for `Q8_0`. `argmax_f32` has `type` 30, `BF16`, whose rows are `k`
numbers of 2 bytes, each the upper half of a float32; any `k`. `within_f32` has `most` too, the room for a token's rows, at least 1.
(`data`, `peak`, `gap` and `rows` only shape the test data.)

## Operations

### `argmax`

```
x[t][j]   = float16(xd[t][j / 32]) * xq[t][j]
y[t][r]   = sum over j of W[r][j] * x[t][j]
row[t]    = the lowest r with y[t][r] = max over r of y[t][r]
```

The 8-bit codes are part of the input, not a choice of the implementation: they are what `mul_q8` of
the block-quantized matrix product makes of float32 activations with `Q8_0` weights, and what
llama.cpp's CUDA kernels use for all of these formats. Rounding them otherwise is another operation.

### `argmax_f32`

```
y[t][r]   = sum over j of W[r][j] * x[t][j]
row[t]    = the lowest r with y[t][r] = max over r of y[t][r]
```

For a head that is not quantized: `BF16` weights and the hidden states as they are. The weights are finite,
and those that are not zero are normal numbers (at least 2^-126 in size).

An implementation that packs the exponents more tightly may refuse a matrix whose weights differ too much
in size. It must do so while it prepares the matrix, before it has changed it, and `requires` of its
`impl.json` must name the limit. In the test data the weights of each 64 rows (from a multiple of 64 on)
that are not zero have exponents no more than 37 apart.

### `within_f32`

```
y[t][r]        = sum over j of W[r][j] * x[t][j]
in[t]          = the rows r with y[t][r] >= (max over r of y[t][r]) - gap[t], in ascending order
count[t]       = how many those are
row[t][i]      = in[t][i]            for i < count[t], if count[t] <= most
logit[t][i]    = y[t][in[t][i]]      likewise
```

`W` and `x` are those of `argmax_f32`. What `row` and `logit` hold elsewhere means nothing.

**`min_p` and the temperature.** A token's probability is `softmax(y / T)`, so a token is at least `min_p` times as likely as the
likeliest one exactly if its logit is at least the largest plus `T * ln(min_p)`. Hence `gap = -T * ln(min_p)`: one number in logits,
whatever the temperature. A sampler that applies `min_p` before the temperature uses `T = 1`. A model that multiplies its logits by a positive
constant divides `gap` by it and multiplies the results. `min_p` 1 is `gap` 0: the winner, and every row that equals it. `min_p` 0
keeps every row; it is no gap, since `gap` is finite, but a gap larger than any difference of two logits does the same.

**Too many rows.** If more than `most` rows belong, `count` is their number all the same, and the caller sees from it that nothing
was listed. An implementation may not cut the list and say nothing, nor stop counting.

**The order** is that of the rows, not of the logits: it does not change if a logit's last bit does, and a draw from
the cumulative probabilities is the same on every run.

## What counts as correct

Two rows can be so close that float32 sums cannot tell them apart, so a row whose exact product is
smaller than the largest by no more than `1e-6` of `sum over j of |W[r][j]| |x[t][j]|` (of the largest's
row) is accepted. Among rows with equal bytes only the lowest is, since their sums are equal in any
arithmetic. A token that is all zero makes every row equal and has the result 0.

For `within_f32`, let `s[r]` be `sum over j of |W[r][j]| |x[t][j]|`.

- A row whose exact product is on the wrong side of `max - gap` by no more than `1e-6` of the larger of `s[r]` and the winner's `s` may be
  in the list or not: both products are sums in float32, and no float32 sum decides it. (Rounding `max - gap` once to float32 costs no more
  than one of the products does, because the row's product is next to it.) Every other row must be on its right side.
- Rows with equal bytes are all in the list or none is. There is always at least one row. If all products are exactly 0, all rows are in.
- The rows are in ascending order, without repetition.
- If `count` is larger than `most`, it may differ from the exact number only by rows that may be in or not.
- A logit is off by no more than `1e-6` of its row's `s`. That is the same unit: relative to the logit itself no bound could hold, since the
  terms may cancel. The CUDA kernels here reach 2.6e-7 in the tests.

## Preparing the matrix

An implementation may make its own copy of the matrix beforehand, once for each model. The
benchmarks do not time that. How much memory the copy takes belongs in `requires` of its `impl.json`.

## Speed depends on the data

How many rows a bound leaves depends on how far the winner stands out. The benchmarks therefore have
`peak`, the cosine between a token's hidden state and the row planted as its winner. The other rows are random.
With `peak` 0 there is no planted winner and a bound rules out little. That is the worst case. For `within_f32` they also have `gap`: 3 is
`min_p` 0.05 at temperature 1, and the tokens have 3, 1.5, 6 and 0.3 in turn. At `peak` 0.4 only the winner is that close. At 0.15 and 0 it
depends on the token: from one row to nearly all of them, which is more than `most`. Measure with your model's own
hidden states before you rely on a time.

For `argmax` with `Q6_K` there are two CUDA kernels, and which is faster depends on that and on the number of tokens. Microseconds on an RTX PRO 6000
Blackwell Max-Q, `n` 248,320 and `k` 2,048; the last column is `mul_q8` of the [block-quantized matrix product](../quantized-matmul/SPEC.md)'s
`cuda-codes` and an argmax over all logits:

| `m` | `peak` | `cuda-strips-split` | `cuda-strata` | full product |
|---|---|---|---|---|
| 1 | 0.4 | 169 | 222 | 327 |
| 1 | 0.2 | 196 | 223 | 328 |
| 1 | 0.15 | 426 | 245 | 328 |
| 1 | 0 | 429 | 368 | 329 |
| 2 | 0.4 | 345 | 230 | 349 |
| 8 | 0.4 | 1390 | 249 | 529 |

`cuda-strips-split` takes tokens one after the other. It pays for a single token whose winner stands out, or where memory is short: it keeps 4 bytes
a row (1 MB here) beside the matrix, `cuda-strata` a copy of 4.5 bits a weight (286 MB). Rearranging this matrix (417 MB) takes 12 ms with 7 MB of
memory for the time being, and 62 ms with 0.1 MB.

## Splitting a code in two

A kernel that adds up the high bits' part of a product and the low bits' part each for itself gets two sums that may be much larger than the product.
In a row of mostly zero weights they cancel, and what is left is mostly their rounding errors. Such sums may rule a row out, with a margin
for the rounding, but may not decide between two rows. `data` 8 (SPARSE) in [`cases.py`](cases.py) tests this. In `data` 6 and 9 (LOW and LOW3) the winner's
lead is all in its low 2 or 3 bits; with 9 it lies on the bound, so a bound that is only a little too small loses it.
