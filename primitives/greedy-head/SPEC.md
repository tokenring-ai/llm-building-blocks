# Greedy head

The token with the largest logit, without its logit and without the others. The output matrix of a
model (the "LM head") has a row for each token of the vocabulary, often 100,000 to 250,000 of them,
and greedy decoding only asks which row has the largest product with the last hidden state. Checking a
drafter's tokens greedily asks the same for several positions at once.

An implementation may skip rows, but only rows it has proved cannot win. That is the point of the
primitive: a cheap bound on every logit, then the exact product of the few rows that are left. A method
that can miss the winner (a shortlist, an approximate search) is not an implementation of it.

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

`k` is the width of the hidden state, `n` the number of rows, `m` the number of tokens. Nothing is
changed in place. Everything is finite.

Parameters: `m`, `n`, `k`, and `type`, ggml's number of the matrix's format: 8 `Q8_0`, 12 `Q4_K`, 13
`Q5_K`, 14 `Q6_K`. [Block-quantized matrix product](../quantized-matmul/SPEC.md) describes their blocks.
`k` must be a multiple of 256, or of 32 for `Q8_0`. `argmax_f32` has `type` 30, `BF16`, whose rows are `k`
numbers of 2 bytes, each the upper half of a float32; any `k`. (`data` and `peak` only shape the test data.)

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

## What counts as correct

Two rows can be so close that float32 sums cannot tell them apart, so a row whose exact product is
smaller than the largest by no more than `1e-6` of `sum over j of |W[r][j]| |x[t][j]|` (of the largest's
row) is accepted. Among rows with equal bytes only the lowest is, since their sums are equal in any
arithmetic. A token that is all zero makes every row equal and has the result 0.

## Preparing the matrix

An implementation may make its own copy of the matrix beforehand, once for each model. The
benchmarks do not time that. How much memory the copy takes belongs in `requires` of its `impl.json`.

## Speed depends on the data

How many rows a bound leaves depends on how far the winner stands out. The benchmarks therefore have
`peak`, the cosine between a token's hidden state and the row planted as its winner. The other rows are random.
With `peak` 0 there is no planted winner and a bound rules out little. That is the worst case. Measure with your model's own
hidden states before you rely on a time.
