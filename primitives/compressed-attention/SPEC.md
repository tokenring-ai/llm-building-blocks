# Compressed attention

Attention whose older positions are pooled, block by block, into single rows. A token reads the last
positions one by one (the window) and, of the older ones, compressed rows: all of them, or the best few by
an index. DeepSeek-V4 and V4.1 keep long contexts this way. Two things make it unlike other attention:

- **One row is both key and value, and all heads share it.** The cache is `[rows][dim]`, where `dim` is
  the size of one head, not `heads` times that.
- **Every head has a sink**: a learned logit that takes part in the softmax and brings no value.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

A layer uses the operations in this order:

1. When a block of `ratio` positions is complete, `pool` makes its compressed row. The same operation,
   on other projections, makes the block's index key.
2. An index picks compressed rows for each token. **Scores and picks are the operations `score` and `select` of
   [sparse-attention-index](../sparse-attention-index/SPEC.md)**, with compressed rows in place of positions and
   `visible` the number of complete blocks; they are not repeated here. `score_bf16` is a faster score with
   rounded inputs. `candidates` narrows the choice first; only V4.1 does that.
3. `attend` reads the window and the picks. `attend_bf16` is the same with a rounding that suits
   matrix units.

Outside: the linear projections, the norm of queries and window rows, the rotary embedding of both, writing
rows into the cache, and the output projection.

## Conventions

Tensors are row-major and contiguous. `m` is the number of new tokens. A **turn** is a pair (cos, sin).
"The last `rot` columns turned" means: columns `dim - rot + 2i` and `dim - rot + 2i + 1` hold a pair (a, b)
that becomes `(a cos - b sin, a sin + b cos)` with turn `i`; **turned back** uses `-sin`. `rot` is even, from
0 to `dim`. `ceil(a / b)` is the quotient rounded up. Every float input is finite unless said otherwise.

## `pool`: `v, g, norm, turn` -> `c`

| Tensor | Type and shape | |
|---|---|---|
| `v` | float32 `[(before + blocks) * ratio][width]` | a row for each position, `width = dim * (1 + overlap)` |
| `g` | float32, the same shape | gates; a position's bias inside its block is already added |
| `norm` | float32 `[dim]` | the weight of the RMS norm |
| `turn` | float32 `[blocks][rot / 2][2]` | the rotary embedding of each block's position |
| `c` | float32 `[blocks][dim]` | |

Every column has its own softmax over the rows of a block:

```
x[d] = sum over rows r of w[r][d] * V[r][d],    w[r][d] = exp(G[r][d]) / sum over rows s of exp(G[s][d])
c    = x / sqrt(mean over d of x[d]^2 + eps) * norm,   then its last rot columns turned
```

- `overlap = 0`: `V`, `G` are the block's `ratio` rows of `v`, `g`.
- `overlap = 1`: they are `2 * ratio` rows: **the first `dim` columns of the previous block's rows, then the last
  `dim` columns of its own**. `before = 1` says that `v` and `g` start with the `ratio` rows of the block
  before the first result; `before = 0`, that there is no such block, and the first result pools its own rows only.
  `before` must be 0 without overlap.

Gates may differ by any amount: subtract the column's largest before the exponential. A block of zeros gives zeros.
Parameters: `blocks`, `ratio`, `dim`, `overlap`, `before`, `rot`, `eps`.

## `candidates`: `scores, visible` -> `mask`

| Tensor | Type and shape | |
|---|---|---|
| `scores` | float32 `[m][n]` | of each compressed row; may hold NaN and infinities |
| `visible` | int32 `[m]` | token `t` sees rows `0 .. visible[t] - 1`; from 0 to `n` |
| `mask` | uint8 `[m][n]` | 1: may be picked |

The rows a token sees are cut into groups of `size`, the last one possibly shorter. A group's value is its best score,
where NaN counts as -infinity; **the last group's is +infinity**. The `top` groups of the highest value are chosen, never one
of value -infinity, and the mask is 1 on their rows and 0 elsewhere, also beyond `visible`.

Which of several groups with equal values is chosen is free. The mask of a row whose own score is NaN or
-infinity is free too (below `visible`), since nothing can pick it. To use the mask, set the scores to -infinity where it is 0
and call `select`. Parameters: `m`, `n`, `top`, `size`.

## `score_bf16`: `q, w, keys, visible` -> `scores`

`score` of sparse-attention-index with the same tensors and shapes, but queries and keys rounded first:

```
scores[t][j] = scale * sum over h of w[t][h] * max(bf16(q[t][h]) . bf16(keys[j]), 0)     for j < visible[t]
scores[t][j] = -infinity                                                                 otherwise
```

`bf16` rounds to the nearest bfloat16, halves to even. `w`, the products and the sums are not rounded.
Parameters: `m`, `n`, `heads`, `dim`, `scale`.

## `attend`: queries and the cache -> `y`

| Tensor | Type and shape | |
|---|---|---|
| `q` | float32 `[m][heads][dim]` | after norm and rotary embedding |
| `sink` | float32 `[heads]` | a logit; -infinity: this head has none |
| `kv` | `type` `[cap][dim]` | the window: **position `p` is in row `p % cap`** |
| `ckv` | `type` `[blocks][dim]` | compressed rows |
| `span` | int32 `[m][2]` | the first and the last position token `t` reads; last < first: none |
| `picks` | int32 `[m][k]` | the compressed rows it reads, in entries `0 .. count[t] - 1`; others are ignored |
| `count` | int32 `[m]` | from 0 to `k` |
| `turn` | float32 `[m][rot / 2][2]` | the rotary embedding of the token's position |
| `y` | float32 `[m][heads][dim]` | |

```
R        = rows of the window, from position span[t][0] to span[t][1], then rows picks[t][0], picks[t][1], ... of ckv
s[r]     = scale * q[t][h] . R[r]
y[t][h]  = sum over r of exp(s[r]) * R[r] / (exp(sink[h]) + sum over r of exp(s[r])),  then its last rot columns turned back
```

The turn back is there because the values carry the rotary embedding of their positions: they are the keys.
A token with no rows gives zeros, sink or none. Logits may be far outside the range of `exp`, so
subtract the largest, sink included. Rows that no token reads may hold anything, NaN too.

`type` is a number of ggml: 0 float32, 1 float16, 30 bfloat16 (both as uint16 bits), 8 Q8_0. For Q8_0 each cache tensor
is two: `kv_codes` uint8 `[cap][dim]` (int8 bits) and `kv_scales` uint16 `[cap][dim / 32]` (float16 bits); a value is its
code times the scale of its 32 columns. `encode` of [kv-cache-quant](../kv-cache-quant/SPEC.md) writes them. `ckv` is the same.

Parameters: `m`, `heads`, `dim`, `cap`, `window` (no token reads more positions; at most `cap`), `blocks`, `k`, `type`,
`rot`, `scale`.

Tokens written in one batch need `cap >= window + m - 1`, or the last would overwrite what the first reads.
A causal token at `p` has the span `max(0, p - window + 1), p`. Tokens that see each other, as in a block of
drafts, all have the same span.

## `attend_bf16`

The tensors of `attend`, one more parameter, `parts`, and an exact definition of what is rounded, so that a tile of 16 rows can go
through a matrix unit:

- `q' = bf16(float32(q * float32(scale)))`, `R' = bf16(R)`, `s[r] = q' . R'[r]`.
- The rows are cut into tiles of 16, in the order above. The tiles are walked in order with the running maximum `M`
  of the logits, this tile's included, and the row `r` of a tile has the weight `e[r] = exp(s[r] - M)`.
- In the numerator, a weight is `bf16(e[r])`. **In the denominator it is `e[r]`, unrounded.** When `M` grows, the sums so far
  are multiplied by `exp(old M - new M)`, unrounded.
- `parts = 0`: one walk; `M` starts at the sink. `parts >= 1`: each part has `ceil(tiles / parts)` tiles (the last ones fewer or none) and
  is a walk of its own that starts from nothing, without the sink. Then the parts and the sink are joined with unrounded weights.

`parts` changes which maximum a weight is rounded against, so results differ in the last bits of a bfloat16 (about 1e-3), and none is
more right than another. It lets one token use a whole GPU.

## Accuracy

The bounds are in [`cases.py`](cases.py), with the code that measures. All errors are of float32 results against
the float64 reference, and the worst block, position or head counts, never an average.

| Operation | Error |
|---|---|
| `pool` | L2 of a block's error, over the L2 size its terms have before they cancel |
| `candidates` | the choice is right or it is not, with the freedom above |
| `score_bf16` | as `score` of sparse-attention-index: over the largest magnitude the score could have |
| `attend` | relative L2 of a head's error, over 1 + its largest logit: a logit of 50 has 50 times the rounding error, and the softmax passes it on. A head whose sink takes nearly everything is measured against 2^-20 of a row. |
| `attend_bf16` | the same, against the definition above. A weight so near the middle of two bfloat16 numbers that float32 logits cannot tell may round either way. |

Thousands of equal weights added one by one in float32 all round the same way, and the sum drifts. The
implementations add small groups first, or keep the lost part.

## Published models

| | DeepSeek-V4-Flash, V4-Pro | DeepSeek-V4.1-Flash |
|---|---|---|
| layers | `ratio` 4 with an index, 128 without, or no compression | `ratio` 1 or 2 with an index, or no compression |
| `pool` | `overlap = 1` for `ratio` 4, else 0; a learned bias for each place in a block; `eps` 1e-6 | `overlap = 0`, no bias, `eps` 1e-20 |
| index keys | a second `pool` with its own projections | made from the compressed row before its turn (`rot = 0`) |
| index | 64 heads of 128, `k` 512 (Flash) or 1,024 (Pro) | 32 heads of 128, `k` 512; `candidates` with `size` 8, `top` 2,048 |
| attention | 64 (Flash) or 128 (Pro) heads of 512, `rot` 64, window 128, `scale = 512^-0.5` | 64 heads of 512, the same |
| position of a compressed row | its block's first | the same |

- Checked against the code that DeepSeek publishes with the weights (MIT): `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro` and
  `DeepSeek-V4.1-Flash` on Hugging Face. V4.1's drafting layers use `attend` with one span for the whole draft.
- That code rounds activations and index vectors to small floats, and turns the index's vectors with a Hadamard
  matrix first. Neither is reproduced here.
- Other models that compress their history differ in the pooling, the sink or the shared rows. They are not covered.
