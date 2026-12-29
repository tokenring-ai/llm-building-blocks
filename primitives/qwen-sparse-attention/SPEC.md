# Qwen's sparse attention

The attention of Qwen4-Exp's full-attention layers (Qwen3.8-Flash-Next, Qwen4-35B-A3B). The text is cut into
blocks of `ratio` positions, and every complete block has one short index key. A token scores the blocks with
a few index queries, takes the best ones up to a budget, adds the incomplete last block, and attends only to
those positions. tr-infer calls it QSA.

The published form is the class `Qwen4ExpTextQSAIndexer` of
[Transformers](https://github.com/huggingface/transformers), `models/qwen4_exp`. This file fixes the
arithmetic and the choice among equal scores. [`reference.py`](reference.py) is the same as code, in float64,
and decides any disagreement.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| project, normalise and rotate the index queries; project the index keys | not here |
| pool the index keys of a block | [described below](#pooling-the-index-keys), no operation |
| score the blocks in float32 | `score` |
| score the blocks after rounding to bfloat16 | `score_bf16` |
| choose blocks and write a list of positions | `select` |
| score in float32 and choose, in one step | `index` |
| attend to the listed positions in float32 | `attend` |
| the same after rounding to float16 | `attend_f16` |
| multiply the output by a sigmoid gate, project it | not here |

`score` is `score` of [`sparse-attention-index`](../sparse-attention-index/SPEC.md) with every head weight and the scale 1.
It is here as well because kernels made for four heads without weights are faster than that one.

The two rounded operations are what fast kernels for prompts compute. They are defined to the last rounding, so
that an implementation of them can be tested as strictly as an exact one. They are not the published
arithmetic: whoever uses one accepts its rounding.

## Shapes

Row-major and contiguous; numbers are little-endian. `m` is the number of new tokens. Blocks are numbered from
the start of the text: block `b` is the positions `b * ratio .. b * ratio + ratio - 1`.

| Tensor | Type and shape | |
|---|---|---|
| `q` (`score`, `score_bf16`, `index`) | float32 `[m][heads][dim]` | index queries, normalised and rotated |
| `keys` | float32 `[blocks][dim]` | one index key a block, shared by all heads |
| `visible` | int32 `[m]` | token `t` sees the positions `0 .. visible[t] - 1` |
| `scores` | float32 `[m][blocks]` | |
| `idx` | int32 `[m][k + ratio - 1]` from `select` and `index`, `[m][k]` in `attend` | positions, ascending, then -1 |
| `q` (`attend`) | float32 `[m][heads][dim]` | queries |
| `k`, `v` | float32 or uint16 `[cap][kv_heads][dim]` | cached keys and values, not in `Q8_0` |
| `k_codes`, `v_codes` | uint8 `[cap][kv_heads][dim]` | the same in `Q8_0`: codes |
| `k_scales`, `v_scales` | uint16 `[cap][kv_heads][dim / 32]` | the same in `Q8_0`: scales |
| `y` | float32 `[m][heads][dim]` | output |

`idx` and `visible` are those of `sparse-attention-index`, and the cache with its types (0 float32, 1 float16,
30 bfloat16, 8 `Q8_0`) is that of [`kv-attention`](../kv-attention/SPEC.md#types-of-a-cache). The parameters
`mixed`, `data`, `run`, `short`, `spread` and `trend` only shape the test data.

## Pooling the index keys

For a complete block `b`, from the raw index keys (projected, neither normalised nor rotated) of its positions:

```
mean      = sum of the ratio raw keys / ratio
pooled    = mean / sqrt(average of mean[c]^2 over c + eps) * weight       an RMS norm with a learned weight
keys[b]   = pooled, turned by the rotary embedding of position b * ratio
```

The order matters: norm and rotation come after the mean, so a cache has to keep raw keys until their block is
complete. A mean and an RMS norm need no kernel of their own.

## Operations

### `score`: `q, keys, visible` -> `scores`

```
scores[t][b] = sum over h of max(q[t][h] . keys[b], 0)       for b < floor(visible[t] / ratio)
scores[t][b] = -infinity                                     otherwise
```

Precision is about float32 and the order of sums is free. Parameters: `m`, `blocks`, `ratio`, `heads`, `dim`. `visible[t]` is at most
`blocks * ratio + ratio - 1`. There is no scale: Transformers divides scores by `sqrt(dim)`, which cannot change a
choice.

### `score_bf16`: `q, keys, visible` -> `scores`

`score` of `q` and `keys` rounded to bfloat16, halves to even. Nothing after the two roundings is rounded on
purpose: products and sums are float32 or better. A subnormal input may count as zero. Parameters as for `score`.

### `select`: `scores, visible` -> `idx`

Token `t` sees `n = visible[t]` positions: `whole = floor(n / ratio)` complete blocks and a tail of
`tail = n mod ratio` positions.

- **If `n <= k + ratio - 1`**, its list is every position it sees.
- **Otherwise** the complete blocks are ranked by score, the best first, and **of equal scores the lower block
  first**. The list is the positions of the first `k / ratio` blocks and the tail.
- With **`fill = 1`** the list is filled up to `k + ratio - 1` positions instead. With
  `places = k + ratio - 1 - tail`, the first `floor(places / ratio)` blocks are listed whole, then the first
  `places mod ratio` positions of the next block in rank, and the tail.

A list is ascending, with -1 up to `k + ratio - 1`. Scores of the complete blocks a token sees must be finite and at
least 0, as `score` makes them; 0 and -0 are equal. Other scores are not read as numbers and may be anything.

Parameters: `m`, `blocks`, `ratio`, `k` (the budget in positions, a multiple of `ratio`, at least `ratio`), `fill`.
The result is unique, so it is compared exactly.

### `index`: `q, keys, visible` -> `idx`

`score`, then `select`. It is an operation of its own because the choice can be made without the exact score of every
block: bounds from a rounded copy of the keys rule most of them out. Such a copy is made once, when a block is complete, so
an implementation may make it before the time is taken. Parameters: those of both.

Scores in float32 may put two blocks of nearly the same score in either order. So more than one list can be right; see
[Accuracy](#accuracy).

### `attend`: `q, k, v, idx` -> `y`

Query head `h` of token `t` uses head `g = h / (heads / kv_heads)` of the cache, rounded down. With `j` over the
positions in `idx[t]` before the first -1:

```
s[j] = scale * sum over c of q[t][h][c] * k[j][g][c]
w[j] = exp(s[j]) / sum over j' of exp(s[j'])
y[t][h][c] = sum over j of w[j] * v[j][g][c]
```

- An empty list gives `y = 0`.
- The largest `s[j]` has to be subtracted before the exponential, or it may overflow.
- Positions on no list may hold anything, NaN included; in the tests they do.
- Precision is about float32 and the order of sums is free. Subnormal float32 numbers may count as zero, subnormal
  float16 ones in a cache may not.

Parameters: `m`, `cap`, `heads` (a multiple of `kv_heads`), `kv_heads`, `dim`, `k` (the width of `idx`), `scale`,
`k_type`, `v_type`. `n`, the length of the text, only shapes the test data.

### `attend_f16`: `q, k, v, idx` -> `y`

`attend` for a cache of float16, with queries and weights rounded to float16. The list is cut into tiles of 16
entries, counted from its start. For one head of one token:

```
f     = float32(scale) * float32(log2(e))                    one float32 product
q'[c] = float16(q[c] * f)                                    a float32 product, then halves to even
s[j]  = sum over c of q'[c] * k[j][c]
M[T]  = the largest s[j] of the tiles 0 .. T
p[j]  = 2^(s[j] - M[T])                                      for j in tile T
P[j]  = float16(p[j])                                        halves to even, subnormals kept
y[c]  = sum over j of P[j] * 2^(M[T(j)] - M[last]) * v[j][c]  /  sum over j of p[j] * 2^(M[T(j)] - M[last])
```

The weights of the numerator are rounded and those of the denominator are not. A weight is rounded relative to
the largest logit *so far*, so the result depends on the order of the list. Everything not marked is computed to
about float32 precision. No `|q'|` may reach 65,520, where float16 ends.

## How models and libraries differ

| Model | index `heads` | index `dim` | `ratio` | `k` | `heads` / `kv_heads` / `dim` |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 4 | 128 | 4 | 2,048 | 24 / 2 / 256 |
| Qwen4-35B-A3B | 4 | 128 | 4 | 2,048 | 16 / 2 / 256 |

`attend` also serves Mistral Large 5, whose sparse attention has one key and value head for all query heads (`heads` / `kv_heads` / `dim`
32 / 1 / 256 in Flash, 16 / 1 / 256 in Nano) and no rotary embedding. It chooses 2,048 single positions with
[`sparse-attention-index`](../sparse-attention-index/SPEC.md), so its lists have `k` places.

- **`fill`.** Transformers and vLLM take `k / ratio` whole blocks and the tail: `fill = 0`. llama.cpp's first version
  took the best `k + ratio - 1` *positions*, the tail among them, which gives a token with a shorter tail some positions of one block
  more; it was changed as a fault later. tr-infer does the same as that first version: `fill = 1`. With `ratio = 4` the two
  lists differ for three tokens in four once a text is longer than `k + ratio - 1`.
- **Ties.** Common: a block that no index query points towards scores exactly 0. Transformers and llama.cpp leave the
  order of equal scores to their top-k function, so they have no fixed answer. The rule here is
  tr-infer's. llama.cpp's first version also left open which positions of the last block were taken; the first ones is tr-infer's choice.
- **Not the same mechanism:** DeepSeek's index scores single positions with learned head weights; MiniMax-M3's
  scores blocks by their best position, for each head of the cache apart.

## Accuracy

- `score` and `score_bf16`: the worst block, in units of `|keys[b]| * sum over h of |q[t][h]|`, the largest score it could have.
- `select`: exact.
- `index`: the length of a list, its order, its tail and the -1 behind it are exact. Let `c` be the number of blocks listed whole. By
  the float64 scores, no such block may be worse than the `c`-th best and no other block better than it, and the same holds for the
  block listed in part and the `c + 1`-th best, all but for a tolerance in the unit of `score`. Blocks within it, equal ones too, may
  take any order.
- `attend`: as in `kv-attention`: each head of each token by `|got - want| / (|want| (1 + a))`, where `a` is
  `|scale| * sum over c of |q[c] k[j][c]|` averaged over the positions with their weights.
  Channels of a query that are far larger than the others and meet only zeros are a hard case (`huge` in `cases.py`, 10^5 times as large). `cuda-walk` multiplies up
  to 8 of them apart where the keys are `Q8_0`; the [section on them in `kv-attention`](../kv-attention/SPEC.md#accuracy) says how far kernels like these go.
- `attend_f16`: the same, with one allowance. A weight `p[j]` within `2^-21 (1 + a[j])` of itself of the middle between
  two float16 numbers may round either way in float32 arithmetic. The reference takes the exact one, and an
  output may differ by what the other would change, and by no more.

The bounds and where they come from are in [`cases.py`](cases.py).
