# Sparse attention index

The "lightning indexer" of DeepSeek Sparse Attention (DSA). Every cached position has one short index
key. A new token scores all of them with a few index queries and picks the `k` best; its attention
then reads only those positions. This primitive ends with the picks: the attention is not part of it.

Paper: [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556).
This file fixes the arithmetic and says which selections are right when several are.
[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

All tensors are row-major and contiguous. `m` is the number of new tokens, `n` the number of cached
positions, `heads` and `dim` the indexer's (not the attention's).

| Tensor | Type and shape | |
|---|---|---|
| `q` | float32 `[m][heads][dim]` | index queries, after their rotary embedding |
| `w` | float32 `[m][heads]` | head weights as the model projects them; may be negative |
| `keys` | float32 `[n][dim]` | index keys, after layer norm and rotary embedding; shared by all heads |
| `visible` | int32 `[m]` | token `t` sees positions `0 .. visible[t] - 1`; from 0 to `n` |
| `scores` | float32 `[m][n]` | |
| `idx` | int32 `[m][k]` | the chosen positions |

`visible` is the causal limit. A token at position `p` normally sees itself, so `visible = p + 1`. The
limits need no order: tokens of a batch may have histories of any length.

## Operations

### `score`: `q, w, keys, visible` -> `scores`

```
scores[t][j] = scale * sum over h of w[t][h] * max(q[t][h] . keys[j], 0)     for j < visible[t]
scores[t][j] = -infinity                                                     otherwise
```

Parameters: `m`, `n`, `heads`, `dim`, `scale`. The inputs must be finite.

### `select`: `scores, visible` -> `idx`

Position `j` is **available** to token `t` if `j < visible[t]` and `scores[t][j] > -infinity`. A NaN is
not. So a caller can rule out any position (padding, another document) by setting its score to
-infinity, and the output of `score` can go straight in.

`idx[t]` gets the `c = min(k, available positions)` best available positions **in ascending order of
position**, then -1 up to `k`. `scores` is not changed.

Parameters: `m`, `n`, `k` (at least 1; may exceed `n`).

### `index`: `q, w, keys, visible` -> `idx`

`score`, then `select`. Parameters: those of both. A token that sees at most `k` positions gets all of
them, so an implementation need not score for it.

## Which selections are right

Scores tie, exactly, in ordinary use: a position for which no query points towards the key scores 0,
and repeated keys score alike. The reference takes the lower position, but **any tie-break is right**,
and it may differ between runs. 0 and -0 are equal.

For each token, `errors()` in [`cases.py`](cases.py) requires:

1. exactly `c` positions first, each available, strictly ascending (so distinct), and -1 in the rest;
2. no chosen position scores below the `c`-th best score by more than a tolerance;
3. no available position left out scores above the `c`-th best score by more than that tolerance.

The third does not follow from the second: with scores 5, 1, 1 and `k = 2`, both 1s pass the second.

"Score" is always the float64 one, computed from the inputs of the operation. The tolerance is zero for
`select`, whose inputs are the scores themselves. For `index` it covers float32 rounding in the scores,
in units of the largest magnitude the position's score could have:

```
unit[t][j] = scale * |keys[j]| * sum over h of |w[t][h]| * |q[t][h]|
```

The error of `score` is the worst position's, in the same unit. The bounds are in `cases.py`.

## Published models

| Model | `heads` | `dim` | `k` | `scale` |
|---|---|---|---|---|
| DeepSeek-V3.2 | 64 | 128 | 2,048 | `1 / sqrt(heads * dim)` |
| GLM-5 | 32 | 128 | 2,048 | the same |
| Mistral Large 5 (Flash) | 8 | 128 | 2,048 | the same |
| Mistral Large 5 (Nano) | 4 | 128 | 2,048 | the same |

Mistral Large 5 uses no rotary embedding here. Its attention to the chosen positions has one key and value head for all query
heads: `attend` of [`qwen-sparse-attention`](../qwen-sparse-attention/SPEC.md) with `kv_heads` 1. A token that sees at most `k`
positions attends to all of them.

- `scale` is written as `w * heads^-0.5` and `dot * dim^-0.5` in the published code. It cannot change a
  selection, only its scores.
- Models differ in how they make `q` and `keys` (for example, whether the rotary embedding's pairs are
  interleaved). That comes before this primitive.
- DeepSeek's own code turns `q` and `keys` with a Hadamard matrix and stores them as 8-bit floats. The
  turn does not change a dot product; the rounding does, and is not reproduced here.
- Models that index compressed blocks or pools of positions instead of single positions can use `select`
  on their scores. Forming the blocks, and turning blocks back into positions, is not covered.
