# Pooled latent attention

The attention of Hy4-flash (`tencent/Hy4-flash`; its model card calls the scheme IndexPool). It is multi-head latent attention in
its absorbed form, with one latent row for each position, shared by all heads. Two things are different:

- **Few positions are read.** Some layers read a window of the last positions. The others read the best groups of four consecutive
  positions, and an index of one pooled key for each group finds them. The group that the token itself stands in has no
  key yet; it is always read, besides the best ones.
- **Every head has a sink**: a learned logit that takes part in the softmax and brings no value.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| project the hidden state to index keys, values and gates; to queries; normalise and rotate them | not here |
| pool the index values of a complete group into its key | `pool` of [compressed-attention](../compressed-attention/SPEC.md), see [below](#the-index-in-terms-of-other-primitives) |
| score the groups | `score` of [sparse-attention-index](../sparse-attention-index/SPEC.md), see below |
| choose groups and list their positions | `select` |
| attend to a window or to the listed positions | `attend` |
| the same with rounded queries and weights, for rows stored as FP8 | `attend_fp8` |
| expand the latent output to values with each head's matrix, gate it, project it | not here |

### The index in terms of other primitives

Hy4-flash's index key of a group of `ratio = 4` positions is `pool` with `overlap = 0`, `before = 0`, `dim = 128`, `rot = 64` and
`eps = 1e-5`. `v` holds the positions' index values, `g` their gates plus a learned bias for each place in the group,
`norm` the weight of the RMS norm, and `turn` the rotary embedding of the group's **first** position.

Its scores are `score` with 16 heads of 128 and `scale = 1`. The token's head weights `w` are already divided by `sqrt(16 * 128)`.
Token at position `p` has `visible = floor(p / ratio)`: the groups complete before its own.

Both were checked against the model's own numbers (see [Sources](#sources)); neither needs anything new.

### Neighbours of `select` and `attend`

- `select` of [qwen-sparse-attention](../qwen-sparse-attention/SPEC.md) lists whole blocks and the incomplete last one, but the last
  one is only there if it is incomplete. Here a token's own group is not in the ranking even when the token is its last position.
- `attend` is `indexed` of [latent-attention](../latent-attention/SPEC.md) with sinks, a window in a ring, rotary keys in float32
  and rows in Q8_0 and FP8. It is also `attend` of [compressed-attention](../compressed-attention/SPEC.md) with
  `dim = latent + rope`, `rot = 0` and no compressed rows, if the last `rope` columns of the output are dropped. That
  computes more than is wanted and needs both parts of a row side by side in one type.

## Conventions

Tensors are row-major and contiguous. `m` is the number of new tokens; they do not depend on each other. Every float input is
finite unless said otherwise. `floor(a / b)` is the quotient rounded down.

## `select`: `scores, pos` -> `idx`

| Tensor | Type and shape | |
|---|---|---|
| `scores` | float32 `[m][n]` | the score of each group for each token |
| `pos` | int32 `[m]` | the token's position, from 0 to `(n + 1) * ratio - 1` |
| `idx` | int32 `[m][(top + 1) * ratio]` | positions to read, ascending, then -1 |

Group `g` is the positions `g * ratio .. g * ratio + ratio - 1`. Token `t` stands in group `own = floor(pos[t] / ratio)`.

1. Among the groups `0 .. own - 1`, take the `top` with the highest scores, or all if there are no more. **Of equal scores, the lower
   group goes first**; 0 and -0 are equal.
2. List all positions of the groups taken, in ascending order.
3. Then list `own * ratio .. pos[t]`.
4. Fill the rest with -1.

A token with `own <= top` therefore reads everything up to itself. `scores[t][g]` for `g >= own` may hold anything, NaN too.
Parameters: `m`, `n` (may be smaller than `top`), `ratio`, `top`; all from 1.

## `attend`: queries and the cache -> `y`

| Tensor | Type and shape | |
|---|---|---|
| `ql` | float32 `[m][heads][latent]` | the query multiplied into the latent space: the head's key matrix is already applied |
| `qr` | float32 `[m][heads][rope]` | the rotary part of the query, turned |
| `sink` | float32 `[heads]` | a logit; -infinity: this head has none |
| `c` | `type` `[cap][latent]` | latent rows, key and value of all heads |
| `kr` | float32 `[cap][rope]` | the rotary keys, turned, one for all heads |
| `span` | int32 `[m][2]` | only if `k = 0`: the first and the last position token `t` reads; last < first: none. **Position `p` is in row `p % cap`** |
| `idx` | int32 `[m][k]` | only if `k > 0`: the rows it reads, up to the first -1 |
| `y` | float32 `[m][heads][latent]` | |

```
s[r]    = scale * (ql[t][h] . c[r] + qr[t][h] . kr[r])                                  for the rows r that t reads
y[t][h] = sum over r of exp(s[r]) * c[r] / (exp(sink[h]) + sum over r of exp(s[r]))
```

The sink is not multiplied by `scale`. A token with no rows gives zeros, sink or none. Logits may be far outside the range of `exp`,
so subtract the largest, sink included. Rows that no token reads may hold anything, NaN too.

`c` is one tensor or two, by `type`:

| `type` | Tensors | Value |
|---|---|---|
| 0, 1, 30 | `c`: float32, float16, bfloat16 (the last two as uint16 bits) | |
| 8 (Q8_0) | `c_codes` uint8 `[cap][latent]` (int8 bits), `c_scales` uint16 `[cap][latent / 32]` (float16 bits) | code * scale of its 32 columns |
| 100 (FP8) | `c_codes` uint8 `[cap][latent]` (E4M3), `c_scales` float32 `[cap]` | code * scale of its row |

The numbers are ggml's, but for 100, which ggml does not have. E4M3 has a sign bit, 4 bits of exponent (bias 7) and 3 of fraction, subnormals, no
infinity, and 448 as its largest number; codes 127 and 255 are NaN and do not occur in rows that are read. `encode` of
[kv-cache-quant](../kv-cache-quant/SPEC.md) writes Q8_0. An FP8 row is made with the scale `max |row| / 448`, but any finite scale from 0 on is valid.

Parameters: `m`, `heads`, `latent`, `rope` (may be 0), `cap`, `window` (with `k = 0`: no token reads more positions; at most
`cap`; else 0), `k`, `type`, `scale`. The parameters `start`, `reads` and `wide` only shape the test data.

Tokens written in one batch need `cap >= window + m - 1`, or the last would overwrite what the first reads.
A causal token at `p` has the span `max(0, p - window + 1), p`. The tokens of a block of drafts see each other: they have the same
span, or their rows are put in free rows of the cache and listed for each of them.

## `attend_fp8`

The tensors of `attend` with `type = 100`, one more parameter, `parts` from 1 on, and an exact definition of what is rounded, so that a
tile of 32 rows can go through FP8 matrix units. `E4M3(x)` is the nearest E4M3 number, halves to even, and 448 or -448 beyond those.
`code[r]` is row `r` of `c_codes` as numbers, `key_scale[r]` its scale.

- Queries: `q_scale = float32(max |ql[t][h]| / 448)`, `inverse = float32(1 / q_scale)`, or 0 if `q_scale` is 0, and
  `Q = E4M3(float32(ql[t][h] * inverse))`. The largest value of a query must be 0 or large enough (1e-35) for `inverse` to be finite.
- Logits: `s[r] = scale * ((Q . code[r]) * key_scale[r] * q_scale + qr[t][h] . kr[r])`. The rotary part is not rounded.
- The rows are cut into tiles of 32, in the order they are read. The tiles are walked in order with the running maximum `M`
  of the logits, this tile's included, and row `r` of a tile has the weight `e[r] = exp(s[r] - M)`.
- **In the denominator, a weight is `e[r]`, unrounded.** In the numerator, with `w[r] = e[r] * key_scale[r]` and `unit` the largest `w` of the tile
  divided by 448, a tile adds `unit * sum over r of E4M3(w[r] / unit) * code[r]`, and nothing if `unit` is 0. When `M` grows, both sums so far are
  multiplied by `exp(old M - new M)`, unrounded.
- With `T` tiles, part `i` of `parts` has the tiles `floor(i * T / parts) .. floor((i + 1) * T / parts) - 1` and is a walk of its own that starts from
  nothing, without the sink. Then the parts and the sink are joined with unrounded weights.

`parts` changes which maximum a weight is rounded against, so results differ a little, and none is more right than another. It lets
few tokens use a whole GPU. Against `attend` on the same rows the rounding costs about what E4M3 has: up to 1/16 of a value.

## Accuracy

The bounds are in [`cases.py`](cases.py), with the code that measures. `select` is right or it is not. For the other two, the error is
of float32 results against the float64 reference: a head's relative L2 error over 1 + its largest logit, and the
worst head of the worst token counts, never an average. A logit of 50 has 50 times the rounding error, and the softmax passes it on. Where the terms
of a logit cancel, the root of the sum of their squares counts in its place. A head whose sink takes nearly everything is
measured against 2^-20 of a row.

In `attend_fp8`, a weight so near the middle of two E4M3 numbers that float32 logits cannot tell may round either way. Everything else is
held to the definition as strictly as `attend` is to its own.

Thousands of equal weights added one by one in float32 all round the same way, and the sum drifts. Add small groups first.

## Published models

| | Hy4-flash, window layers | Hy4-flash, index layers |
|---|---|---|
| `heads` | 64 | 32 |
| `latent`, `rope` | 512, 64 | the same |
| `scale` | `256^-0.5` | the same |
| positions | a window of 512 | `ratio` 4, `top` 511: at most 2,048 |
| base of the rotary embedding | 1e4 | 1e7 |

The configuration says `group_topk` 512: that counts the token's own group, so 511 are ranked.

## Sources

- The vendor publishes weights and a configuration for Hy4-flash, but no modelling code. `select`, the index and the window were checked against
  llama.cpp's implementation (`src/models/hy-v4-flash.cpp` and its index cache), which this file agrees with. It does not say which of
  equal scores wins; that rule is tr-infer's.
- The sink in the softmax was checked against the class for `hy_v4` in Transformers, the larger model of the family, by running its attention on the
  same tensors in float64. The two agree to 1e-13.
- `pool`, `score`, `select` and `attend` reproduce, in this order, the intermediate results of tr-infer's test model on 2,600 tokens with the real weights: the
  same positions for every token, and outputs within the rounding of float32. That model was written in NumPy after llama.cpp's.
- **FP8 rows and `attend_fp8` are tr-infer's.** No model publishes them, and nothing else was found to check them against.
