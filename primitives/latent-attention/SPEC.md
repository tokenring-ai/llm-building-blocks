# Multi-head latent attention

The attention of DeepSeek-V2 and V3 (MLA), at inference. The cache holds one short latent row for each
position, shared by all heads, where another attention holds keys and values for every head. The
queries are brought into the latent space first, so that the keys and values are never formed. The
second operation is the attention of DeepSeek Sparse Attention (DSA): the same arithmetic over a list
of chosen positions for each token.

Papers: [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3](https://arxiv.org/abs/2412.19437),
[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) (DSA). This file fixes the arithmetic.
[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

All tensors are row-major and contiguous. `m` is the number of new tokens, `n` the number of cached
positions, `latent` the width of a latent row and `rope` that of the rotary part of a key.

| Tensor | Type and shape | |
|---|---|---|
| `ql` | float32 `[m][heads][latent]` | the queries' content part, in the latent space |
| `qr` | float32 `[m][heads][rope]` | the queries' rotary part, already rotated |
| `c` | `cache` `[n][latent]` | latent rows, after their norm: key and value in one |
| `kr` | `cache` `[n][rope]` | the keys' rotary part, already rotated |
| `idx` | int32 `[m][k]` | `indexed` only: the positions each token reads |
| `y` | float32 `[m][heads][latent]` | the weighted sums of the latent rows |

The parameter `cache` is the element type of both `c` and `kr`:

| `cache` | Type |
|---|---|
| 0 | float32 |
| 1 | float16 (IEEE half precision, subnormals included) |
| 2 | bfloat16 (the upper 16 bits of a float32) |

`rope` may be 0, and then `qr` and `kr` are empty. Nothing is changed in place.

## Operations

For token `t` and head `h`, with `R(t)` the rows the token reads:

```
logit[j] = scale * (sum over d of ql[t][h][d] * c[j][d]  +  sum over d of qr[t][h][d] * kr[j][d])     j in R(t)
w[j]     = exp(logit[j]) / sum over i in R(t) of exp(logit[i])
y[t][h]  = sum over j in R(t) of w[j] * c[j]
```

The rotary part takes part in the logits only. Parameters: `m`, `n`, `heads`, `latent`, `rope`, `cache`, `scale`.

### `dense`: `ql, qr, c, kr` -> `y`

The new tokens are the last `m` positions of the cache, which already holds their rows. Token `t` is
position `n - m + t` and reads the rows `0 .. n - m + t`, its own included. `1 <= m <= n`.

### `indexed`: `ql, qr, c, kr, idx` -> `y`

Token `t` reads the rows `idx[t]` names. The list is what `select` and `index` of
[`sparse-attention-index`](../sparse-attention-index/SPEC.md) write: distinct positions in ascending
order, then -1 up to `k`. A list may be shorter than `k` or empty; the `y` of a token with an empty
list is 0. The causal limit is in the list: this operation does not check it.

Parameters: those above, and `k` (at least 1; may exceed `n`).

## Values

- Logits can be far beyond the range of `exp` in float32, in both directions. Only their differences
  matter: subtract the largest first.
- A row that no token of the call reads may hold anything, NaN included. All others are finite, and so
  are the queries. An implementation may read a row for a token that does not list it if another token
  of the same call does.
- An implementation computes with about float32 precision and may order the sums as it likes. The
  numbers in a float16 or bfloat16 cache are exact as they are; rounding the **queries or the weights** to such a type
  is another, less accurate operation.
- Implementations may treat subnormal float32 numbers as zero.

## Before and after it

With DeepSeek's names, `W_kv[h]` a head's matrix `[nope + value][latent]` (`wkv_b`, `kv_b_proj`):

```
ql[t][h] = W_kv[h][: nope]^T  q_nope[t][h]        before
out[t][h] = W_kv[h][nope :]   y[t][h]             after, then the output projection over all heads
```

Neither is part of this primitive, nor are the norm of the latent rows and the rotary embedding.

## Published models

| Model | `heads` | `latent` | `rope` | `scale` | Form |
|---|---|---|---|---|---|
| DeepSeek-V2-Lite | 16 | 512 | 64 | `s^2 / sqrt(192)` | `dense` |
| DeepSeek-V2 | 128 | 512 | 64 | `s^2 / sqrt(192)` | `dense` |
| DeepSeek-V3 | 128 | 512 | 64 | `s^2 / sqrt(192)` | `dense` |
| DeepSeek-V3.2 | 128 | 512 | 64 | `s^2 / sqrt(192)` | `indexed`, `k` = 2,048 |

- **V2 and V3 have the same attention.** They differ in how the queries are made (V2-Lite has no
  low-rank step for them) and in `s`, which is a number the caller puts into `scale`.
- **`scale`** is one over the root of the *whole* key's width, the content part before it is brought into the
  latent space and the rotary part: 128 + 64. `s = 0.1 * a * ln(factor) + 1` comes from YaRN, with
  `factor` 40, and `a` 0.707 in V2 and 1.0 in V3. The Transformers code applies it whenever `rope_scaling` has
  `mscale_all_dim`; DeepSeek's own inference code only when set up for more than the original context.
- **The published V3 code keeps the cache in the model's own type.** DeepSeek states for V3.2 that its deployment
  rounds the latent rows to 8-bit floats with a scale for each block; that is a conversion of the cache and not covered.
- **V3.2 computes a prompt from whole keys and values** and generates in the latent space. The two are the
  same up to rounding, and this primitive serves both.
- A token of V3.2 with no more than `k` positions before it, itself included, reads all of them: that is `dense`.

## Accuracy

`y` is compared with the float64 reference one head of one token at a time, by relative L2 error. Rounding
a logit of size 50 moves its weight by 50 times as much as rounding one of size 1, so the error is measured
in units of `1 + the size of the largest logit` of that head; `steepness()` in [`cases.py`](cases.py) says
what the size of a logit is. The bounds are there too.

A channel of the query that is far larger than the others and meets only zeros in the cache takes digits of the others where a kernel holds a query relative to its largest channel. With one such
channel the error is above the bound from a ratio of 10^6 on with `cuda-tensor-core`, if the cache is float16 and the tokens are many, and from 10^7 on with `rocm-wmma` and `vulkan-cooperative`. With
`cpu-avx512`, `cpu-amx` and `metal-tensor-ops` it is not, up to 10^12.

## Speed

- One row serves all heads, so with 128 of them even a single token is a product of two large
  matrices, limited by arithmetic: `(2 latent + rope) * heads` multiply-adds for each row.
- For the same reason it is not worth much to read a row once for several tokens of `indexed` whose lists
  overlap, although those of neighbours do: the heads of one token already share the read.
- In `dense` with several tokens on a GPU it is: the cache is longer than the last-level cache.
