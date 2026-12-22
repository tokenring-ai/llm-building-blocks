# Attention over a key/value cache

Scaled dot-product attention as a decoder computes it: the queries of the last `m` tokens against the
stored keys and values of all `n` tokens so far, their own included. Each query sees the positions up to
its own, or only the last `window` of them. Several query heads may share one head of the cache
(grouped-query attention).

The formula is that of [Attention Is All You Need](https://arxiv.org/abs/1706.03762), with the groups of
[GQA](https://arxiv.org/abs/2305.13245) and the sliding window of
[Mistral 7B](https://arxiv.org/abs/2310.06825). [`reference.py`](reference.py) is this file as code, in
float64, and decides any disagreement.

## Shapes

Row-major and contiguous; numbers are little-endian.

| Tensor | Type and shape | |
|---|---|---|
| `q` | float32 `[m][heads][dim]` | queries |
| `k`, `v` | float32 or uint16 `[cap][kv_heads][dim]` | cached keys and values, not in `Q8_0` |
| `k_codes`, `v_codes` | uint8 `[cap][kv_heads][dim]` | the same in `Q8_0`: codes |
| `k_scales`, `v_scales` | uint16 `[cap][kv_heads][dim / 32]` | the same in `Q8_0`: scales |
| `y` | float32 `[m][heads][dim]` | output |

| Parameter | |
|---|---|
| `m` | queries, at least 1 and at most `n` |
| `n` | positions in the cache that are filled |
| `cap` | positions the cache has room for, at least `n` |
| `heads`, `kv_heads` | query heads, and heads of the cache; `heads` is a multiple of `kv_heads` |
| `dim` | channels of a head |
| `window` | positions a token sees, its own included; 0 means no limit |
| `scale` | the factor of the dot products, usually `1 / sqrt(dim)` |
| `k_type`, `v_type` | how keys and values are stored; the two may differ |

The parameters `spread` and `trend` only shape the test data.

## Types of a cache

Numbered as in ggml.

| Type | | Value of channel `c` |
|---|---|---|
| 0 | float32 | the number |
| 1 | float16 | IEEE half precision, subnormals included |
| 30 | bfloat16 | the upper 16 bits of a float32; the lower are 0 |
| 8 | `Q8_0` | `codes[c] * scales[c / 32]`: an int8 (two's complement, -128 is valid) times a float16 |

`Q8_0` needs a `dim` that is a multiple of 32. Its codes and scales are what
[`kv-cache-quant`](../kv-cache-quant/SPEC.md) writes with `bits = 8`, byte for byte, whether its rows are
single heads or all heads of a token.

## Operation

### `attend`: `q, k, v` -> `y`

Token `i` is at position `p = n - m + i`. Query head `h` uses head `g = h / (heads / kv_heads)` of the
cache, rounded down.

```
first = max(0, p - window + 1) if window > 0, else 0

s[j] = scale * sum over c of q[i][h][c] * k[j][g][c]       for j = first .. p
w[j] = exp(s[j]) / sum over j' = first .. p of exp(s[j'])
y[i][h][c] = sum over j = first .. p of w[j] * v[j][g][c]
```

- **A token sees itself.** Every token sees at least one position, so the sum of weights is never empty.
- **The exponentials must not overflow or all vanish.** Subtracting the largest `s[j]` first is the usual way.
- **What no token sees must not matter.** Positions from `n` on, and before the first token's window, may hold
  anything, NaN included; in the tests they do. What at least one token sees is finite.
- An implementation computes with about float32 precision and may order the sums as it likes. It may treat
  subnormal float32 numbers as zero, but not subnormal float16 ones in a cache. Nothing is changed in place.

**Before this operation:** the projections, the norms of queries and keys, the rotary embedding, and writing
the new keys and values into the cache. **After it:** gates and the output projection.

## Rotated caches

They need no parameter. If the cache holds keys that `kv-cache-quant` rotated, rotate the queries in the same
way (`hadamard`, with the same size): the dot products stay as they were. If the values were rotated, `y`
comes out rotated, and one `hadamard` of each head of `y` undoes it. The size has to divide `dim`.
That is `m * heads` transforms for a call, however long the cache is.

## How models and libraries differ

- **`scale`.** Most models use `1 / sqrt(dim)`; Gemma has `query_pre_attn_scalar ^ -0.5`, Granite its own
  multiplier.
- **`window`.** Counted here with the token itself, as in Transformers (`j > p - window`) and llama.cpp. Llama 4's
  chunks and symmetric windows are other masks.
- **Shared prefixes, padding, several sequences in a batch** need another mask. Call the operation once for each sequence.
- **Left out:** logit soft-capping (Gemma 2), position biases (ALiBi), a sink in the softmax (gpt-oss's learned
  one is not used at inference), and caches that wrap around as a ring.
- **The layout.** Here a token's heads are side by side, so that appending a token writes one piece. Transformers
  and vLLM's flash attention have `[kv_heads][n][dim]` for a sequence.
- **Reduced precision.** Kernels for prompts often round queries and weights, and quantized keys and values, to
  float16 or bfloat16 because the matrix units take those. That is a less accurate operation than this one.

## Accuracy

`y` is compared with the float64 reference one head of one token at a time, by L2 error relative to `y` and to
how steep the logits are: `|got - want| / (|want| (1 + a))`, where `a` is `|scale| * sum over c of |q[c] k[j][c]|`
averaged over the positions with their weights. A logit of 100 cannot be computed in float32 more closely than to
about 1e-5, which is then the relative error of its weight. The bounds and where they come from are in
[`cases.py`](cases.py).

The hard cases are weights that are nearly equal over a long cache, where thousands of terms cancel and adding them
one after another is not accurate enough; logits that range over hundreds, so that the largest one found so far
keeps changing; and pairs of nearly equal keys at the top.
