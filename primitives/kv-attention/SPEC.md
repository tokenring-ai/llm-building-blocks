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
| `k_codes`, `v_codes` | uint8 `[cap][kv_heads][dim]` | `attend_fp8`: E4M3 codes |
| `k_scales`, `v_scales` | float32 `[cap][kv_heads]` | `attend_fp8`: a scale for each head of each position |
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
| `k_type`, `v_type` | how keys and values are stored; the two may differ. `attend_fp8` does not have them |

The parameters `spread`, `trend`, `uneven` and `level` only shape the test data.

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

### `attend_fp8`: `q, k, v` -> `y`

`attend`, with keys and values that are both stored as FP8: E4M3 codes with one float32 scale for the `dim` channels of a head.

```
k[j][g][c] = E4M3(k_codes[j][g][c]) * k_scales[j][g]
v[j][g][c] = E4M3(v_codes[j][g][c]) * v_scales[j][g]
```

Only the format is new. Nothing else is rounded, neither queries nor weights, and the accuracy is that of `attend`. (`attend_fp8` of
[`pooled-latent-attention`](../pooled-latent-attention/SPEC.md) is another operation: it rounds those to E4M3 as well.)

**E4M3** has a sign bit, 4 bits of exponent (bias 7) and 3 of fraction, with subnormals and without infinity. Code `c`, without its sign
bit, stands for `(c & 7) * 2^-9` below 8, and for `(8 + (c & 7)) * 2^((c >> 3) - 10)` from there on. The largest number is 448, code 126.
127 and 255 are NaN and do not occur in what a token sees.

**How a writer picks the scale.** So that a head's largest channel becomes 448:

```
scale = float32(max over c of |x[c]| / 448)
code[c] = the E4M3 code nearest to x[c] / scale, halves to the even code, at most 448 in size;  0 if scale is 0
```

A scale from anywhere else is as good for `attend_fp8`, if it is finite and not negative. **It may be any float32 number,** far outside of float16's range:
values of about 0.01 have scales near 2^-15, which float16 holds with 9 bits only. An implementation that computes in float16 has to keep the scale out of it.

A head takes `dim + 4` bytes: 52% of float16 with 128 channels, where `Q8_0` takes 53%. The writer above loses 2.6% of a normally distributed head of 128
(relative L2 error; the worst of 12,000 heads 3.2%), `Q8_0` 0.5%. In return a code becomes a float16 number exactly and without a product, a head
needs one scale instead of `dim / 32`, and small channels beside a very large one keep their 3 bits of fraction down to 1/28,672 of it.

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

With `attend_fp8` the value that has nearly all the weight may be zeros, and the result is then what tiny weights bring. So `a` is there the larger of
two averages: by the weights, and by the weights times the sizes of the values. And weights below 2^-126
of the largest one, for which float32 has no normal numbers, may count as zeros: `|got - want|` is reduced by 2^-126 times the sum of the sizes of the values the token sees.

The hard cases are weights that are nearly equal over a long cache, where thousands of terms cancel and adding them
one after another is not accurate enough; logits that range over hundreds, so that the largest one found so far
keeps changing; and pairs of nearly equal keys at the top. `attend_fp8` adds scales that differ by factors of thousands, so that a position with
a tiny weight may bring the largest values, heads that are all zeros, and scales far beyond float16's range.

**A channel of the query that is far larger than the others.** Where it meets keys that are zero in that channel, the logit consists of what the
other channels bring, and a kernel that holds a query relative to its largest channel has fewer digits for them. The test cases with `huge` have a channel 10^5 times
as large as the others. Measured with one such channel that all keys have zeros for, the first of these ratios at which the error is above the bound:

| | Ratio |
|---|---|
| `cuda-walk`, `Q8_0` | none up to 10^12: up to 8 such channels of a query are multiplied apart, in float32 |
| `cuda-tcgen05` | 3 * 10^6 |
| `cuda-tensor-core` for many queries, `cuda-walk` with float16 | 3 * 10^8 |
| `rocm-wmma`, `vulkan-cooperative` | 10^9 |
| `cpu-avx512`, `metal-tensor-ops` | none up to 10^12 |

With `cpu-neon` one result at 10^12 was not finite; below that it has no loss. With `cuda-tensor-core`, `rocm-wmma` and `vulkan-cooperative` a channel of the keys, or a position's values with a tiny weight, that is 10^9 times as large as the rest
has the same effect if the cache's type can hold it. In `cuda-walk` the search for such channels takes up to 3% of the time on an RTX PRO 6000 Blackwell Max-Q and an RTX 4070, and up to 7%
on NVIDIA Thor; a query that has some takes up to 40% longer.

The reference of `attend_fp8` was compared with PyTorch, its type `float8_e4m3fn` and its `scaled_dot_product_attention` in float64: all codes are equal,
and the results of the test cases with up to 20,000 positions to 1.5e-15. The same in float32 is off by at most 5.2e-7.
