# Attention with relative positions, a sink and a gate

The attention of Inkling 2 Mini. It has no rotary embedding. Where a position lies relative to the token enters the logits as a
**bias**: each head of each token has a short vector `r`, and its product with a learned table gives one number for each distance.
Three more things differ from [`kv-attention`](../kv-attention/SPEC.md), whose layouts and cache types this follows:

- every head of every token has a **sink**: a logit that takes part in the softmax and brings no value;
- the output is multiplied by a **gate**, channel by channel;
- queries, keys, values and `r` are clipped, normalised and scaled before (`prepare`), where a layer without a window also raises its
  logits with the logarithm of the position.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| project the hidden state to queries, keys, values, `r`, sinks and gates | not here |
| the short convolution over keys and values, and after the output projection | [`scaled-convolution`](../scaled-convolution/SPEC.md) |
| clip and scale queries and `r`, clip keys, normalise values, take the sigmoid of the gates, write the cache | `prepare` |
| logits with their bias, softmax with the sink, weighted sum of the values, gate | `attend` |
| the output projection | not here |

## Shapes

Row-major and contiguous; numbers are little-endian.

| Tensor | Type and shape | |
|---|---|---|
| `q` | float32 `[m][heads][dim]` | queries |
| `r` | float32 `[m][heads][rel]` | the relative input: what the table is multiplied by |
| `gate` | float32 `[m][heads][dim]` | `prepare`: before the sigmoid; `attend`: the factors, after it |
| `sink` | float32 `[m][heads]` | a logit, **not** multiplied by `scale`; -infinity: this head has none |
| `table` | float32 `[rel][extent]` | column `d` belongs to distance `d` |
| `k`, `v` | float32 or uint16 `[cap][kv_heads][dim]` | cached keys and values, not in `Q8_0` |
| `k_codes`, `v_codes` | uint8 `[cap][kv_heads][dim]` | the same in `Q8_0`: codes |
| `k_scales`, `v_scales` | uint16 `[cap][kv_heads][dim / 32]` | the same in `Q8_0`: scales |
| `k_new`, `v_new` | float32 `[m][kv_heads][dim]` | `prepare`: keys and values of the new tokens |
| `q_scale`, `r_scale` | float32 `[heads][dim]`, `[heads][rel]` | `prepare`: learned factors |
| `y` | float32 `[m][heads][dim]` | output of `attend` |

| Parameter | |
|---|---|
| `m` | new tokens, at least 1 and at most `n` |
| `n` | positions so far, the new ones included: token `i` is at position `p = n - m + i` |
| `cap` | rows of the cache. **Position `p` is in row `p % cap`** |
| `heads`, `kv_heads` | query heads, and heads of the cache; `heads` is a multiple of `kv_heads`, and query head `h` uses head `h / (heads / kv_heads)`, rounded down |
| `dim`, `rel` | channels of a head, and of its relative input |
| `k_type`, `v_type` | how keys and values are stored: 0 float32, 1 float16, 30 bfloat16, 8 `Q8_0`, as in [`kv-attention`](../kv-attention/SPEC.md#types-of-a-cache); the two may differ |
| `window`, `extent`, `scale` | `attend`: positions a token sees, its own included, 0 for no limit; columns of the table; the factor of the dot products |
| `qk_max`, `rel_max`, `norm_eps`, `log_floor`, `log_alpha` | `prepare`, below |

For `attend` a cache needs `cap >= n`, or, with a window, at least `cap >= window + m - 1`. For `prepare` it needs `cap >= m`.
`Q8_0` needs a `dim` that is a multiple of 32. The parameters `spread`, `bias` and `trend` only shape the test data.

## Operations

### `prepare`: `q, r, gate, k_new, v_new` -> `q, r, gate` and rows of the cache

```
clip(x, most) = x * min(1, most / (|x| + 1e-6))                  |x|: the L2 norm of the vector

tau  = 1 + log_alpha * ln(max(1, (p + 1) / log_floor))           p: the token's position, from 0

q    = tau * clip(q[i][h][:] * q_scale[h][:], qk_max)
r    = tau * clip(r[i][h][:] * r_scale[h][:], rel_max)
gate = 1 / (1 + exp(-gate))
k    = clip(k_new[i][g][:], qk_max)
v    = v_new[i][g][:] / sqrt(mean over the dim channels of v_new^2 + norm_eps)
```

- Each clip and mean is over **one head** of one token.
- The 1e-6 in `clip` is added to the norm, not under the root. A vector exactly `most` long becomes shorter by about 1e-6 / `most`.
- `tau` is applied **after** the clip, so `q` may be longer than `qk_max`. Keys and values do not get it. `log_alpha = 0` is a layer without
  it; Inkling's layers with a window have none. `qk_max` may be infinity: no clip.
- `k` and `v` go to row `p % cap` in the cache's type. **No other row changes.** To float16 and bfloat16 the numbers are rounded to the nearest,
  halves to even, subnormals kept. `Q8_0` is `encode` of [`kv-cache-quant`](../kv-cache-quant/SPEC.md) with `bits = 8` and `rot = 0`.
- Which rounding is right depends on the last bits of a float32 computation. A stored number is accepted if it is what some number
  within a relative 2^-20 of the exact one is rounded to (codes: 2^-19).

`q`, `r` and `gate` may be written over the inputs.

### `attend`: `q, r, sink, gate, table` and the cache -> `y`

```
first = max(0, p - window + 1) if window > 0, else 0

s[j] = scale * sum over c of q[i][h][c] * k[j][g][c]  +  bias(p - j)                 for j = first .. p
bias(d) = sum over e of r[i][h][e] * table[e][d]   if d < extent,   else 0

w[j] = exp(s[j]) / (exp(sink[i][h]) + sum over j' = first .. p of exp(s[j']))
y[i][h][c] = gate[i][h][c] * sum over j = first .. p of w[j] * v[j][g][c]
```

- **A token sees itself**, at distance 0.
- **The table does not end the attention.** Past `extent` the bias is 0 and the position is still seen. Only `window` hides positions. Either
  may be the longer one.
- The bias is not multiplied by `scale`, nor is the sink.
- The exponentials must not overflow or all vanish: subtract the largest logit first, the sink's included. The sink may be far above all others:
  `y` is then nearly 0. It may be far below, or -infinity.
- **What no token sees must not matter.** Rows of positions outside may hold anything, NaN too.

## Accuracy

`attend` is measured for each head of each token, as `|y - want| / (size * (1 + a))` in L2 norms:

- `a` is how large the terms are that the logits are sums of: the mean, by the weights, of `|scale| * sum |q c k c| + sum |r e table e|`, with and
  without the sink, plus the sink's own weight times its size. float32 rounds a logit in proportion to these terms, and the exponential turns
  that into a relative error of a weight.
- `size` is `|want|`, but at least 2^-20 of what the output would be without the sink. A sink that takes nearly everything leaves a number that
  hangs on the last bits of one exponential.

| | Bound | |
|---|---|---|
| `attend` | 1.5e-6 | 25 float32 roundings. Up to 10000 positions |
| `attend` over 10000 positions or more | 3e-6 | adding up ten thousands of equal weights one after another drifts further than this: add in parts |
| `prepare`: `q`, `r`, `gate`, float32 `k` and `v` | 6e-7 | relative, for the worst vector; ten roundings |
| `prepare`: other types, and all other rows | exact | as said above |

These are the bounds of `kv-attention` for the same sums.

## Where models differ

- Inkling 2 Mini: 24 heads on 8, `dim = 128`, `rel = 16`, `extent = 1024`, `scale = 1 / sqrt(128)`, `qk_max = 2 sqrt(128)`, `rel_max = 8`,
  `norm_eps = 1e-6`. Most layers have `window = 1024` and no `tau`; the others have no window, `log_floor = 8192` and `log_alpha = 0.1`.
- Without the bias (`r = 0`), without sinks (-infinity) and with gates of 1, `attend` is that of `kv-attention`.
- Bias tables with buckets (T5) or a slope for each head (ALiBi) can be written as a table with `rel = 1` or `rel = heads`, but this is a
  detour for them.

## Sources

The formulas were checked in float64 against two published implementations, which agree with [`reference.py`](reference.py) to 2e-15, for windows of
0, 1, 64 and 200 positions, tables shorter and longer than the text, and positions before and after `log_floor`:

- Hugging Face Transformers, `models/inkling2_loop/modeling_inkling2_loop.py` at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (Apache-2.0): its attention
  function with `RelativePositionBias`, `ScaledL2Clip`, `LogScaledL2Clip`, `L2Clip` and `UnweightedRMSNorm`, run as they are;
- SGLang, `_rel_bias_attention_ref` in `test/registered/unit/models/test_inkling2_attention_kernels.py` at `9caefef24368277d4f249656daa42f7f61f1de32`
  (Apache-2.0). Its `window` counts the positions before the token's own.

No code was taken from either. The conversion to the cache's types is not in them; it is that of `kv-cache-quant`.
