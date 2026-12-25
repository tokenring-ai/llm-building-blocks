# N-gram memory

A model looks up its last few tokens in very large tables and adds what it finds to the residual streams, through a gate that
depends on both. Tencent (Hy4-flash) and DeepSeek (V4.1) call it Engram, Qwen (3.8-Flash-Next) per-layer embedding by n-gram hash.
The steps are

1. `hash`: from the last tokens to row numbers of the tables;
2. fetching the rows, which is not part of this primitive: the tables have hundreds of millions of rows, and where they live is
   the engine's affair;
3. `lookup_norm`: a norm over each fetched row (Hy4 only);
4. two products with learned matrices, which make a `key` for each stream and one `value` ([`dense-matmul`](../dense-matmul/SPEC.md));
5. `inject`, `inject_norm` or `inject_conv`: gate, and addition to the streams, in the forms of DeepSeek, Tencent and Qwen.

This file fixes the arithmetic. [`reference.py`](reference.py) is the same as code, in float64, and decides any disagreement.
Gemma 4's per-layer embeddings have neither a hash nor a gate from the streams: see [`per-layer-embedding`](../per-layer-embedding/SPEC.md).

## Shapes

All tensors are row-major and without padding, and float32 unless noted. `m` is the number of tokens, `hc` the number of streams,
`h` the hidden size.

| Tensor | Shape | |
|---|---|---|
| `tokens` | int32 `[past + m]` | token ids, `past` earlier ones first; a negative one is no text (an image, say) |
| `token_map` | int32 `[vocab]` | a smaller number for each token id, so that spellings of one word share rows |
| `mult` | int64 `[ngram]` | multipliers, the token's own first |
| `sizes`, `offsets` | int64 `[(ngram - 1) * heads]` | rows of each table, and where it begins among all rows |
| `streams` | `[m][hc][h]` | the residual streams |
| `key`, `value` | `[m][hc][h]`, `[m][h]` | the products of step 4 |
| `key_norm`, `query_norm`, `conv_norm`, `key_bias`, `offset` | `[hc][h]` | learned weights |
| `value_bias`, `value_gain` | `[h]` | learned weights |
| `conv` | `[hc][h][kernel]` | a filter for each channel of each stream, the oldest tap first |
| `history` | `[(kernel - 1) * dilation][hc][h]` | what the filter saw of earlier tokens, the oldest first; zeros at the start of a text |
| `live` | uint8 `[m]` | 0: the token takes nothing from the memory |

## `hash`: `tokens, token_map, mult, sizes, offsets` -> `rows, live`

`rows` is int32 `[m][(ngram - 1) * heads]`, `live` uint8 `[m]`. All in unsigned 64-bit integers; products wrap, and negative
multipliers count as their two's complement. For token `i`, at `at = past + i`:

```
mixed = 0, blocked = false
for back = 0 .. ngram - 1:
    token   = tokens[at - back], or -1 before the start
    dead    = token < 0, or back > 0 and token == stop
    blocked = dead, or (sticky and blocked)
    id      = fill if blocked, else token_map[token] if token < vocab, else token
    mixed   = mixed XOR (id * mult[back] mod 2^64)
    if back > 0, for head = 0 .. heads - 1:   c = (back - 1) * heads + head
        rows[i][c] = (mixed mod sizes[c]) + offsets[c]
live[i] = 1 if tokens[at] >= 0, else 0
```

So the first `heads` columns see two tokens, the next ones three, and so on. Every row is written, also for a token that is not live.
`sizes` are positive, and the result must stay below 2^31.

- **`sticky`** 1: after the first dead token all older ones count as `fill` too. 0: each token for itself.
- **`stop`**: a token at which the look back ends (the end of a text), or -1. The token's own id is not compared with it.
- **`fill`** is taken as it is: where a model names a padding *token*, pass `token_map[padding token]`.
- **`past`** may be anything, also 0 at the start of a text; more than `ngram - 1` change nothing.

Parameters: `m`, `past`, `ngram` (2 or more), `heads`, `vocab` (0: no map), `fill`, `stop`, `sticky`.

## `lookup_norm`: `rows, weight` -> `out`

`rows` here are the fetched ones, `[m][cols][dim]`, `weight` is `[cols][dim]`, `out` `[m][cols * dim]`:

```
rms(v) = v / sqrt(mean(v^2) + eps)                                   the mean over the last axis
out[t][c] = rms(rows[t][c]) * weight[c]
```

Parameters: `m`, `cols`, `dim`, `eps`.

## `inject`: `streams, key, value, key_norm, query_norm, live` -> `streams`, in place

For each live token `t` and stream `s`:

```
d    = sum over the channels of rms(streams[t][s]) * query_norm[s] * rms(key[t][s]) * key_norm[s] / sqrt(h)
gate = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
streams[t][s] += gate * value[t]
```

`sigmoid(z) = 1 / (1 + exp(-z))`. The gate jumps where `d` changes its sign: from 0.49975 to 0.50025. **`zero_sign`** says what
`sign(0)` is, 0 (a gate of exactly 0.5) or 1; it matters for a key or stream of zeros. The streams of a token that is not live stay
as they are, bit for bit. Any number but 0 in `live` is live. Parameters: `m`, `hc`, `h`, `eps`, `zero_sign`.

## `inject_norm`: the same and `key_bias, value_bias, value_gain, offset` -> `streams`, in place

`d` and `gate` as above, with `key[t][s] + key_bias[s]` in place of `key[t][s]`. Then

```
streams[t][s] += rms(value[t] + value_bias) * value_gain * (gate + offset[s])
```

Parameters: those of `inject`.

## `inject_conv`: `streams, key, value, key_norm, query_norm, conv_norm, conv, history` -> `streams, history`, both in place

`gate` as in `inject`; there is no `live`. A causal filter over the tokens follows:

```
gated[t][s] = gate * value[t]
seen[t][s]  = rms(gated[t][s]) * conv_norm[s]
c           = sum over k = 0 .. kernel - 1 of conv[s][.][k] * seen[t - (kernel - 1 - k) * dilation][s]
streams[t][s] += gated[t][s] + c * sigmoid(c)
```

`seen` of a token before the first one of the call is in `history`: `seen[-1]` is its last row. Afterwards `history` holds the last
`(kernel - 1) * dilation` rows of `history` and `seen` in a row, so that a text may be cut into calls anywhere. All gates come from
the streams before the call. Parameters: those of `inject`, `kernel` (2 or more), `dilation`.

## Published models

| Model | operations | `ngram` | `heads` | row | `hc` | `h` | `eps` | `zero_sign` | `sticky` | `stop` |
|---|---|---|---|---|---|---|---|---|---|---|
| Hy4-flash | `lookup_norm`, `inject_norm` | 3 | 8 | 96 | 4 | 3072 | 2^-23 | 0 or 1 | 0 | -1 |
| DeepSeek-V4.1-Flash | `inject` | 4 | 8 | 256 | 4 | 5120 | 1e-20 | 1 | 1 | -1 |
| Qwen3.8-Flash-Next | `inject_conv`, `kernel` 4, `dilation` 3 | 3 | 8 | 160 | 4 | 2560 | 1e-6 | 0 | 1 | end of text, also `fill` |

- **The multipliers** of these models are odd and small enough for no product to reach 2^63, so signed arithmetic gives the same.
- **`token_map`**: DeepSeek and Hy4 have one, Qwen none. Where a model's map is shorter than its vocabulary the engine must decide about
  the other ids: here they are used as they are, llama.cpp makes them dead.
- **Hy4's `zero_sign`**: vLLM's kernel gives a gate of 0.5 for `d = 0`, llama.cpp's graph 0.50025.
- **Tokens that are not text in Hy4**: here one counts as `fill` and the look back goes on behind it. vLLM gives such a token no rows at all, and
  llama.cpp clears its `live`; both agree with `live` here.
- **Qwen's checkpoints** store the weights of the norms minus 1: add it before use.

## Accuracy

`hash` is exact. A row of `lookup_norm` and of `history` is compared with the float64 reference by the L2 norm of its error, relative to
the row's. A row of `streams` likewise, but relative to the size of what was added up for it: the row of the absolute values of all terms.

The gate needs care. Where the terms of `d` cancel, a float32 `d` may have no correct digit, and near 0 its sign, and with it the
gate, is a matter of luck. So a stream's gate may be any that belongs to a `d` within `5e-7 / sqrt(h) * (sum of the absolute terms)` of the
exact one: `errors()` in [`cases.py`](cases.py) takes the one of these that explains the result best, and counts what is left. A `d` whose terms are all 0
leaves no such freedom, so `zero_sign` is tested. A row of `seen` depends on its gate only where `eps` counts;
there `history`, and the streams of the later tokens that see the row, have the same freedom.
The bounds are in [`cases.py`](cases.py).
