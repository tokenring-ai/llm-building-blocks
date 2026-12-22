# Sinkhorn residual

The residual connection of manifold-constrained hyper-connections (mHC). A layer keeps `hc`
residual streams instead of one. Before each sublayer the streams are mixed into its input; after
it, its output is added to every stream and the streams are mixed with each other by a matrix that
Sinkhorn iterations have made nearly doubly stochastic.

Paper: [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880).
This file fixes the exact inference arithmetic, including where each epsilon goes.
[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

All tensors are float32, row-major and contiguous. `m` is the number of tokens, `h` the hidden
size, `k = hc * h` and `R = 2 hc + hc^2`.

| Tensor | Shape | |
|---|---|---|
| `streams` | `[m][hc][h]` | the residual streams |
| `W` | `[R][k]` | mix projection |
| `scale`, `base` | `[3]`, `[R]` | mix scales and offsets |
| `norm` | `[h]` | RMS norm weight of the sublayer |
| `mixes` | `[m][R]` | projected streams |
| `pre`, `post` | `[m][hc]` | gates |
| `comb` | `[m][hc * hc]` | the mixing matrix, `comb[dst + src * hc]` |
| `x` | `[m][h]` | the sublayer's input |
| `y` | `[m][h]` | the sublayer's output |

## Operations

### `split`: `mixes, scale, base` -> `pre, post, comb`

```
pre[i]  = sigmoid(mixes[i] * scale[0] + base[i]) + split_eps
post[i] = 2 * sigmoid(mixes[hc + i] * scale[1] + base[hc + i])
comb    = mixes[2 hc :] * scale[2] + base[2 hc :]
comb    = softmax of comb over dst, for each src;  then + split_eps
comb    = comb / (sum over src + split_eps)
repeat iters - 1 times:
    comb = comb / (sum over dst + split_eps)
    comb = comb / (sum over src + split_eps)
```

Parameters: `m`, `hc`, `iters` (at least 1), `split_eps`.

### `pre`: `streams, W, scale, base, norm` -> `x, pre, post, comb`

```
flat  = streams[t] as one row of k values
mixes = W . flat / sqrt(mean(flat^2) + mix_eps)
pre, post, comb = split(mixes)
z     = sum over s of pre[s] * streams[t][s]
x     = z * norm / sqrt(mean(z^2) + rms_eps)
```

Parameters: those of `split`, and `h`, `mix_eps`, `rms_eps`. `streams` is not changed.

### `post`: `streams, y, post, comb` -> `streams`, in place

```
streams'[dst] = post[dst] * y + sum over src of comb_o[dst, src] * streams[src]
```

Parameters: `m`, `hc`, `h`, `src_minor`. Models disagree on the matrix's orientation:

- `src_minor = 0`: `comb_o[dst, src] = comb[dst + src * hc]`, as `split` stores it;
- `src_minor = 1`: `comb_o[dst, src] = comb[src + dst * hc]`, the transpose.

## Accuracy

Each output is compared with the float64 reference, one token at a time, so that one wrong token
is not averaged away. The bounds are in [`cases.py`](cases.py).
