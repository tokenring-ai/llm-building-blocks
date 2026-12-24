# Gated Delta Product recurrence

The linear attention of Gated DeltaProduct layers: [Gated DeltaNet](../gated-deltanet/SPEC.md) with
several corrections a token in place of one. A matrix per head is carried from token to token in place
of a KV cache. Each token fades it by a scalar once, then corrects it `nh` times in a row, each time
under another key towards another value (the delta rule), and reads it once with the token's query.
Mistral Large 5 uses it with `nh = 3`.

Papers: [DeltaProduct](https://arxiv.org/abs/2502.10297) for the several corrections,
[Gated Delta Networks](https://arxiv.org/abs/2412.06464) for the decay. A correction multiplies the
state by `I - beta k k^T`, for `beta = 2` a Householder reflection: hence the paper's name for `nh`, the
number of Householder products. This file fixes the exact inference arithmetic.
[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

All tensors are float32, row-major and contiguous. `m` is the number of tokens, `nk` the number of key
heads, `nv` the number of value heads (a multiple of `nk`), `nh` the number of updates a token, `dk` and
`dv` the sizes of a key and a value.

| Tensor | Shape | |
|---|---|---|
| `q` | `[m][nk][dk]` | queries, one a token |
| `k` | `[m][nk][nh][dk]` | keys, one an update |
| `v` | `[m][nv][nh][dv]` | values, one an update |
| `g` | `[m][nv]` | log of the decay, 0 or less, one a token |
| `beta` | `[m][nv][nh]` | how far to correct, 0 to 2, one an update |
| `state` | `[nv][dk][dv]` | the memory, updated in place |
| `y` | `[m][nv][dv]` | output |

Mistral Large 5 has `nk = nv`, 24 in Nano and 40 in Flash, `dk` 128, `dv` 64 and `nh` 3.

## Operation

### `delta`: `q, k, v, g, beta, state` -> `y`, and `state` in place

For each value head `h`, with `K` its key head, and each token `t` in order:

```
q' = q[t][K]
if l2norm:  q' = q' / sqrt(sum(q'^2) + eps)
q' = q' / sqrt(dk)

S = S * exp(g[t][h])                            once a token, before its first update
for r = 0, 1, .., nh - 1:                       in this order
    k' = k[t][K][r]
    if l2norm:  k' = k' / sqrt(sum(k'^2) + eps)
    d  = beta[t][h][r] * (v[t][h][r] - k'^T S)  [dv], S as update r - 1 left it
    S  = S + k' d^T
y[t][h] = q'^T S                                [dv], once a token, after its last update
```

`S` is `state[h]`: what the previous call left, or zeros at the start of a sequence. The updates of a
token do not commute: each reads what the ones before it wrote. Running `m` tokens in one call or in
several gives the same result. A call is one sequence; several sequences are several calls, each with
its own state.

Parameters: `m`, `nk`, `nv`, `nh`, `dk`, `dv`, and

- `l2norm`: 1 if the operation normalises `q` and `k`, 0 if they are taken as they are;
- `eps`: inside the square root, added to the sum of squares of each query and each key (1e-6 in the
  published models);
- `periodic`: which key head a value head reads. 0: `K = h / (nv / nk)`. 1: `K = h % nk`. The same for
  `nk = nv`, as in every published model.

## In terms of Gated DeltaNet

- With `nh = 1` this is exactly `delta` of [`gated-deltanet`](../gated-deltanet/SPEC.md).
- With any `nh` it is that operation over `m * nh` tokens: update `r` of token `t` is token `t * nh + r`,
  whose `g` is the token's for `r = 0` and 0 for the others, and whose output is `y[t]` for `r = nh - 1`
  and unused for the others. [A test](../../tests/test_gated_delta_product.py) holds both references to this.

A kernel for Gated DeltaNet can therefore run this one, at the price of `nh - 1` unused queries a token.

## What is outside

- **The gates' activations.** `beta = sigmoid(b)` in Mistral Large 5; the paper's own code has
  `2 sigmoid(b)` by default, which is why `beta` may reach 2 here.
  `g = -exp(A_log) * softplus(a + dt_bias)`, where `a` and `b` are projections of the layer's input, and
  `A_log` and `dt_bias` are weights by value head. Some configurations keep `g` above a lower bound;
  that is applied before the call.
- The input projection, the short causal convolution and SiLU that make `q`, `k` and `v`, and the
  normalised, gated output projection.

## Where implementations differ

- The order of `k`, `v` and `beta`. Here the update is the axis inside the head,
  `[token][head][update]`, as Mistral Large 5's projection makes them. `flash-linear-attention` makes
  the update an axis outside the head, `[token][update][head]`, so a checkpoint of one read as the other
  runs and gives nonsense.
- The state's layout. Here it is `[key][value]`, as in `flash-linear-attention`; the model's published
  code for vLLM keeps `[value][key]`.
- Blocks of tokens. For long inputs the recurrence is usually rewritten as matrix products over blocks
  of several tokens' updates. That is an implementation's choice: it computes the same thing.

## Accuracy

Each output is compared with the float64 reference: `y` one token at a time, `state` one head at a
time. The bounds are in [`cases.py`](cases.py).

**Round the decay well.** Where next to nothing is forgotten, no rounding error fades either, and
`exp(g)` is a factor just below 1 that the whole state meets once a token. Its error is not random: a
library `exp` that is off by one unit in the last place, more often one way than the other, shrinks the
state a little at every token. So does a product of a block's decays rounded once a token. `1 + expm1(g)`
in place of `exp(g)`, and products carried as their distance from 1 or in float64, remove it. Measured
over 1,500 tokens of 3 updates with nearly equal keys and almost no decay (`kind` ALIGNED, `nk` 1,
`nv` 2), the larger error of `state` in two random cases:

| | `state` |
|---|---|
| CUDA, one token at a time, `expf` | 1.8e-5 |
| CUDA, one token at a time, `1 + expm1f` | 2.3e-6 |
| CUDA, chunks of 16 tokens, `expf` and its products | 1.6e-5 |
| CUDA, chunks of 16 tokens, products as distances from 1 | 5.1e-7 |
| plain float32 with a correctly rounded `exp` | 2.5e-6 |

A block has the advantage here: it rounds the state once for 48 updates.

**A block needs room.** With `beta` near 2 and more updates in a block than the key has dimensions, the
block's intermediate values grow and cancel again: blocks of 16 updates with `dk` 2 gave 9.1e-6 where
one update at a time gives 8e-7. With `dk` 128 there is no difference.

**A query can read next to nothing.** Where `y` is a small difference of large parts of the state, its
relative error is as much larger, in any float32 implementation. The cases avoid it: queries lie partly
along the last key, and sizes below 16 take inputs of one sign.
