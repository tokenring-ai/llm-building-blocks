# Kimi Delta Attention

The recurrence of Kimi Delta Attention (KDA), a linear attention. A head keeps a matrix `S` instead
of a list of past keys and values. Each token lets every key channel of `S` fade at its own rate,
corrects what `S` returns for the token's key towards the token's value, and reads `S` with its query.

Paper: [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692).
This file fixes the exact inference arithmetic. [`reference.py`](reference.py) is the same thing as
code, in float64, and decides any disagreement.

## Shapes

All tensors are float32, row-major and contiguous. `m` is the number of tokens, `dk` and `dv` the
channels of a head's keys and values.

| Tensor | Shape | |
|---|---|---|
| `q`, `k` | `[m][heads][dk]` | queries and keys, not normalised |
| `v` | `[m][heads][dv]` | values |
| `g` | `[m][heads][dk]` | logarithm of the decay, at most 0 |
| `beta` | `[m][heads]` | write strength, 0 to 1 |
| `state` | `[heads][dk][dv]` | `S`, float32 between calls too |
| `y` | `[m][heads][dv]` | output |

## Operation

### `scan`: `q, k, v, g, beta, state` -> `y`, and `state` in place

For each head, for each token in order:

```
q'    = q / sqrt(sum(q^2) + qk_eps) / sqrt(dk)
k'    = k / sqrt(sum(k^2) + qk_eps)
S     = exp(g)[:, None] * S                   each key channel decays
delta = beta * (v - S^T k')                   S has already decayed
S     = S + k' delta^T
y     = S^T q'                                S already holds this token
```

Parameters: `m`, `heads`, `dk`, `dv`, `qk_eps`.

`m` tokens in one call and the same tokens over several calls, each starting from the state the last
one left, are the same computation, up to rounding. A new sequence starts from a state of zeros. The state never
grows without limit: `|k'| < 1`, so for `g <= 0` and `0 <= beta <= 1` a token cannot increase what
was there, only add its own `beta v`.

Implementations may treat subnormal numbers as zero.

**Inside the operation:** the normalisation of `q` and `k`, the factor `1 / sqrt(dk)` and `exp(g)`.
**Before it:** the projections, the short convolution and SiLU of `q`, `k` and `v`; the forget gate
that makes `g`; the sigmoid of `beta`. **After it:** the RMS norm, output gate and projection.

The test cases also have the parameters `chunk` (the harness's binding makes calls of at most this
many tokens) and `lower` and `repeat` (how the inputs are drawn). They are not part of the arithmetic.

## How models differ

- **The gate.** With `f` the gate's projection plus its bias and `A_log` a value per head,
  Kimi Linear has `g = -exp(A_log) * softplus(f)`, which has no lower limit; GLM-5-Next has
  `g = lower_bound * sigmoid(exp(A_log) * f)`. Both are computed before this operation.
- **`qk_eps`** is 1e-6 in Transformers and in
  [flash-linear-attention](https://github.com/fla-org/flash-linear-attention); llama.cpp uses the
  model's RMS norm epsilon, 1e-5 for Kimi Linear.
- **`1 / sqrt(dk)`** is in the published code, not in the paper. The RMS norm that follows hides it.
- **The state's layout.** llama.cpp stores the transpose, `[heads][dv][dk]`.
- **Gated DeltaNet** is the case of one decay for all channels of a head: fill `g` with it.

## Accuracy

`y` is compared with the float64 reference one token at a time, and `state` one head at a time. The
bounds are in [`cases.py`](cases.py).
