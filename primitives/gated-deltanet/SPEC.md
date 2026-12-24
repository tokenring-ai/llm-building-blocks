# Gated DeltaNet recurrence

The linear attention of Gated DeltaNet layers: a matrix per head that is carried from token to token
in place of a KV cache. Each token fades the matrix by a scalar, corrects what it stores under the
token's key towards the token's value (the delta rule), and reads it with the token's query.
Qwen3-Next and Qwen3.5 use it in three layers out of four.

Paper: [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464).
This file fixes the exact inference arithmetic. [`reference.py`](reference.py) is the same thing as
code, in float64, and decides any disagreement.

## Shapes

All tensors are float32, row-major and contiguous. `m` is the number of tokens, `nk` the number of key
heads, `nv` the number of value heads (a multiple of `nk`), `dk` and `dv` the sizes of a key and a value.

| Tensor | Shape | |
|---|---|---|
| `q`, `k` | `[m][nk][dk]` | queries and keys |
| `v` | `[m][nv][dv]` | values |
| `g` | `[m][nv]` | log of the decay, 0 or less |
| `beta` | `[m][nv]` | how far to correct, 0 to 1 |
| `state` | `[nv][dk][dv]` | the memory, updated in place |
| `y` | `[m][nv][dv]` | output |

Qwen3-Next-80B has `nk` 16 and `nv` 32; Qwen3.5 has `nk` 16 and `nv` 16 to 64; `dk` and `dv` are 128.

## Operation

### `delta`: `q, k, v, g, beta, state` -> `y`, and `state` in place

For each value head `h`, with `K` its key head, and each token `t` in order:

```
q' = q[t][K],  k' = k[t][K]
if l2norm:  q' = q' / sqrt(sum(q'^2) + eps),  k' = k' / sqrt(sum(k'^2) + eps)
q' = q' / sqrt(dk)

S     = S * exp(g[t][h])
d     = beta[t][h] * (v[t][h] - k'^T S)        [dv]
S     = S + k' d^T
y[t][h] = q'^T S                               [dv]
```

`S` is `state[h]`: what the previous call left, or zeros at the start of a sequence. `y` reads the
state after the token's own update. Running `m` tokens in one call or in several gives the same result.
A call is one sequence; several sequences are several calls, each with its own state.

Parameters: `m`, `nk`, `nv`, `dk`, `dv`, and

- `l2norm`: 1 if the operation normalises `q` and `k`, 0 if they are taken as they are;
- `eps`: inside the square root, added to the sum of squares (1e-6 in the published models);
- `periodic`: which key head a value head reads. 0: `K = h / (nv / nk)`, neighbours share one, as in
  Hugging Face checkpoints. 1: `K = h % nk`, as in GGUF files, whose converter reorders the value heads.

## What is outside

- **The gates' activations.** `beta = sigmoid(b)` and `g = -exp(A_log) * softplus(a + dt_bias)`, where
  `a` and `b` are projections of the layer's input, and `A_log` and `dt_bias` are weights by value head.
- The input projection, the short causal convolution and SiLU that make `q`, `k` and `v`, and the
  normalised, gated output projection.
- A decay by channel in place of the scalar `g` (Kimi Delta Attention), which is another operation.

## Where implementations differ

- The state's layout. Here it is `[key][value]`, as in `transformers` and `flash-linear-attention`;
  llama.cpp keeps `[value][key]`.
- The norm. Some engines divide by `max(|x|, eps)` instead, which is the same to within rounding
  unless a row is very small. To do that, normalise first and pass `l2norm = 0`.
- Blocks of tokens. For long inputs the recurrence is usually rewritten as matrix products over blocks
  of 16 to 64 tokens. That is an implementation's choice: it computes the same thing.

## Accuracy

Each output is compared with the float64 reference: `y` one token at a time, `state` one head at a
time. The bounds are in [`cases.py`](cases.py).

**The error grows with length where nothing is forgotten.** When the keys are nearly equal and the decay
is almost 1, no rounding error fades, so those of all tokens add up. Measured over 1,500 such tokens
(`kind` ALIGNED in `cases.py`, `nk` 1, `nv` 2, the norm on); the longest test case of that kind has 600:

| | `y` | `state` |
|---|---|---|
| `cpu-avx512`, blocks of 16 | 2.7e-6 | 2.7e-6 |
| `cpu-avx512`, one token at a time | 1.8e-6 | 1.4e-6 |
| `cuda-chunked`, chunks of 16 | 2.6e-6 | 2.5e-6 |
| `cuda-chunked`, one token at a time | 1.8e-6 | 1.4e-6 |

Some of these are above the bounds, which hold for the test cases.

**Mind the exponential.** `exp(g)` for `g` near 0 is where a kernel loses most here. CUDA's `expf` errs to
one side there: with it the same tokens gave 1.7e-5 to 2.0e-5, in chunks and one at a time. `1 + expm1(g)`,
or a series about 0, does not. With ordinary
random inputs the error does not grow: over 1,500 tokens it stays below 1e-6 for both.
