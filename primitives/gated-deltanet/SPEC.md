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

### `step`: `qkv, z, alpha, b, conv, a, dt, norm, history, state` -> `out`, and `history` and `state` in place

Everything between the layer's input projections and its output projection, for `n` sequences of `m` new tokens each. It is meant for decoding, where
`m` is 1 or a few.

| Tensor | Shape | |
|---|---|---|
| `qkv` | `[n][m][c]` | the projections: all queries `[nk][dk]`, all keys `[nk][dk]`, all values `[nv][dv]`; `c = 2 nk dk + nv dv` |
| `z` | `[n][m][nv][dv]` | the projection that gates the output |
| `alpha`, `b` | `[n][m][nv]` | the projections for the decay and for `beta` |
| `conv` | `[c][taps]` | the convolution's weights, the oldest token first |
| `a`, `dt` | `[nv]` | `a = -exp(A_log)`; `dt_bias` |
| `norm` | `[dv]` | the norm's weights |
| `history` | `[n][taps - 1][c]` | `qkv` of the last tokens before these, the oldest first; zeros at a sequence's start; in place |
| `state` | `[n][nv][dk][dv]` | as above, a sequence each; in place |
| `out` | `[n][m][nv][dv]` | output, the input of the output projection |

For each sequence `s`, with `x[i]` its row `i` of `qkv` and `x[-1], x[-2], ..` the rows of its history from the last one back:

```
u[t][j]  = sum over i < taps of conv[j][i] * x[t - (taps - 1) + i][j]
u        = u * sigmoid(u)                                             SiLU
q, k, v  = u[t] split as `qkv` is
g        = a[h] * log(1 + exp(alpha[t][h] + dt[h])),   beta = sigmoid(b[t][h])
y        = delta(q, k, v, g, beta, state[s])           with l2norm = 1
out[t][h] = y[t][h] / sqrt(mean(y[t][h]^2) + eps_out) * norm * z[t][h] * sigmoid(z[t][h])
history  = the last taps - 1 of the rows .., x[m - 2], x[m - 1]       exact copies
```

Parameters: `m`, `n`, `nk`, `nv`, `dk`, `dv`, `eps` and `periodic` as above, `taps` (4 in the published models) and `eps_out`, which is `rms_norm_eps`
(1e-6 there). The state and the history do not depend on how the tokens are divided into calls.

The published layers are `Qwen3NextGatedDeltaNet` and `Qwen3_5GatedDeltaNet` in `transformers`. They compute the same and differ in the projections:

- Qwen3.5 has one for each: `in_proj_qkv`, `in_proj_z`, `in_proj_a` (`alpha` here) and `in_proj_b`, in the order above.
- Qwen3-Next has two, sorted by key head: `in_proj_qkvz` gives for each key head its query, its key, the values of its `nv / nk` value heads and their
  `z`; `in_proj_ba` gives for each key head `b` and then `alpha` of its value heads. The rows of these two weights must be put into the order above
  once. `conv1d` already has it.

The reference agrees with both layers, run in float64 (version 5.27.1), to 2e-13 in `out` and 9e-14 in `state`, one token at a time and together.

## What is outside

The first two are outside of `delta`; `step` has them, except for the projections.

- **The gates' activations.** `beta = sigmoid(b)` and `g = -exp(A_log) * softplus(a + dt_bias)`, where
  `a` and `b` are projections of the layer's input, and `A_log` and `dt_bias` are weights by value head.
- The projections at both ends, the short causal convolution and SiLU that make `q`, `k` and `v`, and the
  norm and gate of the output.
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

**A query with one entry far larger than the others.** Where it meets a row of zeros in the state, `y` is what the other entries bring. `kind` HUGE in the test cases has a ratio of 10^4. The kernels with pairs of
float16 numbers hold a query relative to its size, and their error passes the bound at a ratio of 10^5 (`cuda-chunked`) or 3 * 10^5 (`cuda-strata`, `cuda-tcgen05`). The others compute in float32
and lose nothing up to 10^12.

**`step`.** Its bounds are those of `delta`. The same formulas token by token in plain float32 have errors of up to 9.4e-7 (`out`) and 1.2e-6 (`state`)
in the test cases; the two implementations have 9.8e-7 and 1.1e-6. The norm at the end hides nothing: where a query is
nearly at right angles to what is stored, `y` is the small remainder of a sum, and `out` has its relative error. In 6 of 450 random cases, most of them with narrow
heads, `cpu-avx512-step` was above the bound in `out`: by up to 2.3 times, and once 1.1e-5, where plain float32 had 2.1e-5. In those heads `y` was 0.2 to 24% of the sum of
its terms' sizes, and other divisions into calls gave from half to twice the error, one token at a time included. `cuda-joined-step` stayed below 1.6e-6 in the 300 of them that it takes.

## When joining the steps pays

Microseconds for a layer of Qwen3-Next-80B (`nk` 16, `nv` 32) on an RTX PRO 6000 Blackwell Max-Q. "Separate" is `short-convolution/cuda-tr-infer`, a kernel for the gates,
`cuda-chunked` and a kernel for the norm; `cuda-chunked` takes one sequence a call. "In a chain" has a kernel before and one after, as in a model, and counts them.

| `n` | `m` | `cuda-joined-step` | separate | in a chain: joined | separate |
|---|---|---|---|---|---|
| 1 | 1 | 6.2 | 6.5 | 7.2 | 9.1 |
| 1 | 2 | 8.7 | 8.7 | 9.7 | 10.2 |
| 1 | 3 | 11.0 | 10.0 | 12.1 | 11.5 |
| 1 | 4 | 13.4 | 11.2 | 14.1 | 12.7 |
| 1 | 8 | 22.7 | 11.5 | 23.8 | 13.6 |
| 2 | 1 | 6.4 | 11.3 | 7.3 | 13.4 |
| 4 | 1 | 7.0 | 20.9 | 7.9 | 23.2 |
| 8 | 1 | 11.3 | 39.7 | 12.4 | 41.8 |
| 16 | 1 | 19.5 | 77.6 | 24.1 | 80.8 |

The times are of one session; another gave 0.3 more for the joined kernel. So: a token for one sequence gains nothing certain by itself and 21% in a chain, several sequences much more, and **from 3 tokens of one sequence on the separate calls are
faster**, because `cuda-chunked` takes the tokens together and the joined kernel one after the other. Part of the gain with several sequences is that they share a launch: three
separate kernels that take all sequences at once need 14.4 for 8 and 21.9 for 16.

On a CPU joining changes little: `cpu-avx512-step` takes 119 us for one token against 121 for the library's calls one after the other (one thread of a Xeon Max 9470), and
277 against 295 for 8 tokens.
