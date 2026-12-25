# Wide residual

The residual connection of Mistral Large 5. A token carries `hc` streams of `h` numbers in place of one. Before each block
(attention or recurrence, feed-forward) the streams are added up into the block's one input row, each with a weight, and the
sum is normalised. After it, every stream forgets a small part of itself and takes in the block's output with a weight of
its own. The weights are learned numbers of the layer: unlike the gates of [`hyper-connections`](../hyper-connections/SPEC.md)
and [`sinkhorn`](../sinkhorn/SPEC.md), they do not depend on the token.

No paper is known to describe it. The published form is `wide_residual.py` of Mistral's
[vLLM for these models](https://github.com/mistral/Mistral5-NemoChonk-Preview) at `16916ca8` (in `vllm/models/mistral/mistral_large5/nvidia`:
the classes `WideResidualReadout` and `WideResidualConnection`). This file fixes the arithmetic, and
[`reference.py`](reference.py) is the same as code, in float64, and decides any disagreement.

## Shapes

All tensors are row-major and without padding, and float32 except `rows`. `m` is the number of tokens, `hc` the number of
streams, `h` the hidden size. Tokens do not see each other.

| Tensor | Shape | |
|---|---|---|
| `streams` | `[m][hc][h]` | the residual streams |
| `read` | `[reads][hc]` | weights of a read, before the sigmoid |
| `norm` | `[reads][h]` | weight of the RMS norm that follows a read, multiplied with as it is |
| `y` | `[adds][m][h]` | outputs of blocks, to be written |
| `write`, `retain` | `[hc]` | weights of a write and of what a stream keeps, before the sigmoid |
| `rows` | int32 `[n]` | `read_rows` only: which tokens to read, in any order; repeats are allowed |
| `x` | `[reads][m][h]`, `[1][n][h]` from `read_rows` | inputs of blocks |

- **`reads`** is 1 or 2. A layer with a shortcut mixture of experts reads two inputs from the same streams, each with weights and a norm of its own.
- **`adds`** is 1 or 2. Two blocks that ran side by side (the shared and the routed experts) are written as their sum.

`sigmoid(z) = 1 / (1 + exp(-z))`.

## Operations

### `read`: `streams, read, norm` -> `x`

For each read `r` and token `t`, channel by channel:

```
z       = sum over i of sigmoid(read[r][i]) * streams[t][i]          the weights are not made to sum to 1
x[r][t] = z / sqrt(mean(z^2) + eps) * norm[r]                        the mean over the h channels
```

Parameters: `m`, `hc`, `h`, `reads`, `eps`.

### `write`: `streams, y, write, retain` -> `streams`, in place

```
streams[t][i] = (1 - max_forget * sigmoid(-retain[i])) * streams[t][i]  +  2 * sigmoid(write[i]) * (sum over a of y[a][t])
```

Parameters: `m`, `hc`, `h`, `adds`, `max_forget` (0 to 1). Mind the sign of `retain`: a large one keeps everything, a very negative one
forgets `max_forget` of the stream.

### `write_read`: `streams, y, write, retain, read, norm` -> `streams, x`

`write`, then `read` of the new streams: the end of one block and the beginning of the next, whose `read` and `norm` these are.
`streams` is changed in place. It is one operation because the new numbers are at hand when they are read.
Parameters: those of both.

### `read_rows`: `streams, rows, read, norm` -> `x`

`read` of the tokens `rows[0 .. n - 1]` only, in that order: `x[0][j]` belongs to token `rows[j]`. This is the model's output head,
which needs few of a prompt's tokens. `reads` is 1. Parameters: `m`, `n`, `hc`, `h`, `reads`, `eps`.

## Published models

| Model | `hc` | `h` | `eps` | `max_forget` |
|---|---|---|---|---|
| Mistral Large 5 Nano (NemoChonk-Nano-95B-A7B) | 3 | 3072 | 1e-5 | 0.1 |
| Mistral Large 5 Flash (NemoChonk-Flash-422B-A24B) | 3 | 5632 | 1e-5 | 0.1 |

- A model starts by copying the embedding into every stream. `write` starts training where `2 * sigmoid(write) = 0.01`, `retain` where a stream keeps 0.999.
- **Rounding in the published code.** There the weights of the norm, the outputs of blocks and `x` are bfloat16. The streams are float32 or bfloat16; if they
  are bfloat16, the weights `sigmoid(..)` of a read are rounded to it too, and so are the new streams. Here everything is float32 and nothing is
  rounded on purpose.
- The published kernel can also quantise `x` to MXFP8. That is not part of this primitive.

## Accuracy

Each row (a token of a read, or one stream of one token) is compared with the float64 reference by the L2 norm of its error. That is
divided not by the size of the row, which can be nearly nothing where streams cancel, but by the size of what was added up for it:

- for `streams`: the row of `|old stream| + 2 sigmoid(write) * (sum over a of |y[a]|)`;
- for `x` of `read` and `read_rows`: the row of `sum over i of sigmoid(read[i]) |streams[i]|`, times the same normalisation and `|norm|` as `x`;
- for `x` of `write_read`: the same with the row above in place of `|streams[i]|`.

Where nothing cancels this is the relative error. The bounds are in [`cases.py`](cases.py).
