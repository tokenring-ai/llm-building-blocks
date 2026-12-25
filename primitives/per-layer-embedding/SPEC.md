# Per-layer embeddings from a token table

Gemma 4's small models give every layer its own small embedding of each token, `dim` numbers wide. It comes from a second, wide
embedding table and from the token's ordinary embedding. At the end of a layer it is multiplied into a narrow projection of the hidden
state, and the result is projected back and added. Per-layer embeddings that are looked up by a hash of several tokens are another
thing: see [`ngram-memory`](../ngram-memory/SPEC.md).

The three operations are what lies between the products with learned matrices, which are [`dense-matmul`](../dense-matmul/SPEC.md)'s:

1. once a call: `projected = embeddings * projection`, then **`inputs`**;
2. at the end of each layer: `a = x * gate matrix`, **`gate`**, `y = a * output matrix`, **`add`**.

This file fixes the arithmetic. [`reference.py`](reference.py) is the same as code, in float64, and decides any disagreement.

## Shapes

All tensors are float32, row-major and without padding. `m` is the number of tokens, `h` the hidden size. Tokens do not see each other.

| Tensor | Shape | |
|---|---|---|
| `rows` | `[m][layers][dim]` | the tokens' rows of the second table, as stored |
| `projected` | `[m][layers][dim]` | the projection of the tokens' embeddings |
| `gain` | `[dim]` | weight of the norm of `projected` |
| `inputs` | `[m][layers][dim]` | the per-layer embeddings |
| `a` | `[m][dim]` | the narrow projection of the hidden state |
| `x`, `y` | `[m][h]` | the hidden state, and what is added to it |
| `norm` | `[h]` | weight of the norm of `y` |

`rms(v) = v / sqrt(mean(v^2) + eps)`, the mean over the last axis.

## Operations

### `inputs`: `projected, rows, gain` -> `inputs`

```
p      = rms(projected / sqrt(hidden)) * gain
inputs = (rows * sqrt(dim) + p) / sqrt(2)        with table = 1
inputs = p                                       with table = 0, and there is no `rows`
```

The division by `sqrt(hidden)` only matters beside `eps`. Parameters: `m`, `layers`, `dim`, `hidden` (the model's hidden size, only a number here), `eps`, `table`.

### `gate`: `a, inputs` -> `a`, which may be in place

```
a[t] = gelu(a[t]) * inputs[t][layer]
gelu(z) = z / 2 * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 z^3)))
```

`1 + tanh(u) = 2 / (1 + exp(-2 u))` is the same and keeps its digits for a very negative `u`. Parameters: `m`, `layers`, `dim`, `layer` (0 to `layers - 1`).

### `add`: `x, y, norm` -> `x`, in place

```
x[t] = (x[t] + rms(y[t]) * norm) * scale
```

`scale` is a number of the layer. Parameters: `m`, `h`, `eps`, `scale`.

## In the published models

`eps` is 1e-6 and `dim` 256; Gemma 4 E2B has `h` 1536 and 35 layers. In Transformers the table's rows are scaled by `sqrt(dim)` as they are looked up. A
token that is not text (an image) takes the rows of the padding token, 0. Nothing is rounded on purpose here; the published code runs in bfloat16 if the
model is loaded so.

## Accuracy

Each row is compared with the float64 reference by the L2 norm of its error, divided by the size of what was added up for it: the row
of the absolute values of both addends for `inputs` and `add`, and for `gate` the row of `|a * inputs|` before the change, since float32
loses the digits of `z^3` in the exponent where the result is nearly nothing anyway. The bounds are in [`cases.py`](cases.py).
