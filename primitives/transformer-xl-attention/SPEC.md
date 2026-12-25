# Attention with Transformer-XL's relative positions

The self-attention of Conformer audio encoders (FastConformer, Parakeet, and the audio part of several language models). A whole clip is there at
once, so every row sees every other row, before and after it: no causal mask and no cache. Where rows lie relative to each other enters the
logits through a second dot product: of the query, plus a learned bias, with a vector that belongs to the distance.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## How it differs from the other attentions here

- [`encoder-attention`](../encoder-attention/SPEC.md) also sees all rows, but positions are rotations of queries and keys, done before. Here they are a
  second product within the logits. With `pos`, `u` and `v_bias` all zero, `attend` is that operation with `begin = 0`, `end = valid`.
- [`relative-attention`](../relative-attention/SPEC.md) adds one number for each distance that a separate small vector `r` makes with a table,
  the same table for all heads, over a causal cache with a sink and a gate. Here the query itself is multiplied with a row for each distance, of its
  own for each head and as wide as a key, and distances have both signs.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| the norm of the hidden state, projections to queries, keys and values | not here |
| sinusoids of the distances, times a learned matrix: `pos` | not here, but see below; the same for each clip of a length, so it can be kept |
| logits, softmax, weighted sum of the values | `attend` |
| the output projection | not here |

## Shapes

Row-major and contiguous, all float32. A row is a time step of the encoder.

| Tensor | Shape | |
|---|---|---|
| `q`, `k`, `v` | `[n][heads][dim]` | queries, keys, values |
| `pos` | `[2 n - 1][heads][dim]` | row `i` belongs to the distance `n - 1 - i`: from `n - 1` (the key is the first row, the query the last) down to `-(n - 1)` |
| `u`, `v_bias` | `[heads][dim]` | what is added to the query before its product with a key, and before that with a position |
| `y` | `[n][heads][dim]` | output; not the same memory as an input |

| Parameter | |
|---|---|
| `n`, `heads`, `dim` | rows, heads, channels of a head |
| `valid` | how many rows count, 0 to `n`; the rest is padding |
| `scale` | the factor of the logits; in all models `1 / sqrt(dim)` |

The parameters `spread` and `trend` only shape the test data.

## Operation

### `attend`: `q, k, v, pos, u, v_bias` -> `y`

For row `r < valid` and head `h`:

```
s[j] = scale * sum over c of ((q[r][h][c] + u[h][c]) * k[j][h][c] + (q[r][h][c] + v_bias[h][c]) * pos[n - 1 - r + j][h][c])      for j < valid
w[j] = exp(s[j]) / sum over j' < valid of exp(s[j'])
y[r][h][c] = sum over j < valid of w[j] * v[j][h][c]
```

- **`n - 1 - r + j` is the row of the distance `r - j`**: positive if the key lies before the query. Published code multiplies all queries with all of `pos` and
  then shifts the lines of the result against each other ("rel_shift"); that is the same.
- **Rows from `valid` on get zeros.** Nothing may depend on what the padding holds: rows `valid ..` of `q`, `k`, `v`, and the rows of `pos` that only
  they need (the first and the last `n - valid`). In the tests those hold 1e15.
- **The exponentials must not overflow or all vanish.** Subtracting the largest `s[j]` first is the usual way.
- An implementation computes with about float32 precision, may order the sums as it likes, and may treat subnormal numbers as zero.

## Where `pos` comes from

Models multiply sinusoids of the distance by a learned matrix without a bias, `[heads * dim][heads * dim]`, one for each layer. With `width = heads * dim`,
the sinusoids are

```
table[i][2 a]     = sin((n - 1 - i) * 10000^(-2 a / width))
table[i][2 a + 1] = cos((n - 1 - i) * 10000^(-2 a / width))
```

`positions` in `reference.py` computes them. It is not an operation: it is needed once for the longest clip, and shorter ones use its middle rows.

## How models differ

- **NeMo's** `RelPositionMultiHeadAttention` and **Transformers'** Parakeet encoder have the formulas above. NeMo sets the weights of masked keys to zero
  after the softmax and so gives zeros for the padding, as here; Transformers' output there differs. It means nothing in either.
- **`u` and `v_bias`** may belong to each layer or be shared by all of them ("untie_biases"). Without them, pass zeros.
- **Limited context** (each row sees only some rows before and after it, as in streaming models) is not here, and neither is the local attention
  that NeMo offers for long clips, nor a cache of earlier rows.
- **The first Transformer-XL** is a decoder: causal, with the rows of an earlier segment as further keys.

## Accuracy

One head of one row at a time, `|got - want| / (|want| (1 + a))` in L2 norms, where `a` is `|scale|` times the sum of the absolute values of all products
in a logit, averaged over the keys by their weights: the size of the terms that a logit is made of, as in
[`encoder-attention`](../encoder-attention/SPEC.md). The bounds and where they come from are in [`cases.py`](cases.py). The hard cases are weights that are nearly equal
over thousands of rows, whose sums must not drift, and logits that rise or fall by hundreds along the rows.

## Sources

Compared in float64: `RelPositionMultiHeadAttention` and `RelPositionalEncoding` of NVIDIA NeMo at `ddcb2d6935045a556329f1afa653b8d918c36479` (v2.5.0), and
`ParakeetEncoderAttention` with its relative positions of Hugging Face Transformers at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (both Apache-2.0; no code
was taken). With and without padding, `y` agrees to 6e-15 and the sinusoids to 3e-14. The formulas are those of Transformer-XL
([arXiv:1901.02860](https://arxiv.org/abs/1901.02860)).
