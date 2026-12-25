# Attention of a vision encoder

The attention of the transformers that turn an image into embeddings for a language model. All patches are there at once, so every
patch sees every other: there is no causal mask and no cache. Where a patch lies in the image enters through **rotary positions in two
dimensions**: some channels of the queries and keys turn with the patch's line, the others with its column. Some models let most layers see
a square window only.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## The whole mechanism, and which part is here

| Step | Where |
|---|---|
| position tables, norm of the hidden state, projections to queries, keys and values, their norms | not here |
| turn queries and keys by the patch's position | `rotate`, once for `q` and once for `k` |
| logits, softmax, weighted sum of the values | `attend` |
| the output projection, the feed-forward layer, merging patches | not here |

## Shapes

Row-major and contiguous; numbers are little-endian. A row is a patch.

| Tensor | Type and shape | |
|---|---|---|
| `x` | float32 `[n][heads][dim]` | `rotate`: queries or keys, **changed in place** |
| `pos` | int32 `[n][2]` | the two coordinates of each row; absolute values below 2^24 |
| `freq` | float32 `[dim / 2]` | the frequency of each pair of channels: radians for a step of 1 |
| `q`, `k`, `v` | float32 `[n][heads][dim]` | `attend`: queries, keys, values |
| `begin`, `end` | int32 `[n]` | the rows that each row sees; only if `ranges` is not 0 |
| `y` | float32 `[n][heads][dim]` | output; not the same memory as an input |

| Parameter | |
|---|---|
| `n`, `heads`, `dim` | rows, heads, channels of a head; `dim` is even |
| `sections` | `rotate`: parts of a head that hold their pairs for themselves; `dim` is a multiple of `2 * sections` |
| `adjacent` | `rotate`: how channels pair up within a section, see below: 0 or 1 |
| `split` | `rotate`: pairs before this one turn with the first coordinate, 0 to `dim / 2`; usually `dim / 4` |
| `scale` | `attend`: the factor of the dot products |
| `ranges` | `attend`: 0: every row sees all rows, and there is no `begin` and `end`. Any other value: they are there. (1, 2 and 3 tell apart how the test data make them.) |

The parameters `columns`, `offset`, `base`, `mixed`, `window`, `spread` and `trend` only shape the test data.

## Operations

### `rotate`: `x, pos, freq` -> `x`

The `dim / 2` pairs of a head are counted through all its sections. Pair `j` consists of the channels `a` and `b`:

```
width = dim / sections                       channels of a section
s = j / (width / 2), rounded down            its section
i = j % (width / 2)                          its place there

adjacent = 0:   a = s * width + i            b = a + width / 2        (the two halves of the section)
adjacent = 1:   a = s * width + 2 i          b = a + 1                (neighbours)
```

With `adjacent = 1` that is `a = 2 j`, whatever `sections` is.

It turns by an angle that is the same for all heads:

```
t = pos[row][0] * freq[j]  if j < split,  pos[row][1] * freq[j]  otherwise

x[a], x[b]  <-  x[a] cos t - x[b] sin t,  x[a] sin t + x[b] cos t        both from the old values
```

- **The angle may be rounded to float32** before its sine and cosine are taken, as all models do. The accuracy below allows for it.
- `freq` counts as the float32 numbers it holds: how a model rounds its frequencies is not part of the operation.

Usually the pairs of either coordinate have the same `dim / 4` frequencies, `freq[j] = base^(-(j % (dim / 4)) / (dim / 4))`.

### `attend`: `q, k, v` (`, begin, end`) -> `y`

For row `r` and head `h`, with `begin = 0` and `end = n` if they are not given:

```
s[j] = scale * sum over c of q[r][h][c] * k[j][h][c]       for j = begin[r] .. end[r] - 1
w[j] = exp(s[j]) / sum over j' of exp(s[j'])
y[r][h][c] = sum over j of w[j] * v[j][h][c]
```

- `0 <= begin[r]` and `end[r] <= n`. A row need not see itself, and rows may see any ranges, in any order.
- **A row that sees nothing** (`begin[r] >= end[r]`) gets zeros.
- **The exponentials must not overflow or all vanish.** Subtracting the largest `s[j]` first is the usual way.
- **All inputs are finite**, also in rows that nobody sees. Those must not matter; in the tests they hold 1e15. An implementation may multiply
  them by a weight of 0.
- An implementation computes with about float32 precision, may order the sums as it likes, and may treat subnormal numbers as zero.

## Padding and windows

`begin` and `end` stand for the masks that vision encoders use:

- **Several images or frames one after the other:** a row sees those of its own image.
- **Padding:** the first `valid` rows are real: `begin = 0`, `end = valid` for all rows. The outputs of the others mean nothing in the model,
  but are defined here all the same.
- **Square windows** of `size` x `size` patches: sort the rows by window, so that each window is a range.

```
key[r]  = (line[r] / size, column[r] / size), rounded down
order   = the rows sorted by key, lines first; rows of the same key stay in their order
begin, end of a sorted row = the first place with its key, and the one after the last
```

  All layers can work on the sorted rows, positions and all, because a layer without windows does not care about the order. Sort once before
  the first layer and undo it after the last.

## How models differ

| | `sections` | `adjacent` | First coordinate | `base` | `scale` |
|---|---|---|---|---|---|
| Qwen2.5-VL, Qwen3-VL, GLM-4V | 1 | 0 | line | 10000 | `1 / sqrt(dim)` |
| Gemma 4 | 2 | 0 | column | 100 | 1 (queries and keys are normalised) |
| Muse Glimmer | 2 | 1 | column, both counted from 1 | 10000 | `1 / sqrt(dim)` |
| Pixtral as in Transformers | 1 | 0 | line | 10000, see below | `1 / sqrt(dim)` |
| SigLIP | no rotation | | | | `1 / sqrt(dim)` |

- **Which coordinate comes first** is up to whoever fills `pos`, and so are an offset and the order of the patches.
- **Pixtral** shares one series of `dim / 2` frequencies between the coordinates: `freq[j] = base^(-4 j / dim)` for the first `dim / 4` pairs,
  and `base^(-(4 (j - dim / 4) + 2) / dim)` for the others.
- **Pairs in another order.** The products of queries and keys stay the same if the channels of both are permuted alike. A layout that is not
  here (the coordinates taking turns from pair to pair, say) becomes one that is by permuting the rows of the two projection matrices.
- **Windows.** Qwen2.5-VL has windows in all but a few chosen layers, Muse Glimmer in all but every fourth and the last.
- **One dimension.** With `split = dim / 2` and `sections = 1` this is the ordinary rotary embedding, as audio encoders use it.
- **Reduced precision.** Logits in vision encoders can be large, and rounding queries, keys or weights to float16 or bfloat16 makes a less accurate
  operation than this one.

## Accuracy

Both outputs are compared with the float64 reference one head of one row at a time, by `|got - want| / (|want| (1 + a))` in L2 norms.

- `rotate`: `a` is the largest angle of the row, in radians, because float32 rounds an angle in proportion to its size.
- `attend`: `a` is `|scale| * sum over c of |q[c] k[j][c]|`, averaged over the rows `j` by their weights: the size of the terms that a logit is made
  of, as in [`kv-attention`](../kv-attention/SPEC.md).

The bounds and where they come from are in [`cases.py`](cases.py). The hard cases are weights that are nearly equal over thousands of rows, whose
sums must not drift, and logits that range over hundreds, rising or falling along the rows.

## Sources

Compared in float64 with Hugging Face Transformers at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (Apache-2.0; no code was taken): the rotary classes and
functions of `qwen3_vl`, `qwen2_5_vl`, `glm4v`, `gemma4` and `pixtral`, and `eager_attention_forward` of `qwen3_vl` (each window by itself) and
`gemma4` (with a mask). All agree to 2e-15. The order of the windows equals that of `get_vision_window_index`. Neighbouring pairs were compared
with a product of complex numbers by the formula of llama.cpp's `build_rope_2d` (MIT). The positions of Muse Glimmer are as llama.cpp has them.
Zeros for a row that sees nothing are tr-infer's rule; the published code gives NaN there.
