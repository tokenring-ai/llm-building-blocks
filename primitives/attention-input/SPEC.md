# The input of attention: from hidden states to queries, keys and values

What a decoder layer does before it attends: normalise the hidden states, multiply them with three matrices, cut the products into heads,
normalise the heads of queries and keys if the model does that, and turn them by their token's position. Five small steps, and every layer
of every token goes through them; together they read the activations once and write what [`kv-attention`](../kv-attention/SPEC.md) takes.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous; numbers are little-endian. `m` is the number of tokens, `h` the hidden size.

| Tensor | Type and shape | |
|---|---|---|
| `x` | float32 `[m][h]` | the hidden states; not changed |
| `norm` | float32 `[h]` | the learned scale of the input's norm |
| `wq` | `[heads * dim][h]` | weights of the queries' projection, stored as `type` says |
| `wk`, `wv` | `[kv_heads * dim][h]` | those of the keys and of the values |
| `wq_scale`, `wk_scale`, `wv_scale` | uint8 `[rows][h / 16]` | `type` 100 only |
| `wq_global`, `wk_global`, `wv_global` | float32 `[1]` | `type` 100 only; they **divide** |
| `bq`, `bk`, `bv` | float32 `[heads * dim]`, `[kv_heads * dim]` twice | only if `bias` is 1 |
| `q_norm`, `k_norm` | float32 `[dim]` | only if `head_norm` is 1: one learned scale for all heads |
| `pos` | int32 `[m]` | only if `rot` is not 0: each token's row of `rope`, 0 to `cap - 1`, in any order, repeated or not |
| `rope` | float32 `[cap][rot / 2][2]` | only if `rot` is not 0: cosine and sine of the angle of each pair of channels |
| `q` | float32 `[m][heads][dim]` | output |
| `k`, `v` | float32 `[m][kv_heads][dim]` | outputs |

No output shares memory with an input or with another output.

| Parameter | |
|---|---|
| `m`, `h` | tokens, hidden size |
| `heads`, `kv_heads`, `dim` | heads of the queries, heads of keys and values, channels of a head. Nothing ties `heads * dim` to `h`. |
| `type` | how the three matrices are stored, see below |
| `bias`, `head_norm` | 0 or 1 |
| `eps`, `head_eps` | the epsilons of the two norms, both larger than 0 |
| `rot` | how many channels of a head turn, from its first: even, 0 to `dim` |
| `adjacent` | how these channels pair up: 0 or 1 |
| `cap` | rows of `rope` |

The parameters `base`, `turn`, `spread`, `peak` and `gain` only shape the test data.

`kv_heads` smaller than `heads` (grouped queries) changes nothing but the size of `k` and `v`: they are **not** repeated for the query heads.

### Weights

| `type` | Format | `h` is a multiple of | Element type, bytes of a row |
|---|---|---|---|
| 8 | `Q8_0` | 32 | uint8, `34 * h / 32` |
| 12 | `Q4_K` | 256 | uint8, `144 * h / 256` |
| 30 | bfloat16 | 1 | uint16, `2 h` |
| 100 | NVFP4 | 16 | uint8, `h / 2`, and `h / 16` of scales |

The numbers are those of [`moe-experts`](../moe-experts/SPEC.md). `Q8_0` and `Q4_K` are byte for byte the blocks of
[the block-quantized matrix product](../quantized-matmul/SPEC.md#blocks). bfloat16 is the upper half of a float32. NVFP4 is `format` 0 of
[the matrix product with NVFP4 weights](../float-quant-matmul/SPEC.md#shapes): the first of two columns is in the low four bits, and

```
weight[r][j] = e2m1(code[r][j]) * e4m3(scale[r][j / 16]) / global
```

Scale codes are `0` to `0x7e`; `global` is positive and finite, and so is its reciprocal. All weights are finite.

## Operation

### `prepare`: `x, norm, wq, wk, wv, ...` -> `q, k, v`

For each token `t`:

```
u = x[t] * norm / sqrt(mean of x[t]^2 + eps)                              the mean over all h; epsilon inside the root

q[t] = wq . u + bq          [heads * dim],    read as [heads][dim]        the biases only if `bias`
k[t] = wk . u + bk          [kv_heads * dim], read as [kv_heads][dim]
v[t] = wv . u + bv          [kv_heads * dim], read as [kv_heads][dim]

if head_norm, for each head a of q[t], and of k[t] with k_norm:
    a = a * q_norm / sqrt(mean of a^2 + head_eps)                         the mean over the head's own dim channels

for each head a of q[t] and of k[t], and each pair i = 0 .. rot / 2 - 1:
    c, s = rope[pos[t]][i]
    j, l = i, i + rot / 2     if adjacent = 0                             the two halves of the channels that turn
    j, l = 2 i, 2 i + 1       if adjacent = 1                             neighbours
    a[j], a[l] = a[j] c - a[l] s,  a[j] s + a[l] c                        both from the old values
```

- The order is fixed: bias, then the head's norm (over **all** its channels, also those that do not turn), then the rotation.
- Channels from `rot` on are not turned. `v` is neither normalised nor turned.
- With `adjacent = 0` and `rot < dim` the halves are those of the first `rot` channels, not of the head.
- **Nothing is rounded in between.** `u` is not part of the result, and an implementation may move the factor `1 / sqrt(...)`
  behind the products, for instance. It computes with about float32 precision, may order sums as it likes, and may treat subnormal
  numbers as zero. Rounding `u` to 8 bits or to one float16 is another, less accurate operation.
- **A token that is all zero** gives the biases, or zeros. The epsilons see to it that nothing is divided by zero.
- `x` is finite and below 1e15 in size, so that its squares can be added in float32. Rows of `rope` that no token uses must not matter;
  in the tests they hold NaN.

## Why the angles come as a table

An implementation could compute the angles from positions and a base. A table of cosines and sines was chosen, because

- models differ in the angles and in nothing else: scaled bases (linear, NTK-aware, YaRN, Llama 3's), positions with several coordinates,
  sections of channels for time, line and column. All of that is a table; none of it need be in a kernel. YaRN's factor on queries and keys is a
  factor of both, cosine and sine (they need not lie on the unit circle).
- a table is made once for all layers and all steps, in float64 if one likes. Large positions times a frequency in float32 lose digits, and
  how many is then the model's business and not this operation's.
- reading it costs next to nothing: 1 KB a token.

A text model fills row `p` with the angles of position `p`, up to its context length, and passes positions. A model whose tokens
have several coordinates makes one row for each token of the batch and passes `pos = 0, 1, 2, ...`.

```
angle of pair i at position p = p * base^(-2 i / rot)                     the usual frequencies, before any scaling
```

## How models differ

| | `bias` | `head_norm` | `rot` | `adjacent` |
|---|---|---|---|---|
| Llama 2, 3 in Hugging Face's order, Mistral | 0 | 0 | `dim` | 0 |
| the same as Meta published them, and in GGUF files | 0 | 0 | `dim` | 1 |
| Qwen2, Qwen2.5 | 1 | 0 | `dim` | 0 |
| Qwen3, Qwen3-MoE | 0 | 1 | `dim` | 0 |
| GLM-4 | 1 | 0 | `dim / 2` | 1 |

- **The two orders of a Llama** have the rows of `wq` and `wk` permuted within each head, and give the same attention.
- **A bias on some of the three only:** pass zeros for the others.
- **Not here:** norms that subtract a mean, norms over all heads together (OLMo 2), a norm of the values, one matrix for all three (GPT-NeoX, Phi-3: cut its
  rows into three), latent projections (DeepSeek), and writing the cache, whose layout is its owner's.

## Accuracy

Each output is compared with the float64 reference one head of one token at a time, by `|got - want| / |want|` in L2 norms over the head's channels.
The bounds and where they come from are in [`cases.py`](cases.py). What makes it hard: one column of `x` that is hundreds of times larger than the
others, stretches of columns of very different sizes, and tokens of very different sizes.

## Speed

Is one operation faster than its five steps one after another? Both were timed on the same inputs in one process, taking turns; the
median counts. The steps are a kernel for the norm, the fastest `mul` of this repository for each of the three matrices
([`quantized-matmul`](../quantized-matmul/SPEC.md), [`float-quant-matmul`](../float-quant-matmul/SPEC.md),
[`dense-matmul`](../dense-matmul/SPEC.md)), and one that does heads and rotation. Both sides meet the bound.
`h = 4096` is Llama 3 8B (32 and 8 heads of 128 channels, no norm of heads), `h = 2560` is Qwen3 4B (20 and 8 heads of 128, with it).

**RTX PRO 6000 Blackwell**, `cuda-tensor-core`, microseconds, **joined** / steps. The launches of the steps follow each other on one stream
with no waiting in between:

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **11.9** / 25.2 | **20.9** / 39.9 | **24.6** / 41.0 | **55.1** / 70.2 | **174.3** / 212.3 |
| `Q4_K` | 4096 | **11.4** / 20.2 | **18.0** / 34.2 | **21.6** / 34.9 | **53.6** / 68.8 | **168.7** / 211.9 |
| bfloat16 | 4096 | **16.3** / 25.2 | **17.5** / 34.0 | **25.0** / 43.5 | **67.1** / 91.5 | **184.3** / 231.6 |
| NVFP4 | 4096 | **12.9** / 22.4 | **19.0** / 33.3 | **22.6** / 35.9 | **52.1** / 73.0 | **171.8** / 213.6 |
| `Q8_0` | 2560 | **9.8** / 18.0 | **14.7** / 27.6 | **15.6** / 31.5 | **27.8** / 46.0 | **89.0** / 115.7 |
| `Q4_K` | 2560 | **7.9** / 16.0 | **12.9** / 25.9 | **14.0** / 29.3 | **27.2** / 45.2 | **85.4** / 115.5 |
| bfloat16 | 2560 | **9.4** / 19.0 | **13.3** / 38.5 | **16.4** / 34.2 | **39.9** / 49.3 | **101.8** / 140.6 |
| NVFP4 | 2560 | **8.0** / 16.5 | **12.9** / 28.2 | **14.0** / 29.3 | **28.6** / 48.8 | **89.7** / 118.7 |

Joining pays at every size: 1.5 to 2.9 times up to 16 tokens, 1.2 to 1.7 times from 64. For one token everything is one launch instead of
five. A batch needs three: the activations are taken apart once and not three times, and the rows of all three matrices are shared out among the
processors together, so that none idles while a small matrix ends.

These numbers are for weights that are in the L2 cache, as one layer timed again and again leaves them: 50 MB of bfloat16 in 16.3 microseconds are
3.1 TB/s, more than the memory's 1.8. In a model that goes from layer to layer they come from memory, which takes 28 microseconds for these 50 MB and
15 for the 27 MB of `Q8_0`; for one token that is the larger part of the time on both sides, and joining saves less than the table says.

**One core of a Xeon Max 9470**, `cpu-amx`, milliseconds, **joined** / the same kernels, one matrix after the other / the fastest `mul`s of
this repository. Other cores of the machine were busy, so memory was slower than it can be:

| Weights | `h` | 1 token | 4 | 16 | 256 |
|---|---|---|---|---|---|
| `Q8_0` | 4096 | **2.28** / 2.27 / 2.30 | **4.26** / 4.26 / 4.26 | **6.38** / 6.54 / 11.69 | **52.33** / 54.51 / 104.28 |
| `Q4_K` | 4096 | **2.21** / 2.20 / 2.23 | **3.84** / 3.84 / 3.85 | **6.13** / 6.24 / 10.62 | **52.73** / 55.56 / 109.23 |
| bfloat16 | 4096 | **2.45** / 2.42 / 2.94 | **3.05** / 3.03 / 3.17 | **5.07** / 5.19 / 5.92 | **30.96** / 33.37 / 39.38 |
| NVFP4 | 4096 | **1.84** / 1.83 / 1.83 | **4.85** / 4.90 / 4.96 | **5.17** / 5.23 / 6.16 | **34.57** / 36.65 / 34.27 |
| `Q8_0` | 2560 | **0.91** / 0.90 / 0.90 |  | **3.10** / 3.15 / 5.10 | **24.59** / 25.52 / 47.77 |
| `Q4_K` | 2560 | **1.03** / 1.03 / 1.04 |  | **2.78** / 2.84 / 4.87 | **24.20** / 25.88 / 48.68 |
| bfloat16 | 2560 | **0.94** / 0.94 / 1.08 |  | **2.21** / 2.29 / 2.69 | **16.50** / 17.57 / 18.28 |
| NVFP4 | 2560 | **0.87** / 0.87 / 0.87 |  | **2.47** / 2.51 / 2.85 | **15.98** / 17.24 / 16.20 |

On a CPU joining as such gains nothing for 1 to 4 tokens: the weights come from memory, they are read once either way, and norm and rotation
are a thousandth of the time. It saves 1 to 4% at 16 tokens and 4 to 8% at 256, where the activations are made tiles once instead of three
times. The larger gains over the last number are not from joining. They come from better kernels: AMX tiles for `Q8_0` and `Q4_K` with activations
that are not rounded, and rows of bfloat16 read with prefetching.

## Sources

Compared in float64 with Hugging Face Transformers 5.27.1 (Apache-2.0; no code was taken): the decoder layers of `llama` and `qwen2` (norm of the
input, projections with and without biases, rotation) and of `qwen3` (the heads' norms as well), as they hand `q`, `k` and `v` to their attention
function, for all four `type`s; `apply_rotary_pos_emb` of `gpt_neox` for halves of a part of the channels and of `glm4` for neighbours in a part of the
channels. All agree to 2e-15. Neighbouring pairs were also compared with a product of complex numbers, which is how Meta's published Llama code states them.
