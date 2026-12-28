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

**Radeon 8060S** (a GPU in the processor), `rocm-wmma`, microseconds, **joined** / steps, measured in the same way. The last column goes through 300 MB of such layers in turn, as a model does, so
that the weights come from memory (about 230 GB/s):

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 | 1, not cached |
|---|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **37.9** / 57.9 | **93.7** / 126.4 | **107.1** / 150.9 | **344.8** / 457.2 | **1,299** / 1,517 | **5,074** / 5,868 | **136.9** / 159.5 |
| `Q4_K` | 4096 | **35.4** / 52.0 | **94.8** / 126.8 | **110.0** / 151.4 | **366.0** / 477.2 | **1,398** / 1,622 | **5,512** / 6,319 | **91.0** / 99.7 |
| bfloat16 | 4096 | **237.3** / 253.8 | **240.1** / 260.8 | **334.2** / 391.6 | **531.6** / 548.3 | **1,123** / 1,297 | **3,750** / 4,593 | **239.1** / 254.1 |
| NVFP4 | 4096 | **26.8** / 49.5 | **106.4** / 126.6 | **112.9** / 144.5 | **289.3** / 373.3 | **1,038** / 1,282 | **4,070** / 4,896 | **76.0** / 93.0 |
| `Q8_0` | 2560 | **21.3** / 38.5 | **50.3** / 84.4 | **56.4** / 93.2 | **181.5** / 239.0 | **661.7** / 779.0 | **2,599** / 2,938 | **61.8** / 79.5 |
| `Q4_K` | 2560 | **18.0** / 35.3 | **49.6** / 82.9 | **56.6** / 94.4 | **194.4** / 252.8 | **709.3** / 827.1 | **2,788** / 3,117 | **37.4** / 54.1 |
| bfloat16 | 2560 | **28.0** / 45.3 | **32.2** / 54.5 | **50.4** / 81.5 | **138.2** / 178.1 | **480.7** / 563.2 | **1,930** / 2,253 | **107.6** / 120.6 |
| NVFP4 | 2560 | **16.8** / 36.0 | **44.4** / 67.8 | **50.2** / 78.8 | **144.7** / 191.4 | **496.4** / 636.7 | **2,057** / 2,391 | **36.3** / 57.7 |

Joining pays at every size here too: 1.2 to 2.1 times up to 16 tokens, 1.03 to 1.4 times from 64, and 1.07 to 1.6 times for one token whose weights are not in the cache. Only with the 50 MB of bfloat16 at `h = 4096`,
which never fit in the 32 MB cache, is the gain for few tokens less than a tenth. From one token to four, `Q8_0`, `Q4_K` and NVFP4 take two to four times as long: four go to the matrix instructions, which want
16 at a time.

Accuracy on random cases: of 400 with heads of 2 to 300 channels, the 363 with 18 or more met the bound (1.9e-6 at most), and 12 of the 37 with heads of **two** channels did not (up to 2.2e-5, in 1 to 5 heads
of a case, all with more than 8 tokens). With so few channels it happens that both products nearly cancel, and the bound is relative to what is left: the error was below 1e-7 of `|W| |u|` in all of them. 800 more
cases with 8 channels or more all met it (2.0e-6).

tr-infer's own steps on the same inputs round activations to 8 bits (`Q8_0`, `Q4_K`, NVFP4) or, from 16 tokens on, to bfloat16, and are off by 0.2 to 0.6%. They are 1.1 to 1.9 times slower than the block for one token,
and take 0.65 to 0.8 of its time at 256 tokens with all but NVFP4: one product of rounded numbers instead of two that keep all digits.

**Vulkan**, `vulkan-cooperative`, microseconds, **joined** / steps. All dispatches of the steps are in one command buffer with a barrier after each; each product there takes activations of its own, made beforehand. Radeon 8060S (driver RADV):

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **39.0** / 55.6 | **116** / 165 | **127** / 192 | **374** / 624 | **1,441** / 1,990 | **5,589** / 6,328 |
| `Q4_K` | 4096 | **31.9** / 48.9 | **81.0** / 183 | **146** / 221 | **407** / 658 | **1,526** / 2,402 | **6,171** / 7,418 |
| bfloat16 | 4096 | **234** / 256 | **232** / 281 | **310** / 392 | **555** / 759 | **1,434** / 1,844 | **5,334** / 6,132 |
| NVFP4 | 4096 | **38.7** / 55.0 | **81.7** / 215 | **169** / 232 | **317** / 468 | **1,099** / 1,443 | **4,399** / 5,039 |
| `Q8_0` | 2560 | **20.7** / 39.4 | **67.2** / 83.6 | **84.5** / 118 | **251** / 331 | **754** / 1,277 | **3,108** / 3,976 |
| `Q4_K` | 2560 | **19.2** / 34.4 | **50.1** / 90.1 | **87.8** / 120 | **255** / 336 | **752** / 1,368 | **3,414** / 4,158 |
| bfloat16 | 2560 | **28.8** / 42.1 | **35.3** / 58.4 | **77.9** / 143 | **211** / 289 | **666** / 935 | **2,537** / 2,995 |
| NVFP4 | 2560 | **21.6** / 36.9 | **49.6** / 104 | **88.2** / 122 | **170** / 270 | **561** / 768 | **2,193** / 2,551 |

GeForce RTX 4070:

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **39.3** / 46.5 | **71.2** / 100 | **72.0** / 103 | **150** / 262 | **523** / 625 | **1,844** / 2,195 |
| `Q4_K` | 4096 | **37.8** / 40.4 | **66.3** / 86.1 | **67.9** / 88.3 | **146** / 209 | **533** / 620 | **1,872** / 2,259 |
| bfloat16 | 4096 | **119** / 135 | **143** / 166 | **215** / 243 | **378** / 401 | **986** / 1,182 | **3,540** / 4,352 |
| NVFP4 | 4096 | **32.5** / 50.8 | **115** / 127 | **116** / 130 | **210** / 286 | **719** / 903 | **2,704** / 3,301 |
| `Q8_0` | 2560 | **21.6** / 33.5 | **39.1** / 63.5 | **40.6** / 66.0 | **71.8** / 116 | **261** / 346 | **908** / 1,100 |
| `Q4_K` | 2560 | **21.1** / 30.8 | **36.7** / 60.6 | **38.2** / 62.6 | **73.7** / 115 | **277** / 345 | **940** / 1,128 |
| bfloat16 | 2560 | **24.6** / 40.9 | **46.9** / 66.4 | **115** / 138 | **184** / 227 | **507** / 687 | **1,748** / 2,232 |
| NVFP4 | 2560 | **21.3** / 40.0 | **54.8** / 93.6 | **68.8** / 96.7 | **125** / 157 | **393** / 504 | **1,408** / 1,685 |

Joining pays at every size on both: 1.07 to 1.9 times for one token, 1.1 to 2.6 times for four, 1.06 to 1.8 times for batches. As with `ffn`, part of the gain with four tokens is from multiplying them in float32 for longer than the separate products do.

Against tr-infer's own Vulkan kernels for one and four tokens in place of the products: bfloat16, where both compute the same (2.5e-7 apart), takes 1.05 to 1.5 times as long there, and NVFP4 2.4 to 4.2 times. For `Q8_0` and `Q4_K` it rounds activations to 8 bits and is off by
0.5 to 0.9%; it needs 0.94 to 1.3 times the block's time, but on the RTX 4070 at `h = 4096` with `Q4_K` only 0.7 (one token) and 0.8 (four). Its kernels for larger batches were not compared.

Accuracy on random cases: of 800 with heads of 8 channels or more (798 on the RTX 4070) all met the bound, and of 400 others all on the RTX 4070 and all but one on the Radeon: 4.2e-6 in one head of 18 channels whose products cancel to 0.4% of `|W| |u|`.
Of 400 with heads of 2 to 300 channels, 4 did not, all with heads of two. Heads of fewer than 16 channels are multiplied in float32, which is slower for batches, because the matrices' sums are a little less exact.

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

### On an Apple GPU: yes, at every size measured

**M5 Ultra with 80 GPU cores**, `metal-tensor-ops`, microseconds, **joined** / steps (quotient). The steps are plain kernels for the norm and for heads and
rotation and the fastest `mul` of those primitives on Metal, for `Q8_0` and `Q4_K` the faster of `metal-strips` and `metal-tensor-ops`. All
dispatches are in one encoder with a barrier after each, though the three products could do without barriers between them, which was not measured; the median of
5 rounds. `h = 1024` has 16 and 4 heads of 64 channels with a norm of heads, `h = 576` has 9 and 3 of 64 without:

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **17.2** / 32.0 (1.9) | **26.0** / 48.6 (1.9) | **61.1** / 86.1 (1.4) | **88.2** / 170 (1.9) | **277** / 422 (1.5) | **1,109** / 1,408 (1.3) |
| `Q4_K` | 4096 | **17.5** / 37.5 (2.1) | **31.5** / 50.4 (1.6) | **56.8** / 99.2 (1.7) | **96.4** / 178 (1.8) | **294** / 444 (1.5) | **1,216** / 1,431 (1.2) |
| bfloat16 | 4096 | **27.9** / 44.3 (1.6) | **38.5** / 58.0 (1.5) | **56.7** / 76.9 (1.4) | **96.1** / 152 (1.6) | **285** / 460 (1.6) | **1,149** / 1,661 (1.4) |
| NVFP4 | 4096 | **15.6** / 44.9 (2.9) | **26.6** / 106 (4.0) | **45.7** / 102 (2.2) | **83.8** / 239 (2.9) | **262** / 694 (2.6) | **1,068** / 2,356 (2.2) |
| `Q8_0` | 2560 | **15.7** / 26.9 (1.7) | **21.9** / 34.4 (1.6) | **39.5** / 85.5 (2.2) | **58.6** / 128 (2.2) | **164** / 239 (1.5) | **563** / 748 (1.3) |
| `Q4_K` | 2560 | **15.8** / 29.0 (1.8) | **25.3** / 35.1 (1.4) | **39.6** / 93.2 (2.4) | **64.9** / 138 (2.1) | **178** / 252 (1.4) | **642** / 772 (1.2) |
| bfloat16 | 2560 | **20.3** / 31.9 (1.6) | **28.1** / 41.2 (1.5) | **41.4** / 55.4 (1.3) | **62.0** / 103 (1.7) | **161** / 278 (1.7) | **557** / 776 (1.4) |
| NVFP4 | 2560 | **14.4** / 38.7 (2.7) | **22.2** / 89.7 (4.0) | **36.3** / 85.4 (2.4) | **57.1** / 149 (2.6) | **151** / 402 (2.7) | **549** / 1,211 (2.2) |
| `Q8_0` | 1024 | **8.9** / 20.1 (2.3) | **9.9** / 24.0 (2.4) | **25.6** / 51.7 (2.0) | **24.2** / 67.1 (2.8) | **39.3** / 90.5 (2.3) | **101** / 194 (1.9) |
| `Q4_K` | 1024 | **9.7** / 21.1 (2.2) | **14.3** / 25.4 (1.8) | **26.4** / 59.6 (2.3) | **25.3** / 76.7 (3.0) | **41.7** / 103 (2.5) | **120** / 205 (1.7) |
| bfloat16 | 1024 | **10.2** / 21.5 (2.1) | **13.3** / 25.0 (1.9) | **25.8** / 36.9 (1.4) | **24.1** / 58.0 (2.4) | **38.6** / 81.1 (2.1) | **98.8** / 175 (1.8) |
| NVFP4 | 1024 | **9.5** / 29.0 (3.1) | **12.9** / 62.8 (4.9) | **25.0** / 58.5 (2.3) | **23.7** / 79.9 (3.4) | **37.0** / 105 (2.8) | **96.4** / 240 (2.5) |
| `Q8_0` | 576 | **5.8** / 19.7 (3.4) | **6.5** / 22.0 (3.4) | **17.8** / 80.0 (4.5) | **18.9** / 104 (5.5) | **25.0** / 106 (4.2) | **60.1** / 143 (2.4) |
| `Q4_K` | 576 | **6.5** / 20.2 (3.1) | **9.3** / 23.9 (2.6) | **19.0** / 91.1 (4.8) | **20.7** / 113 (5.5) | **30.4** / 114 (3.7) | **80.1** / 164 (2.1) |
| bfloat16 | 576 | **6.1** / 20.6 (3.4) | **10.1** / 23.6 (2.3) | **17.1** / 40.5 (2.4) | **18.2** / 67.7 (3.7) | **24.5** / 74.2 (3.0) | **58.5** / 117 (2.0) |
| NVFP4 | 576 | **6.4** / 28.5 (4.5) | **8.4** / 64.9 (7.7) | **17.0** / 58.6 (3.4) | **18.3** / 72.9 (4.0) | **23.8** / 78.8 (3.3) | **59.5** / 134 (2.3) |

- **One token: 1.6 to 4.5 times.** One dispatch where the steps take five, or two with norms of heads. Its threadgroups share out the rows of all three matrices, and
  the norm's factor comes after the products, so that they need not wait for the sum of squares. Each barrier less is worth 2 to 3.5 microseconds, whatever the
  size of the model: at `h = 576` as much as a third to a half of the joined step, at `h = 4096` a tenth to a fifth.
- To rotate in the same dispatch, a threadgroup takes rows half a head apart, whose sums it needs together. That second dispatch saved is worth 2.5 to 3 microseconds: `Q8_0` with
  `h = 4096` takes 17.2 instead of 20.2. A norm of heads needs the whole head first, and so the second dispatch.
- With more than 2 to 5 tokens the norm has a dispatch of its own after all: each group of rows would norm all tokens again.
- **Batches: 1.2 to 5.5 times, not all of it from joining.** `Q8_0` and `Q4_K` show what joining is worth, for their steps use the same rearranged weights: 1.2 to 1.5
  times with large matrices from 256 tokens on, 1.7 to 4.2 times with small ones, which do not fill the GPU one after the other. bfloat16 also gains because activations become two
  float16 numbers, where `dense-matmul/metal-tensor-ops` makes three bfloat16 numbers, and NVFP4 because its weights are rearranged at load, which no Metal kernel of `float-quant-matmul` does.
- The matrices are read again and again here, and the smaller ones stay in the GPU's cache.

## Sources

Compared in float64 with Hugging Face Transformers 5.27.1 (Apache-2.0; no code was taken): the decoder layers of `llama` and `qwen2` (norm of the
input, projections with and without biases, rotation) and of `qwen3` (the heads' norms as well), as they hand `q`, `k` and `v` to their attention
function, for all four `type`s; `apply_rotary_pos_emb` of `gpt_neox` for halves of a part of the channels and of `glm4` for neighbours in a part of the
channels. All agree to 2e-15. Neighbouring pairs were also compared with a product of complex numbers, which is how Meta's published Llama code states them.
