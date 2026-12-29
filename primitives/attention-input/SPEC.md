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

A huge activation must not take the digits of the others, which counts where it meets only weights that are zero. With a ratio of 10^7, integers of 24 bits relative to
the largest of 32 columns alone are off by 10 to 70%. `cuda-tensor-core` takes such activations out of their group and adds their products in float32. That costs about
3% of the time of a batch, and up to 13% for few tokens of `Q8_0` and `Q4_K` that have one. Activations up to 32 times as large as most of their neighbours stay,
and 600 random layouts of such cases were within the bound.
`rocm-wmma` and `vulkan-cooperative` do the same, on ROCm at the end of each tile and on Vulkan in a dispatch beside the tiles. With an activation in every token that is taken out, as in
the benchmark's data, batches take 0 to 7% longer than before; the tables below are from before, except the rows of `Q8_0` and `Q4_K` under Vulkan.
An activation is taken out only while more than half of its group's non-zero numbers are smaller than it by more than that ratio, and no more than 4 of 32 numbers, or 8 of 64 or 128, reach a 32nd of it. Without the second condition a batch in which half of the
activations are nearly nothing took 6 to 100 times as long, because the other half was taken out. Where nine of ten are nearly nothing the ordinary ones still look huge: the results are right, but 64 tokens took up to 27 times as long.
In return, several huge activations in one group that all meet only zeros can take the others' digits: of 1,300 random layouts with activations up to 10^18 on the Radeon four missed the bound for this, by up to 2.1 times, and four others because their squares overflow float32.
Activations from 16 times on were tried too: then so many ordinary ones are taken out that a batch of `Q4_K` takes up to twice as long.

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

**Vulkan**, `vulkan-cooperative`, microseconds, **joined** / steps. All dispatches of the steps are in one command buffer with a barrier after each; each product there takes activations of its own, made beforehand. The rows of `Q8_0` and `Q4_K` are the means of two runs. Radeon 8060S (driver RADV):

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **39.2** / 55.7 | **118** / 171 | **129** / 198 | **382** / 638 | **1,476** / 2,001 | **5,817** / 6,634 |
| `Q4_K` | 4096 | **32.2** / 50.0 | **88.6** / 212 | **146** / 225 | **414** / 674 | **1,538** / 2,416 | **6,242** / 7,502 |
| bfloat16 | 4096 | **234** / 256 | **232** / 281 | **310** / 392 | **555** / 759 | **1,434** / 1,844 | **5,334** / 6,132 |
| NVFP4 | 4096 | **38.7** / 55.0 | **81.7** / 215 | **169** / 232 | **317** / 468 | **1,099** / 1,443 | **4,399** / 5,039 |
| `Q8_0` | 2560 | **20.8** / 39.5 | **69.2** / 92.2 | **86.1** / 125 | **253** / 344 | **770** / 1,325 | **3,180** / 3,878 |
| `Q4_K` | 2560 | **19.5** / 34.6 | **50.8** / 98.2 | **88.3** / 125 | **260** / 347 | **758** / 1,352 | **3,312** / 4,296 |
| bfloat16 | 2560 | **28.8** / 42.1 | **35.3** / 58.4 | **77.9** / 143 | **211** / 289 | **666** / 935 | **2,537** / 2,995 |
| NVFP4 | 2560 | **21.6** / 36.9 | **49.6** / 104 | **88.2** / 122 | **170** / 270 | **561** / 768 | **2,193** / 2,551 |

GeForce RTX 4070:

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **38.8** / 46.3 | **71.4** / 109 | **72.3** / 113 | **149** / 278 | **523** / 650 | **1,847** / 2,254 |
| `Q4_K` | 4096 | **37.8** / 40.3 | **67.5** / 99.5 | **68.4** / 104 | **148** / 221 | **533** / 647 | **1,882** / 2,306 |
| bfloat16 | 4096 | **119** / 135 | **143** / 166 | **215** / 243 | **378** / 401 | **986** / 1,182 | **3,540** / 4,352 |
| NVFP4 | 4096 | **32.5** / 50.8 | **115** / 127 | **116** / 130 | **210** / 286 | **719** / 903 | **2,704** / 3,301 |
| `Q8_0` | 2560 | **21.6** / 33.9 | **40.8** / 72.3 | **41.6** / 75.8 | **72.5** / 129 | **263** / 361 | **911** / 1,146 |
| `Q4_K` | 2560 | **21.1** / 31.2 | **37.9** / 69.6 | **38.5** / 71.0 | **74.3** / 125 | **280** / 361 | **947** / 1,172 |
| bfloat16 | 2560 | **24.6** / 40.9 | **46.9** / 66.4 | **115** / 138 | **184** / 227 | **507** / 687 | **1,748** / 2,232 |
| NVFP4 | 2560 | **21.3** / 40.0 | **54.8** / 93.6 | **68.8** / 96.7 | **125** / 157 | **393** / 504 | **1,408** / 1,685 |

Joining pays at every size on both: 1.07 to 1.9 times for one token, 1.1 to 2.6 times for four, 1.06 to 1.9 times for batches. As with `ffn`, part of the gain with four tokens is from multiplying them in float32 for longer than the separate products do.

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
dispatches are in one encoder with a barrier after each, though the three products could do without barriers between them, which was not measured; two runs
with the implementations in opposite order, the median of 7 rounds in each. `h = 1024` has 16 and 4 heads of 64 channels with a norm of heads, `h = 576` has 9 and 3 of 64 without:

| Weights | `h` | 1 token | 4 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|---|---|
| `Q8_0` | 4096 | **16.4** / 31.8 (1.9) | **23.0** / 48.7 (2.1) | **54.4** / 86.2 (1.6) | **85.9** / 170 (2.0) | **278** / 421 (1.5) | **1,088** / 1,409 (1.3) |
| `Q4_K` | 4096 | **16.2** / 37.8 (2.3) | **27.8** / 50.7 (1.8) | **48.8** / 100 (2.1) | **93.1** / 180 (1.9) | **290** / 444 (1.5) | **1,168** / 1,427 (1.2) |
| bfloat16 | 4096 | **26.0** / 44.5 (1.7) | **36.4** / 58.2 (1.6) | **46.4** / 78.9 (1.7) | **86.8** / 125 (1.4) | **286** / 332 (1.2) | **1,057** / 1,174 (1.1) |
| NVFP4 | 4096 | **14.7** / 45.0 (3.0) | **23.8** / 106 (4.5) | **38.2** / 102 (2.7) | **81.4** / 242 (3.0) | **260** / 698 (2.7) | **1,021** / 2,360 (2.3) |
| `Q8_0` | 2560 | **13.9** / 26.7 (1.9) | **18.5** / 34.4 (1.9) | **30.9** / 85.5 (2.8) | **54.9** / 128 (2.3) | **163** / 240 (1.5) | **554** / 751 (1.4) |
| `Q4_K` | 2560 | **13.9** / 28.7 (2.1) | **20.0** / 35.0 (1.8) | **31.2** / 93.3 (3.0) | **60.5** / 138 (2.3) | **175** / 253 (1.4) | **598** / 774 (1.3) |
| bfloat16 | 2560 | **18.8** / 31.9 (1.7) | **24.6** / 41.1 (1.7) | **29.3** / 55.7 (1.9) | **47.7** / 89.4 (1.9) | **143** / 216 (1.5) | **523** / 572 (1.1) |
| NVFP4 | 2560 | **12.7** / 39.2 (3.1) | **19.1** / 89.6 (4.7) | **27.8** / 85.3 (3.1) | **53.1** / 149 (2.8) | **148** / 402 (2.7) | **529** / 1,216 (2.3) |
| `Q8_0` | 1024 | **7.4** / 20.4 (2.8) | **8.7** / 23.9 (2.8) | **16.6** / 51.3 (3.1) | **20.0** / 67.1 (3.4) | **37.5** / 90.4 (2.4) | **100** / 193 (1.9) |
| `Q4_K` | 1024 | **8.2** / 20.6 (2.5) | **10.6** / 25.3 (2.4) | **17.9** / 59.5 (3.3) | **20.9** / 77.1 (3.7) | **38.6** / 103 (2.7) | **118** / 206 (1.7) |
| bfloat16 | 1024 | **8.2** / 21.3 (2.6) | **10.0** / 24.9 (2.5) | **16.1** / 37.0 (2.3) | **20.1** / 56.5 (2.8) | **35.9** / 72.2 (2.0) | **97.9** / 140 (1.4) |
| NVFP4 | 1024 | **8.2** / 29.5 (3.6) | **11.4** / 62.5 (5.5) | **16.4** / 58.0 (3.5) | **19.5** / 79.9 (4.1) | **35.1** / 106 (3.0) | **94.8** / 237 (2.5) |
| `Q8_0` | 576 | **5.0** / 19.7 (4.0) | **5.1** / 22.1 (4.3) | **13.8** / 79.9 (5.8) | **16.0** / 104 (6.5) | **24.0** / 106 (4.4) | **56.7** / 144 (2.5) |
| `Q4_K` | 576 | **5.1** / 20.2 (3.9) | **7.5** / 24.0 (3.2) | **14.8** / 90.7 (6.1) | **18.1** / 113 (6.2) | **28.6** / 114 (4.0) | **69.7** / 166 (2.4) |
| bfloat16 | 576 | **5.2** / 20.8 (4.0) | **6.4** / 23.6 (3.7) | **13.2** / 40.7 (3.1) | **15.3** / 52.0 (3.4) | **24.1** / 56.7 (2.4) | **50.0** / 84.5 (1.7) |
| NVFP4 | 576 | **5.3** / 28.3 (5.3) | **7.1** / 64.9 (9.1) | **13.4** / 59.0 (4.4) | **15.7** / 72.9 (4.6) | **23.0** / 78.6 (3.4) | **53.9** / 135 (2.5) |

- **One token: 1.7 to 5.3 times.** One dispatch where the steps take five, or two with norms of heads. Its threadgroups share out the rows of all three matrices, and
  the norm's factor comes after the products, so that they need not wait for the sum of squares. Each barrier less is worth 2 to 3.5 microseconds, whatever the
  size of the model: at `h = 576` as much as two fifths to two thirds of the joined step, at `h = 4096` a tenth to a fifth.
- To rotate in the same dispatch, a threadgroup takes rows half a head apart, whose sums it needs together. That second dispatch saved is worth about 2.5 microseconds: `Q8_0` with
  `h = 4096` takes 16.7 instead of 19.1. A norm of heads needs the whole head first, and so the second dispatch.
- With more than 2 to 5 tokens the norm has a dispatch of its own after all: each group of rows would norm all tokens again.
- **Batches: 1.1 to 6.5 times, not all of it from joining.** `Q8_0` and `Q4_K` show what joining is worth, for their steps use the same rearranged weights: 1.2 to 1.5
  times with large matrices from 256 tokens on, 1.7 to 4.4 times with small ones, which do not fill the GPU one after the other. With bfloat16, too, both sides
  multiply alike, with two float16 numbers for an activation: 1.2 to 2.4 times at 256 tokens, but with large matrices only 9 to 11% at 1,024. NVFP4 gains more
  because its weights are rearranged at load, which no Metal kernel of `float-quant-matmul` does.
- **What a model fixes is compiled in**: widths, heads, epsilons, and into how many pieces a row is cut, so that the compiler knows how often loops run. The host makes a
  pipeline for each number of pieces it needs, at most five.
- **Tokens with a few activations more than 100,000 times as large as the rest take long.** If more than three quarters of the activations that a simdgroup splits, 128 for up to 4,096 columns,
  are below 2^-17 of the token's largest, two float16 lose digits, which shows where the large ones meet only zeros. Plain float32 loops then multiply that token again. With
  `h = 4096` and one such token among 16 to 256 the step takes 20 to 52% longer, and with nothing but such tokens 6 to 20 times as long.
- The matrices are read again and again here, and the smaller ones stay in the GPU's cache.

## Sources

Compared in float64 with Hugging Face Transformers 5.27.1 (Apache-2.0; no code was taken): the decoder layers of `llama` and `qwen2` (norm of the
input, projections with and without biases, rotation) and of `qwen3` (the heads' norms as well), as they hand `q`, `k` and `v` to their attention
function, for all four `type`s; `apply_rotary_pos_emb` of `gpt_neox` for halves of a part of the channels and of `glm4` for neighbours in a part of the
channels. All agree to 2e-15. Neighbouring pairs were also compared with a product of complex numbers, which is how Meta's published Llama code states them.
