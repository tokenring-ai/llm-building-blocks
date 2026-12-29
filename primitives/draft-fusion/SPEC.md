# Input of a multi-token-prediction layer

Models that draft their own next tokens have a small extra layer behind the last one. Its input is made of two things: the model's last
hidden state, and the embedding of the token that was chosen from it. Each is normalised, each goes through a matrix, and the two are added.
Two operations:

| Operation | Where | |
|---|---|---|
| `fuse` | the multi-token-prediction (MTP) layers of DeepSeek-V3 and V4, GLM-4.5 to GLM-5.3, Qwen3-Next, Qwen3.5, MiMo and Hy4 | `y = We norm(e) + Wh norm(h)` |
| `gated` | the first token of a block in Hy4-Flash's DFly 2 drafter | the same, times a gate for each channel, added to the embedding |

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous, float32 unless said otherwise. `m` tokens, `k` channels in, `n` rows out, `S = streams`.

| Tensor | Shape | |
|---|---|---|
| `W` | `[n][2 k]`, or `[2][n][k]` with `separate` 1 | the weights, see below |
| `scale`, `global_scale` | `[n][2 k / 16]` and `[1]`, or `[2][n][k / 16]` and `[2]` | NVFP4 only |
| `embed` | `[m][k]` | the embedding of each token |
| `hidden` | `[m][S][k]` | the hidden state before it, of each stream |
| `enorm`, `hnorm` | `[k]`, `[gains][k]` | the norms' learned gains. `gains` is 1 (all streams have the same) or `S` |
| `gate` | `[n]` | `gated` only |
| `y` | `[m][S][n]`; `[m][1][n]` with `norm` 2 | output; not the same memory as an input |

`k` is a multiple of 16. `gated` has `S = 1` and `n = k`.

**Weights.** `format` 0 is NVFP4 and 1 is bfloat16, each in the byte layout of
[float-quant-matmul](../float-quant-matmul/SPEC.md) and [dense-matmul](../dense-matmul/SPEC.md). Some checkpoints have one matrix for the concatenation
of both inputs (`eh_proj`, `fc`), others a matrix for each. With one matrix, `We` is its first `k` columns and `Wh` its last `k`; both then have the
one global scale. With `separate`, the first matrix is `We`.

## Formula

```
rms(v)     = v / sqrt(mean of v^2 + eps)

norm 0:      hn[t][s]  = rms(hidden[t][s]) * hnorm[s, or 0 if gains = 1]
norm 1:      hn[t]     = rms(hidden[t], all S k numbers together) * hnorm
norm 2:      hn[t][0]  = rms(mean over s of hidden[t][s]) * hnorm[0]

fuse:        y[t][s][r] = sum over j of We[r][j] * rms(embed[t])[j] * enorm[j]  +  sum over j of Wh[r][j] * hn[t][s][j]
gated:       y[t][r]    = embed[t][r] + gate[r] * fuse[t][0][r]
```

- `eps` is inside the root. Nothing is rounded on the way: neither the normalised inputs nor the two products are part of the result.
- `norm` 2 has one result for a token. A model that wants it in every stream copies it.
- A row of zeros stays zero through `rms`. That is how the first token of a prompt, which has no hidden state before it, is computed.

What models use:

| Model | `streams` | `norm` | `gains` | matrices |
|---|---|---|---|---|
| DeepSeek-V3, GLM-4.5, GLM-5 | 1 | 0 | 1 | one, embedding first |
| Qwen3-Next, Qwen3.5, MiMo | 1 | 0 | 1 | one; the hidden state may come first |
| DeepSeek-V4 | 4 | 0 | 1 | two (`e_proj`, `h_proj`) |
| Qwen4 (experimental) | 4 | **1** | 4 | two |
| Hy4-Flash, DFly 2 (`gated`) | 1 | 0 | 1 | one |

If a checkpoint has the hidden state first, pass its columns the other way round: the implementations take a pointer and a stride for `We` and for `Wh`.
Norm 1 and norm 0 differ as soon as the streams have different sizes; which of them a model was trained with is not visible in its tensors.

## Accuracy

The relative L2 error of the worst row (`n` numbers of one token's stream) is at most 1.5e-6, the bound of the matrix products alone.
Where one number is the sum of thousands of products of one sign, tensor cores and tiles that add them one after another miss it: they round at every step. The implementations add in groups.
The mean of norm 2 can cancel: if a channel's streams are a thousand times larger than their mean, no float32 sum of them is accurate, and the bound does not hold.

## Speed

Joined or in steps? The steps are the two norms, the library's fastest matrix product in float32 (`cuda-tensor-core` for NVFP4, `cuda-tr-infer` for bfloat16; of one matrix `[n][2 k]`, or of two), and the
addition of the streams' embedding part or of the gate. Microseconds on an RTX PRO 6000 Blackwell Max-Q, `n = k = 4096`: the best of nine rounds in one process, which took turns and queued 240 calls (40 of the large ones) on one stream without waiting between them.
The weights, 19 and 67 MB, stay in the card's L2 cache here; in the columns "from memory" twelve matrices took turns.

| `m` | streams | NVFP4 joined | steps | bfloat16 joined | steps | from memory: NVFP4 joined | steps | bfloat16 joined | steps |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | **14.5** | 16.5 | **15.8** | 19.3 | 19.4 | 20.1 | 43.9 | 45.8 |
| 1, `gated` | 1 | **14.2** | 16.9 | **16.0** | 19.9 | 19.7 | 20.9 | 44.1 | 46.5 |
| 4 | 1 | **25.2** | 28.0 | 33.9 | **21.7** | 30.6 | 33.6 | 53.3 | 50.8 |
| 16 | 1 | **28.1** | 30.1 | 37.5 | **30.1** | 34.4 | 36.9 | 57.0 | 55.1 |
| 256 | 1 | 217.9 | **200.6** | 244.9 | **208.3** | | | | |
| 1 | 4 | **23.2** | 26.6 | **23.1** | 26.7 | 28.4 | 32.6 | 47.6 | 52.6 |
| 4 | 4 | **27.0** | 34.1 | 36.2 | **34.0** | 32.8 | 41.7 | 56.2 | 60.2 |
| 16 | 4 | 54.0 | 53.0 | **62.5** | 66.5 | 61.6 | 61.6 | 81.9 | 94.0 |
| 256 | 4 | 544.4 | 540.9 | 619.2 | 618.4 | | | | |

- **Joining pays for one token**, 12 to 20% (4 to 10% from memory), and for a few tokens with NVFP4 weights or with four streams: with `n = k = 2560`, 4 tokens and 4 streams, 15.3 against 25.8.
- **It does not pay for a prompt**, where the matrix product is nearly all of the work, nor **with bfloat16 weights, one stream and 2 to 16 tokens**: there the steps are up to 1.6 times faster if the weights are in the cache, and 5% if they are not.
  Use the matrix product of the library then.
- **On one CPU thread it makes no difference** beyond the noise of the measurement for few tokens and is up to a fifth slower for 64: on a Xeon Max 9470 a token takes 2.9 ms in one pass and 3.1 ms in steps (NVFP4), 4.4 ms in both (bfloat16), and with four streams 5.1 and 5.2 ms; 64 tokens take 20.7 and 16.9 ms (NVFP4), 16.9 and 15.9 ms (bfloat16).
  The CPU has no launches to save, and the norms are a hundredth of the time. `cpu-fused` is there for its small interface.

**Huge activations.** `cuda-fused` holds the activations relative to the largest of 128 columns. Where that one meets only weights that are zero, the digits
of the others are all that counts, and too few were left. So while more than half of the 128 that are not zero are less than 2^-20 of the largest, and no
more than 8 of them reach a 32nd of it, it is taken out and multiplied apart, in float32. Looking takes 1 to 2% of the time, and up to 10% for 4 tokens. More than 8 huge ones in
one group stay in the digits, and if they all meet zeros, `y` is less accurate. Where nine of ten activations are nearly nothing but not zero, the ordinary ones look
like huge ones among them: the results are right, but took up to 7 times as long.

## Sources

Checked in float64, by running their code, against vLLM at `89353a379f439ce2ea8daa0c12ed00c741290b37` (Apache-2.0; `Glm4MoeMultiTokenPredictorLayer.forward`), vLLM's Hy4 drafter at
`8cbb80efa3974d10bb09c87580627bd874a3606b` (`HYV4DFlyFusion.forward`, for `gated`) and SGLang at `f0c5bd848a4d478e26a03e722cd53e1e25e71918` (Apache-2.0; the two fusions of its Qwen4 drafter, for norm 1), with the norms of Hugging Face Transformers at
`f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (Apache-2.0). They agree to 1e-15. No code was taken from any of them. Norm 2 and four streams with one gain were compared with nothing that runs: norm 2 was read
in tr-infer only, and the other in llama.cpp's DeepSeek-V4 graph.
