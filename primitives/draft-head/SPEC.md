# Greedy tokens of a drafter

The end of drafting: from logits to tokens. A block drafter (DFlash, DSpark) computes the hidden states and logits of several future tokens at once, so none of them knows
which token was chosen before it. DSpark repairs that with a *Markov head*: a small term, a matrix of low rank looked up by the previous token, is added to each
position's logits before the next token is chosen. That makes the last part of a draft sequential, one step a token. Two operations:

| Operation | |
|---|---|
| `markov` | the steps of the Markov head, greedy, with the logit and the confidence of each token |
| `argmax` | the first largest number of each row of logits, for the drafters without one, and for the rows that check a draft |

The largest logit without computing all of them is [`greedy-head`](../greedy-head/SPEC.md): use it if the logits themselves are not needed.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous, float32 unless said otherwise. `b` sequences, `steps` tokens each, `v` tokens to choose from, rank `r`, `k` channels.

| Tensor | Shape | |
|---|---|---|
| **`markov`** | | |
| `logits` | `[b][steps][v]` | of the drafter's output matrix; `-inf` forbids a token |
| `W1` | `[vocabulary][r]`, bfloat16 | a row for each previous token |
| `W2` | `[v][r]`, in `format` | a row for each token to choose |
| `hidden` | `[b][steps][k]` | the drafter's states that `logits` came from |
| `conf`, `conf_bias` | `[k + r]`, `[1]` | weights of the confidence |
| `first` | `[b]`, int32 | the last token before the draft |
| `token`, `logit`, `confidence` | `[b][steps]`, `token` int32 | outputs |
| **`argmax`** | | |
| `logits` | `[m][v]` | |
| `token` | `[m]`, int32 | output |
| **both, with `mapped` 1** | | |
| `ids` | `[v]`, int32 | the number of each of the `v` tokens in the whole vocabulary |

`format` is ggml's number: 30 bfloat16 or 8 `Q8_0`, whose blocks are described in [quantized-matmul](../quantized-matmul/SPEC.md). `r` is a multiple of 32. Without `ids`, `vocabulary` is `v`.
A drafter may know only a part of the vocabulary, some 32,000 frequent tokens. Then `v` is smaller than `vocabulary`: columns of `logits` and rows of `W2` have the
small numbers, while `W1`, `first` and the outputs have the large ones. (`data` shapes the test data.)

## Formula

```
argmax:   i = the lowest i with logits[t][i] = max over i of logits[t][i];   token[t] = id(i)

markov:   p = first[s]
          for i = 0 .. steps - 1:
              l[a]             = logits[s][i][a] + sum over j of W2[a][j] * W1[p][j]
              a                = the lowest a with l[a] = max l
              logit[s][i]      = l[a]
              confidence[s][i] = 1 / (1 + exp(-(conf_bias + sum over j < k of conf[j] * hidden[s][i][j] + sum over j < r of conf[k + j] * W1[p][j])))
              p = token[s][i]  = id(a)

id(i) = ids[i] if mapped, else i
```

- -0 and +0 are equal. If all of a row is `-inf`, its first token is the result. There must be no NaN and no `+inf`.
- The confidence is that the target model will accept the token. It uses the *previous* token's row of `W1`, as the logits do. Where to cut a draft is the engine's business: every step is computed.
- `logits` are not changed.
- DeepSeek-V4's DSpark drafter has four streams; `hidden` is then their weighted sum, as it goes into the output matrix.

## What counts as correct

`argmax` is exact. In `markov` two tokens can be so close that float32 sums cannot tell them apart. A chosen token `a` is accepted if `l[a]` is smaller than the largest by no more than
5e-7 of `|logits| + sum |W2| |W1|` of the largest; of tokens with equal logits and equal rows only the first. The next step is then judged as it follows from the chosen token.
`logit` may be wrong by 5e-7 of the same sum of the chosen token, and `confidence` by 5e-7 of `1 + |conf_bias| + sum |conf| |[hidden, W1]|`.
These are about 8 float32 roundings. Hardware that cuts off what it adds to a sum, as tensor cores do, drifts out of them in a long row unless it adds in groups.

## Speed

Joined or in steps? The steps of `markov` are those tr-infer runs: look the rows of `W1` up, multiply them by `W2`, add the logits, take the maximum (two kernels), compute the confidence. Between them the library's fastest matrix product (`mul` of
`quantized-matmul/cuda-tensor-core` and `dense-matmul/cuda-tr-infer`, on the CPU `cpu-avx512` and `cpu-tr-infer`). Microseconds for **one step of all sequences**, `v = 129280`, `r = 256`, `k = 4096`; the best of nine rounds in one process, which took turns; on the RTX PRO 6000 Blackwell Max-Q 40 drafts of 5 steps queued without
waiting between them, with the weights (35 and 66 MB) in its L2 cache; on the CPU one thread of a Xeon Max 9470. The tokens were the same.

| Sequences | GPU, Q8_0 joined | steps | bfloat16 joined | steps | CPU, Q8_0 joined | steps | bfloat16 joined | steps |
|---|---|---|---|---|---|---|---|---|
| 1 | **12.6** | 47.1 | **15.0** | 48.5 | 3080 | 3140 | **3130** | 4340 |
| 2 | **20.4** | 44.3 | **15.3** | 53.9 | 3580 | 3740 | **3630** | 6570 |
| 4 | **24.8** | 69.0 | **15.7** | 77.6 | **4790** | 5210 | **4600** | 10090 |
| 8 | **25.7** | 118.3 | **16.8** | 127.9 | **5590** | 11080 | **4800** | 5840 |
| 16 | **29.0** | 215.2 | **19.9** | 299.9 | **5620** | 16480 | **5330** | 7640 |

- **Joining pays at every size**, 2 to 15 times on the GPU, since a step is short and six or more launches, each waiting for the one before, are most of its time. The steps have one launch a sequence for the sum, the maximum and the confidence;
  a version that takes all sequences in each kernel would lose less, but not for a single one.
- `argmax` in one kernel, against tr-infer's two (the maxima of 256 blocks, then theirs): 2.05 against 3.77 for one row, 3.3 against 29.4 for 8 and 9.4 against 293 for 80, which there are launched row by row.

## Sources

DSpark was published by DeepSeek, with drafters for Qwen3 (rank 256, 7 tokens a block) and for DeepSeek-V4-Flash (rank 256, 5 tokens). The reference was checked in float64 against the code of vLLM at
`89353a379f439ce2ea8daa0c12ed00c741290b37` (Apache-2.0; `DSparkMarkovHead` and `DSparkConfidenceHead`), by running it step by step: equal tokens, and logits and confidences to 1e-15, for both formats, a reduced vocabulary and repeated rows.
No code was taken from it. Recurrent forms of the head, as Inkling's drafter has, are not here.
