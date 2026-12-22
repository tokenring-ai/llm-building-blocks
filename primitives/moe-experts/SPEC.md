# Mixture-of-experts step

The sparse feed-forward layer of models such as DeepSeek-V3 and Qwen3-MoE: from the router's logits
and the hidden states, choose `k` of `n` experts for each token, send the token through the gated
feed-forward network of each, and add up what comes out, weighted.

Papers: [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Qwen3](https://arxiv.org/abs/2505.09388).
This file fixes the exact inference arithmetic. [`reference.py`](reference.py) is the same thing as
code, in float64, and decides any disagreement.

## Shapes

All tensors are row-major and contiguous. `m` is the number of tokens, `n` the number of experts, `k`
the experts of a token (1 to `n`), `h` the hidden size and `ffn` the experts' intermediate size.

| Tensor | Type and shape | |
|---|---|---|
| `logits` | float32 `[m][n]` | the router's matrix product; finite, or -infinity to rule an expert out |
| `bias` | float32 `[n]` | added to the scores for the choice only; zeros if the model has none |
| `idx` | int32 `[m][k]` | the chosen experts |
| `weight` | float32 `[m][k]` | their weights |
| `x` | float32 `[m][h]` | hidden states |
| `gate`, `up` | uint8 `[n][ffn][row bytes of h columns]` | weights, expert after expert |
| `down` | uint8 `[n][h][row bytes of ffn columns]` | |
| `y` | float32 `[m][h]` | the sum over the token's experts |

`logits` and `x` belong to the same tokens. Nothing is changed in place: `y` is written, not added to.

**The weights are GGUF blocks**, `Q8_0` (`type` 8) or `Q4_K` (`type` 12), byte for byte as defined in
[the block-quantized matrix product](../quantized-matmul/SPEC.md#blocks); all three tensors have the
same type. This is what `ffn_gate_exps.weight`, `ffn_up_exps.weight` and `ffn_down_exps.weight` of a
GGUF file hold (ggml's `ne` is `[h, ffn, n]`, `[h, ffn, n]`, `[ffn, h, n]`). They were chosen because
they are defined to the bit and widely used, and because the experts, nearly all of such a model's
weights, are what gets quantized. A row has `columns / 32 * 34` bytes for `Q8_0` and
`columns / 256 * 144` for `Q4_K`, so `h` and `ffn` must be multiples of 32 or of 256. There is no
padding between rows, matrices or experts.

## Operations

### `route`: `logits, bias` -> `idx, weight`

```
score 0 (softmax):  s[t][e] = exp(logits[t][e]) / sum over all n experts i of exp(logits[t][i])
score 1 (sigmoid):  s[t][e] = 1 / (1 + exp(-logits[t][e]))

idx[t]       = the k experts with the largest s[t][e] + bias[e], largest first
w[j]         = s[t][idx[t][j]]                      without the bias
norm = 1:  w = w / (sum over the k picks of w + eps)
weight[t][j] = scale * w[j]
```

Parameters: `m`, `n`, `k`, `score`, `norm`, `eps`, `scale`.

An expert whose logit is -infinity is never chosen, whatever its bias. At least `k` logits of a token must be
finite. NaN and +infinity are not allowed.

**Ties.** Two experts of a token with equal logits and equal biases are equal: the lower index comes
first, and is the one chosen if there is room for one. Every implementation can keep this rule, because
equal inputs give equal scores. Where the inputs differ but the sums `s + bias` are closer than
float32's rounding (two sigmoids that both round to 1, for example), either order is right, and so is
either choice.

A softmax is taken from the logits less their maximum, so logits of any finite size are fine. A score
below float32's smallest normal number (1.2e-38; a sigmoid's for logits below about -87) may become zero. If all
`k` scores of a token may be that small, `eps` must not be 0.

### `experts`: `idx, weight, x, gate, up, down` -> `y`

```
f    = silu(gate[e] x[t]) * (up[e] x[t])            [ffn], silu(v) = v / (1 + exp(-v))
y[t] = sum over j of weight[t][j] * (down[e] f)     with e = idx[t][j]
```

Parameters: `m`, `n`, `k`, `h`, `ffn`, `type`.

- **An `idx` outside `0 .. n - 1` adds nothing**, whatever its weight. A caller that holds only some of
  the experts (the rest on another device, say) can mark the others that way. A token whose picks are
  all outside gets zeros.
- An expert may come more than once in a row of `idx`; each adds its share.
- `idx` need not be in any order, and `weight` need not add up to 1.
- `gate x`, `up x` and `down f` are the product `mul` of the block-quantized matrix product: the
  activations as they are, in about float32 precision, summed in any order. Rounding them to 8 bits
  first is another, less accurate operation and not allowed here. As there, an implementation may hold
  the activations as 24-bit integers relative to the largest of 32 neighbours.
- **The sum over a token's experts** may be taken in any order, and a token's result may differ in its
  last bits with the other tokens of the batch, as long as it is within the bound. It must not depend on
  a race: the same call gives the same bits. The implementations here add a token's picks in the order
  of `j`.

The test cases also have the parameters `data`, `biased`, `spread` and `peak`, which say how the inputs
are drawn. They are not part of the arithmetic.

**Before the operations:** the router's own matrix product. **After them:** the shared experts, which
see the same `x` and are added to `y`.

## How models differ

| | `score` | `bias` | `norm` | `eps` | `scale` | `n` | `k` | `h` | `ffn` |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B | softmax | none | 1 | 0 | 1 | 8 | 2 | 4096 | 14336 |
| Qwen3-30B-A3B | softmax | none | 1 | 0 | 1 | 128 | 8 | 2048 | 768 |
| Qwen3-235B-A22B | softmax | none | 1 | 0 | 1 | 128 | 8 | 4096 | 1536 |
| GLM-4.5 | sigmoid | yes | 1 | 1e-20 | 2.5 | 160 | 8 | 5120 | 1536 |
| Kimi K2 | sigmoid | yes | 1 | 1e-20 | 2.827 | 384 | 8 | 7168 | 2048 |
| DeepSeek-V3 | sigmoid | yes | 1 | 1e-20 | 2.5 | 256 | 8 | 7168 | 2048 |

- `norm` is `norm_topk_prob` in the models' configurations. DeepSeek's code does not normalise when
  `k` is 1, whatever that says.
- `scale` is DeepSeek's `routed_scaling_factor`.
- **DeepSeek-V3 first chooses groups of experts:** 4 of 8 groups of 32, by the sum of each group's two largest
  `s + bias`; the 8 experts then come from those. That step is not part of `route`. Do it before, and set the
  logits of the other groups to -infinity. GLM-4.5 and Kimi K2 have one group and need nothing.
- The order of `idx` is unspecified in DeepSeek's code (`sorted=False`). It does not change `y`.
- Not covered: other scores (the square root of a softplus, a bias in the logits), experts without a gate
  or with another activation, and experts with bias vectors.

## Accuracy

`weight` and `y` are compared with the float64 reference by relative L2 error, one token at a time. The
weights are judged for the experts that were chosen. `idx` is judged by `errors()` in
[`cases.py`](cases.py): it must hold `k` different experts and keep the rule for ties, and no expert may
come before another, or be chosen over it, whose `s + bias` is larger by more than the bound, in units of
`s + |bias|`. The bounds are there too.

## Speed

Two very different loads:

- **One token** reads `3 k` matrices once each and multiplies each weight once. The memory's bandwidth is
  the limit.
- **A prompt** has `m k` pairs of a token and an expert. Grouped by expert, each matrix is read once for
  all of its tokens; the groups are uneven, and many are small.

Of the benchmark cases, `n=128 k=8 h=2048 ffn=768` is a whole layer of Qwen3-30B-A3B. The
`h=7168 ffn=2048` ones have DeepSeek-V3's sizes but 32 experts instead of 256, to keep the test data
under 1 GB. The time of a batch goes with the pairs and with the experts that are used, so read `m=32` as
an eighth of a batch of 256 on the full layer.

The harness makes the same call again and again. With one token that is the same `k` experts each time:
21 MB (`Q4_K`) or 40 MB (`Q8_0`) for `h=2048`, which stay **in the last-level cache** of the hardware
measured, and 198 MB for `h=7168`, which do not fit in the RTX PRO 6000's 128 MB. A model reads all of its
layers in between, so for a single token its time is that of reading from memory.
