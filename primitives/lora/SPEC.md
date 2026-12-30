# LoRA adapters

A [LoRA](https://arxiv.org/abs/2106.09685) adapter beside weights that stay as they are: to each product `W v` the adapter adds `B (s A v)`,
where `A` and `B` have only `r` rows and columns between them. Quantized weights cannot take the adapter in without being quantized again,
and a server may want to switch it off or change it. Two operations: `add` for one matrix of any kind, and `experts` for the routed
experts of a mixture-of-experts layer, where the adapter's share is needed before the activation.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement. `experts` was compared with
[PEFT](https://github.com/huggingface/peft) 0.22.0 itself, in float64, on 133 of the test cases: experts whose three `nn.Linear` PEFT had wrapped (`lora.Linear`), and
experts stacked in one parameter (`ParamWrapper`), with `use_rslora` and without, and after `scale_layer`. The largest difference is 6e-15.

## Shapes

All tensors are row-major and contiguous. These are the ones of `experts`; `add`, with fewer, has [its own](#add). `m` is the number of tokens, `n` the number of experts, `k` the experts of a token, `h` the hidden
size, `ffn` the experts' intermediate size and `r` the adapter's rank, from 1 on.

| Tensor | Type and shape | |
|---|---|---|
| `idx`, `weight`, `x`, `gate`, `up`, `down`, `y` | as in [the mixture-of-experts step](../moe-experts/SPEC.md#shapes) | the experts without the adapter |
| `gate_a`, `up_a` | uint8, the bytes of `[n][r][h]` numbers | `A` of each expert |
| `gate_b`, `up_b` | uint8, the bytes of `[n][ffn][r]` numbers | `B` |
| `down_a` | uint8, the bytes of `[n][r][ffn]` numbers | |
| `down_b` | uint8, the bytes of `[n][h][r]` numbers | |
| `scale` | float32 `[r]` | what each of the `r` directions is multiplied by |

Parameters: `m`, `n`, `k`, `h`, `ffn`, `type` (of the experts; 8, `Q8_0`, and 12, `Q4_K`, are tested), `r`, and

- `lora_type`, the type of all of the adapter's numbers: 0 float32, 1 float16, 30 bfloat16, as in [the product with float weights](../dense-matmul/SPEC.md#shapes);
- `parts`: which matrices have an adapter, the sum of 1 for `gate`, 2 for `up` and 4 for `down`, from 1 to 7. The tensors of the others are not given.

(`data`, `spread`, `peak` and `adapter` only shape the test data.) All numbers are finite. Nothing is changed in place.

## Operation

### `add`

| Tensor | Type and shape | |
|---|---|---|
| `y0` | float32 `[m][n]` | the product `W x` of any matrix, computed by anything |
| `x` | float32 `[m][k]` | that product's activations |
| `a` | uint8, the bytes of `[r][k]` numbers | `A` |
| `b` | uint8, the bytes of `[n][r]` numbers | `B` |
| `scale` | float32 `[r]` | as below |
| `y` | float32 `[m][n]` | the result |

Here `n` is the matrix's rows and `k` its columns. Parameters: `m`, `n`, `k`, `r`, `lora_type`.

```
y[t] = y0[t] + b diag(scale) a x[t]
```

in about float32 precision: rounding the activations or `a x` to 16 bits or fewer is another operation. `y` may be `y0` itself.

### `experts`

```
G    = gate[e] + gate_b[e] diag(scale) gate_a[e]            and so U and D; without an adapter G = gate[e]
f    = silu(G x[t]) * (U x[t])                              [ffn], silu(v) = v / (1 + exp(-v))
y[t] = sum over j of weight[t][j] * (D f)                   with e = idx[t][j]
```

That is the operation [`experts`](../moe-experts/SPEC.md#experts-idx-weight-x-gate-up-down---y) with other matrices, and everything said there about `idx`, `weight`
and the order of sums holds here: an `idx` outside `0 .. n - 1` adds nothing, and an expert may come more than once. All products are in about float32
precision, `G x` as `gate x + gate_b (scale * (gate_a x))` in any order. Rounding the activations or `gate_a x` to 16 bits or fewer is another
operation and not allowed here.

**The adapter's share must be there before the activation**, so it cannot be added to the result of a kernel that joins the three products.

## `scale`, and adapters as they are stored

| | `scale[i]` |
|---|---|
| PEFT | `lora_alpha / r` |
| PEFT with `use_rslora` | `lora_alpha / sqrt(r)` |
| `alpha` or `rank` patterns in the configuration | the same, with the values for this matrix |
| GGUF adapters (llama.cpp) | `adapter.lora.alpha / r`; 1 if alpha is 0 |

times whatever the user wants the adapter weighted by. `r` is `A`'s number of rows.

- **Several adapters at once** are one: put their `A` one below the other and their `B` side by side, and give each its own part of `scale`. A rank that
  differs between experts or matrices is filled up with zeros.
- **PEFT, an adapter for each expert's linear layer:** `...experts.<e>.gate_proj.lora_A.weight` is `[r][h]` and `...lora_B.weight` is `[ffn][r]`. They
  are `gate_a[e]` and `gate_b[e]` as they are.
- **PEFT, an adapter on a stacked parameter** (`target_parameters`, transformers 5): `lora_A.weight` is `[n r][h]`, which is `gate_a`. **`lora_B.weight` is
  `[ffn][r n]` with the expert as the fastest index**: `gate_b[e][i][j] = lora_B[i][j n + e]`.
- **GGUF:** `ffn_gate_exps.weight.lora_a` and `.lora_b` have ggml's `ne` `[h, r, n]` and `[r, ffn, n]`: `gate_a` and `gate_b`.
- Not covered: DoRA, `lora_bias`, dropout (it does nothing at inference), and a different adapter for each token of a batch.

## Accuracy

`y` is compared with the float64 reference by relative L2 error, one token at a time. The bound of `experts` is
that of the experts without adapters, 3e-6; that of `add` is 1e-6.

## Speed, and what to join

The adapter's products are small, but there are `6 m k` of them. What was measured with prototypes on an RTX PRO 6000, for `Q4_K` and `Q8_0`,
a float16 adapter and 1 to 256 tokens:

- **Go by the experts' groups.** With launches of their own for every expert and matrix, the whole layer takes 5 to 10 times as long as
  with a few launches over the plan that already sorts the tokens by expert (`n=128 h=2048 ffn=768`), and 1.3 to 3 times with 32 large experts
  (`h=7168 ffn=2048`).
- **For a batch, keep them apart from the base product.** Adding `B t` inside the tiles of the base product, from 16 tokens on, took
  from 1% less to 5% more time at ranks 8 and 16, and up to 15% more at rank 64.
- **For one token, join `B`:** its row of `r` numbers beside the row of the weights saves two launches. That is 9% to 15% of the layer's time at ranks 8
  and 16 and 42% at rank 64 for `h=2048`, and 0% to 8% for `h=7168`, where the weights take longer to read.
- On one CPU thread there is nothing to join: the small products follow each base product while its tokens are in the cache.

The same was measured for a single dense matrix. For one token joining mostly saves time (up to 53%), but from four tokens on it costs 7% to 170%
more. So `add` stands alone: take [the quantized product](../quantized-matmul/SPEC.md), or any other here, and call `add` on its result.
