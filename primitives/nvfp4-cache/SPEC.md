# Key/value cache in NVFP4

A cache of keys and values in 4.5 bits a number: codes of 4 bits in E2M1, and an E4M3 scale for every 16
neighbouring channels. A row takes 28% of its size in float16. Three operations: store rows, read them back, and
attend to a list of cached positions.

SlenderEngine's `--kv nvfp4` stores its cache so. [`reference.py`](reference.py) is this file as code, in float64, and
decides any disagreement.

This is not a further type of [`kv-attention`](../kv-attention/SPEC.md), because a row's codes and scales are one record here.
It has the shapes of `attend` in [`qwen-sparse-attention`](../qwen-sparse-attention/SPEC.md): attention to every earlier position,
as in `kv-attention`, is the list `0 .. t`.

## The record

A row is the key or the value of one head at one position: `dim` channels, a multiple of 16, in `9 * dim / 16` bytes.

| Bytes | Content |
|---|---|
| `0 .. dim / 2 - 1` | codes: byte `i` has channel `2 i` in its **low** nibble and channel `2 i + 1` in its high one |
| `dim / 2 .. dim / 2 + dim / 16 - 1` | scales: byte `dim / 2 + b` belongs to channels `16 b .. 16 b + 15` |

```
code c (E2M1):   magnitude (0, 0.5, 1, 1.5, 2, 3, 4, 6)[c & 7], negative if c & 8
scale s (E4M3):  e = s >> 3, f = s & 7:   f * 2^-9 if e = 0, else (1 + f / 8) * 2^(e - 7)
number:          code * scale
```

- A scale is a code from 0 to 126, which stands for 0 to 448. 127 is E4M3's NaN; a writer never makes it, nor sets the
  top bit. What a row with such a scale stands for is not defined.
- There is no scale for a whole tensor, unlike in [NVFP4 weights](../float-quant-matmul/SPEC.md), and no rotation. The largest
  number is 2688, the smallest 2^-10. Every number is exact in float16.

## Shapes

Row-major and contiguous.

| Tensor | Type and shape | |
|---|---|---|
| `x` | float32 `[m][heads][dim]` | keys or values of `m` positions |
| `rows` | uint8 `[m][heads][9 dim / 16]` | the same, stored |
| `q` | float32 `[m][heads][dim]` | queries |
| `k`, `v` | uint8 `[cap][kv_heads][9 dim / 16]` | the cache |
| `idx` | int32 `[m][k]` | the positions a token attends to, ascending, then -1 |
| `y` | float32 `[m][heads][dim]` | output |

## Operations

### `encode`: `x` -> `rows`

For the 16 channels of a block:

```
scale = the E4M3 number nearest to max |x[c]| / 6;  448 if that is larger
code  = the E2M1 number nearest to x[c] / scale;    6 or -6 beyond the ends;  0 if scale is 0
```

In the middle between two numbers the one with the even code is taken. The code is chosen with the **rounded** scale, so the
largest channel of a block may be cut off, to `6 * scale`: 6% less at most, where the scale is not below 2^-6 and the channel not
above 2688. A block whose largest number is
not above 6 * 2^-10 = 0.0059 becomes 0. The sign bit of a code that stands for 0 is free: hardware conversions keep the
sign of `x`. `x` has to be finite.

Parameters: `m`, `heads`, `dim`.

### `decode`: `rows` -> `x`

The numbers of the record, exactly. Parameters: `m`, `heads`, `dim`.

### `attend`: `q, k, v, idx` -> `y`

Query head `h` of token `t` uses head `g = h / (heads / kv_heads)` of the cache, rounded down. With `K` and `V` the numbers that
the rows stand for, and `j` over the positions in `idx[t]` before the first -1:

```
s[j] = scale * sum over c of q[t][h][c] * K[j][g][c]
w[j] = exp(s[j]) / sum over j' of exp(s[j'])
y[t][h][c] = sum over j of w[j] * V[j][g][c]
```

- An empty list gives `y = 0`.
- The largest `s[j]` has to be subtracted before the exponential, or it may overflow.
- Rows of positions on no list may hold anything, undefined scales included; in the tests they do.
- Precision is about float32 and the order of sums is free. Queries and weights are **not** rounded to a format with few bits.
  A kernel that splits them into several 4-bit or 8-bit terms has to take enough of them.

Parameters: `m`, `cap`, `heads` (a multiple of `kv_heads`), `kv_heads`, `dim`, `k` (the width of `idx`), `scale`. The others,
`n` (the length of the text), `run`, `short`, `spread`, `trend`, `uneven` and `data`, only shape the test data.

## How engines differ

| | SlenderEngine `--kv nvfp4` | Strata, Glimmer engine | here |
|---|---|---|---|
| order of a row | all codes, then all scales | blocks of 9 bytes: the scale, then its 8 bytes of codes | as SlenderEngine |
| scale | nearest to `max / 6` | the same, but at least 2^-9 where a block is not zero | as SlenderEngine |
| codes and their order in a byte | as above | the same | |
| scale of 127 | read as 0 | | not defined |
| place of a row | through a page table, 4 positions a page | position, or position modulo a window | position |

Read at SlenderEngine `8beb8f65` (`include/slender/kernels/kv_nvfp4.hpp`, `src/kernels/cuda/kv_nvfp4.cu`) and Strata `464a7bde`
(`engine/src/glimmer/glimmer_kernels.cuh`). To convert a row, move the scales. tr-infer has no NVFP4 cache (`2c49521d`): its types are float32, float16, bfloat16, Q8_0, Q5_0, Q4_0, FP8 in E4M3 and KVarN.

Both multiply by float32 reciprocals, of 6 and of the scale, instead of dividing. That can move a number that lies
in the middle between two codes to the other one: `x = 0.5859375` with the scale `0.234375` is 2.5 scales, code 4, and
becomes code 5. The tests allow it.

SlenderEngine's kernels for prompts round queries and weights, and miss the accuracy that float32 has. Their largest errors on 15
cases like those of the tests, in the measure below, whose bound is 1.5e-6 (3e-6 for `long`):

| Kernel | Largest error | |
|---|---|---|
| FP4 tensor cores, a query in 6 digits of base 9 | 8.6e-6 | queries with channels 100 times larger than their neighbours |
| | 7.4e-5 | 20,000 positions: a tensor core that adds to a growing sum cuts off |
| integer tensor cores, queries and weights in 16 bits | 5.6e-5 | |
| FP8 tensor cores | 7.1e-5 | |
| one token, float32 | 2.5e-7 | |

On the FP4 cores 7 digits still miss the bound for such queries (2.6e-6), 8 meet it.

## Accuracy

Two different things. The tests are about the first only.

**How closely an implementation follows this arithmetic.**

- `encode`: scales and codes must be the reference's, except where three float32 roundings could carry a quotient over the
  middle between two numbers. `encode_errors` in [`cases.py`](cases.py) computes the range for every number and judges
  a code by the scale that was written. Division by a scale that is a power of two leaves no such room, so ties of codes are
  tested; ties of scales are not. The bound is 0.
- `decode`: exact.
- `attend`: judged against the exact attention over the *stored* rows, as in `kv-attention`: each head of each token by
  `|got - want| / (|want| (1 + a))`, where `a` is `|scale| * sum over c of |q[c] K[j][c]|` averaged over the positions with their weights.
  Lists with room for 10,000 positions and more are listed apart, as `long`.

**How much the format loses.** Relative L2 error of `decode(encode(x))`, computed with the references on 100,000 rows of 128
values, beside [`kv-cache-quant`](../kv-cache-quant/SPEC.md)'s formats on the same rows. "Outliers": normal values, but channels 17
and 90 are 30 times larger. "Other channels" is the error over the other 126 relative to their own size. "Offset": every channel has
its own mean, with a deviation of 3.

| Rows | Format | Bytes a row | Mean | Worst row | Other channels |
|---|---|---|---|---|---|
| normal | **NVFP4** | 72 | 9.49% | 12.1% | 9.49% |
| | Q8_0 | 136 | 0.53% | 0.79% | 0.53% |
| | Q4_0 | 72 | 8.56% | 12.2% | 8.56% |
| | Q4_0, rotated by 128 | 72 | 8.56% | 12.3% | 8.56% |
| outliers | **NVFP4** | 72 | 8.73% | 12.8% | 28.3% |
| | Q8_0 | 136 | 1.16% | 1.57% | 4.28% |
| | Q4_0 | 72 | 14.5% | 22.0% | 48.2% |
| | Q4_0, rotated by 128 | 72 | 6.67% | 11.2% | 22.5% |
| offset | **NVFP4** | 72 | 9.55% | 12.2% | 9.55% |
| | Q8_0 | 136 | 0.55% | 0.73% | 0.55% |
| | Q4_0 | 72 | 8.81% | 11.2% | 8.81% |
| | Q4_0, rotated by 128 | 72 | 8.31% | 10.6% | 8.31% |

- **It loses about what Q4_0 loses**, in the same space, and 18 times what Q8_0 does. On normal values it is a little worse: the numbers of
  E2M1 lie close together near zero and 1 and 2 scales apart at the top.
- **An outlier spoils 15 other channels, not 31**, as a scale serves 16. A rotation spreads it over all and does better still.
- [`kvarn-cache`](../kvarn-cache/SPEC.md)'s keys lose 9.9% on normal values and 7.8% with outliers in 4 bits, its values 49% in 2.

These are synthetic rows: the effect on a model's output has to be measured on that model.
