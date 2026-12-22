# Quantized key/value cache

Attention keeps the keys and values of every past token. This stores them in 8 or 4 bits: each run of
32 values shares one float16 scale. A few channels of real keys are much larger than the rest, and
set the scale for their neighbours; multiplying by a Hadamard matrix first spreads them over all
channels.

- **The format** is that of `Q8_0` and `Q4_0` in [ggml](https://github.com/ggml-org/llama.cpp)
  (`ggml/src/ggml-quants.c`), with codes and scales in separate arrays.
- **The rotation** for the cache was published in [QuaRot](https://arxiv.org/abs/2404.00456).
  [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/21038) combines it with this format.

[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous. `m` is the number of rows, `n` the values in a row: one head's key or
value, or those of all heads side by side.

| Tensor | Type | Shape | |
|---|---|---|---|
| `x` | float32 | `[m][n]` | keys or values |
| `codes` | uint8 | `[m][n * bits / 8]` | packed codes |
| `scales` | uint16 | `[m][n / 32]` | float16 bits |

A row takes `n * bits / 8 + n / 16` bytes: 53% of float16 at 8 bits, 28% at 4.

## Operations

### `hadamard`: `x` -> `x`, in place

```
x'[i] = sum over j of (-1)^popcount(i & j) * x[j] / sqrt(n)
```

The normalised Walsh-Hadamard transform in natural (Sylvester) order, on each row. It is its own
inverse and keeps lengths and dot products. Parameters: `m`, `n` (a power of two, at least 2).

### `encode`: `x` -> `codes, scales`

```
y = x                                                 if rot = 0
y = hadamard of every rot consecutive values of x     otherwise
for each block of 32 consecutive values y[0..31], and its scale d:
    8 bits:  d = max |y| / 127            q[i] = round(y[i] / d), halves away from zero
    4 bits:  d = peak / -8                q[i] = min(15, floor(y[i] / d + 8.5))
    scale = d rounded to float16, halves to even
```

Parameters: `m`, `n` (a multiple of 32), `bits` (8 or 4), `rot` (0, or a power of two from 32 that
divides `n`). `x` is not changed.

- **`peak`** is the value of largest magnitude *with its sign*; if several have that magnitude, the
  first. So `d` may be negative, and `peak` itself always gets code 0, which stands for -8.
- **Quantization divides by the unrounded `d`.** Only decoding sees the float16 scale.
- **Clipping:** 8-bit codes are -127 to 127 by construction and never clip; -128 is not produced. At
  4 bits a value of `-peak` would be code 16 and becomes 15; nothing else clips by more than half a step.
- **Halves at 4 bits** round up in `y / d`: towards the sign opposite to `peak`'s.
- **A zero block** has codes 0 and scale `+0` at 8 bits, codes 8 and scale `-0` (`0x8000`) at 4 bits. A
  block with `|d| < 2^-126` gets the codes of a zero block; `1 / d` need not be finite there.
- **Range:** a `|d|` below 2^-25 rounds to a zero scale, so the block decodes to zero. A `|d|` of 65520
  or more has no float16 scale; such input, infinity and NaN are not supported.
- **Packing:** at 8 bits byte `i` of a block is `q[i]` in two's complement. At 4 bits byte `i` of its 16
  is `q[i] | q[i + 16] << 4`: the low halves hold the first 16 values, the high halves the last 16.

### `decode`: `codes, scales` -> `x`

```
y[i] = scale * q[i]          8 bits
y[i] = scale * (q[i] - 8)    4 bits
x = y                                                 if rot = 0
x = hadamard of every rot consecutive values of y     otherwise
```

Same parameters. Every byte is a valid code.

## Using it in attention

Rotation keeps dot products, so keys need not be rotated back: rotate the query the same way and take
the scores from the stored keys. For values, sum the rotated ones and transform the sum once.

## How other caches differ

- **ggml** stores a block as its scale followed by its codes, 34 or 18 bytes; the bytes themselves are
  the same. llama.cpp rotates keys by the largest power of two that divides the head size (at least 64)
  and values by 64, and only if the head size is a multiple of 64. ggml has no rule for tiny blocks:
  where `1 / d` overflows, its 4-bit codes are 0, not 8. They decode to zero either way.
- **ExLlamaV3** also has blocks of 32 with a float16 scale, for 2 to 8 bits, with another packing and
  optional companding. It is another format.
- **[KVarN](https://arxiv.org/abs/2606.03458)** rotates, then normalises the variance over tiles of 128
  tokens as well as over channels. It needs a whole tile before it can encode, and is another format.

## Accuracy

Two different things. The tests are about the first only.

**How closely an implementation follows this arithmetic.** Scales and codes must be those of the
reference, except where float32 rounding decides: if the exact `y / d` is so near a boundary between two
codes that a float32 computation can land on the other side, both codes are right; likewise a scale
between two float16 numbers, and at 4 bits the sign of `peak` if two rotated values of opposite sign are
equally large to within rounding. `encode_errors` in [`cases.py`](cases.py) computes that range for every
value; anything outside it is an error, and none is allowed. In 4 million values with outliers, float32
rounding changed about 6 codes in a million (8 bits, rotated by 128) and never by more than one step.
Where nothing rounds, ties must follow the rules above. `decode` must be exact without rotation; with it,
the bound is on each row's relative L2 error.

**How much the format loses.** Relative L2 error of `decode(encode(x))`, computed with the reference on
100,000 rows of 128 values. "Outliers": normal values, but channels 17 and 90 are 30 times larger. "Other
channels" is the error over the other 126 relative to their own size.

| Rows | Bits | `rot` | Mean | Worst row | Other channels |
|---|---|---|---|---|---|
| normal | 8 | 0 | 0.53% | 0.81% | 0.54% |
| | 8 | 64 | 0.53% | 0.79% | 0.53% |
| | 8 | 128 | 0.53% | 0.83% | 0.53% |
| | 4 | 0 | 8.56% | 12.3% | 8.59% |
| | 4 | 64 | 8.56% | 12.2% | 8.59% |
| | 4 | 128 | 8.56% | 13.2% | 8.59% |
| outliers | 8 | 0 | 1.16% | 1.60% | 4.80% |
| | 8 | 64 | 0.36% | 0.70% | 1.25% |
| | 8 | 128 | 0.41% | 0.72% | 1.45% |
| | 4 | 0 | 14.5% | 22.0% | 50.4% |
| | 4 | 64 | 5.98% | 11.7% | 20.8% |
| | 4 | 128 | 6.68% | 11.8% | 24.0% |

Rotation does nothing for normal values and helps with outliers, most of all the channels beside
them. These are synthetic rows: the effect on a model's output has to be measured on that model.
