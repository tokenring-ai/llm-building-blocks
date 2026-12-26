# EXL3 matrix product

A weight matrix in the trellis format of EXL3, multiplied by float32 activations: every linear layer
of a model that runs from an EXL3 quantization, and the experts of its mixture-of-experts layers, which are three such products each. The weights are stored rotated, as 16-bit windows into a
ring of bits, and take 1 to 8 bits each.

The format is [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s. It is a variant of
[QTIP](https://arxiv.org/abs/2406.11235) (trellis codes with a computed codebook, incoherence by Hadamard
matrices); there is no other description of its bytes. This file describes what is in the safetensors files,
for the codebook `mul1`, which exists since version 0.0.10 and has been the default since July 2026. [`reference.py`](reference.py) is
this file as code, in float64, and decides any disagreement. The codebook's constants and the order inside a
tile are in [`exl3_codebook.py`](exl3_codebook.py), which is ExLlamaV3's work and carries its MIT notice:
keep that notice with any copy of them.

## Tensors

`k` is the number of columns (inputs), `n` the number of rows (outputs), `m` the number of tokens, `bits` the
rate. Everything is contiguous and little-endian, the last index the fastest. `f16` is IEEE half precision,
passed as its bits in uint16.

| Tensor | Type and shape | Name in the file | |
|---|---|---|---|
| `trellis` | uint16 `[k / 16][n / 16][16 bits]` | `<layer>.trellis`, I16 | a tile of 16 inputs by 16 outputs for each `16 bits` numbers |
| `suh` | f16 `[k]` | `<layer>.suh`, F16 | sign and scale of each input |
| `svh` | f16 `[n]` | `<layer>.svh`, F16 | sign and scale of each output |
| `x` | float32 `[m][k]` | | activations |
| `y` | float32 `[m][n]` | | the result |
| `tiles` | uint16 `[n / 16][k / 16][16 bits]` | | the trellis with its first two axes exchanged |
| `r` | f16 `[k][n]` | | the rotated weights |

**The trellis has inputs first**, unlike the weight of a linear layer.

`k` and `n` are multiples of 128. ExLlamaV3 pads a layer with zeros up to that: a shorter `x` is continued
with zeros, and the outputs too many are dropped.

`bits` is 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7 or 8, and is one sixteenth of the trellis's last axis. An
implementation may handle some of them only. `peak` and `scale` only shape the test data.

**What the file says about the codebook.** A layer in `mul1` has a scalar I32 `<layer>.mul1` (its value,
-2082680531, is the multiplier below). With a tensor `<layer>.mcg` in its place, or with neither, the codebook
is another one, and nothing here applies. A `<layer>.bias` (F16 `[n]`) is added to `y` afterwards and is not
part of the operation. Files written before `suh` and `svh` have `su` and `sv` (I16 `[k / 16]`, `[n / 16]`):
bit `j`, from the lowest, of number `i` set means -1 for element `16 i + j`, otherwise it is 1.

## From bits to weights

**Bits.** Read a tile's `16 bits` uint16 as `8 bits` little-endian uint32 (the first uint16 is the lower
half). The highest bit of the first uint32 is bit 0 of the ring, its lowest bit 31, the highest bit of the
second uint32 is bit 32, and so on up to bit `256 bits - 1`, after which bit 0 follows again.

**States.** State `t`, `t = 0..255`, is the number formed by the 16 bits of the ring that end just before bit

```
e = floor((t + 1) * bits)          so they are the bits e - 16 .. e - 1, modulo 256 bits
```

the first of them the highest. The rounding matters for 1.5, 2.5 and 3.5 only. Neighbouring states share
all but `bits` of their bits. The first states reach back into the end of the ring. **Every bit pattern is a
valid tile.**

**Codebook.** For a state `s`,

```
p = s * 0x83DCD12D  modulo 2^32
b = the sum of the four bytes of p                 0 .. 1020
weight = f16((1024 + b) * f16(0x1EEE) + f16(0xC931))
```

The two constants are given by their bits; they are 0.00676727294921875 and -10.3828125. The result is
rounded once, to the nearest float16, ties to even. float32 holds the unrounded value exactly. The weights
look normally distributed with variance 1.

**Position.** State `t` is the weight of the tile at input `i` and output `o`:

```
q = t / 8, j = t % 8                               integer division
i = 2 (q % 4) + (j & 1) + 8 (j >> 1 & 1)
o = q / 4 + 8 (j >> 2)
```

That is the order in which tensor cores with 16 by 8 by 16 tiles want them. The tile at `trellis[a][c]` holds
`r[16 a + i][16 c + o]`.

**Rotation.** `H` is the 128 by 128 matrix `H[i][j] = (-1)^popcount(i & j) / sqrt(128)`. It is symmetric and its
own inverse. `H_k` and `H_n` have it on the diagonal, once for each 128 inputs or outputs. The matrix that
the layer multiplies by is

```
W^T = diag(suh) H_k r H_n diag(svh)                [k][n]
```

## Operations

### `mul`: `trellis, suh, svh, x` -> `y`

```
z = (x * suh) H_k                                  for each token
y = ((z r) H_n) * svh
```

with float32 activations. An implementation computes with about float32 precision and may order the sums as
it likes. The weights are those above, rounded to float16.

### `mul_f16`: `trellis, suh, svh, x` -> `y`

The same with `z` rounded to float16, so that a GPU's float16 tensor cores can form `z r`. This is **another,
less accurate operation**: its results differ from those of `mul` by 2e-4 (relative L2 error of a token), and
more for activations so small that `z` is subnormal in float16.

The rounded `z` is defined exactly, as float32 arithmetic with a rounding after every operation:

```
v[i] = x[i] * suh[i]
for h = 1, 2, 4, 8, 16, 32, 64:
    for each pair i, i + h of the 128 with (i & h) == 0:
        v[i], v[i + h] = v[i] + v[i + h], v[i] - v[i + h]
z[i] = f16(v[i] * s)            s = 1 / sqrt(128) in float32, 0x3DB504F3; nearest, ties to even
```

No product and sum may be fused. Subnormal float16 are kept. **Every `|v[i] * s|` must be below 65520**, where
float16 ends; nothing is said about results otherwise. From there on it is `y = ((z r) H_n) * svh` as above.

### `decode`: `trellis` -> `r`

The rotated weights as float16, bit for bit. For an engine that prefers to multiply by a dense matrix, or as the
first step of making `W`.

### `rows_first`: `trellis` -> `tiles`

```
tiles[c][a] = trellis[a][c]                        whole tiles; nothing changes inside of them
```

A kernel that computes some outputs from all inputs reads its tiles in this order one after the other. It takes
no more room and is done once, when a model is loaded. The implementations here want it: **their times for `mul`
and `mul_f16` do not include it**, and it is timed by itself.

### `experts`: `idx, weight, x`, and three matrices for each expert -> `y`

A mixture-of-experts layer whose experts are EXL3 matrices: `experts` of [`moe-experts`](../moe-experts/SPEC.md) with silu
as its activation and this format in place of blocks. The router has chosen already.

`pool` is the number of experts, `picks` how many each token takes, `h` the width of the model, `ffn` that inside of an
expert. `bits_gate`, `bits_up` and `bits_down` are the rates, the same for all experts of a pool. (In the two published models looked
at, the three are equal as well: 2 bits for Qwen3.8-Flash-Next, 3 for GLM-5.3-Flash.) `h` and `ffn` are multiples of 128.

| Tensor | Type and shape | |
|---|---|---|
| `trellis_gate`, `trellis_up` | uint16 `[pool][h / 16][ffn / 16][16 bits]` | as `trellis` above, `k` is `h` and `n` is `ffn` |
| `trellis_down` | uint16 `[pool][ffn / 16][h / 16][16 bits]` | `k` is `ffn` and `n` is `h` |
| `suh_gate`, `suh_up`, `svh_down` | f16 `[pool][h]` | |
| `svh_gate`, `svh_up`, `suh_down` | f16 `[pool][ffn]` | |
| `x` | float32 `[m][h]` | |
| `idx` | int32 `[m][picks]` | the experts of each token |
| `weight` | float32 `[m][picks]` | |
| `y` | float32 `[m][h]` | |

```
f(e, x) = silu(gate[e] x) * (up[e] x)                    [ffn], silu(v) = v / (1 + exp(-v))
y[t]    = sum over j of weight[t][j] * down[e] f(e, x[t])      with e = idx[t][j]
```

where each of the three products is `mul`. An `idx` below 0 or from `pool` on is no expert, and adds nothing; its weight is not looked at.
A token may take the same expert twice, and both count. The order within a token does not matter. The same call gives the same bits each time.

`shared` and `data` only shape the test data. With `shared` 1, `suh_up` equals `suh_gate`, as in models that were
quantized so; an implementation may make use of it, and must find it out by itself.

### `experts_f16`: as `experts`

The same with `mul_f16` for each of the three products. In between, everything is float32: `gate[e] x`, `up[e] x` and `f`
are not rounded to float16. It differs from `experts` as `mul_f16` does from `mul`.

The rotated inputs of `gate` and `up` are exactly defined, as above. **Those of `down` depend on `f`**, of which float32 arithmetic gives
the last digits as it likes. So a value next to the middle between two float16 may be rounded either way, and either result is right. `errors()` in [`cases.py`](cases.py) finds these values, and which way each of them went from the outputs; every other
rounding must be the right one.

## What other programs do

- **ExLlamaV3 does not always round the weights to float16.** Its kernels that decode to float16 and its quantizer do. Its
  CPU path and its integer and float32 kernels for few tokens use `(b - 510) * f16(0x1EEE)` as it is. A
  weight then differs by up to 0.0028, 0.18% in the mean square, and `y` by 1e-3 to 4e-3 on random data.
- **ExLlamaV3 rounds more.** Depending on the path, `x`, `z`, `z r` and `y` are float16 or `z` is an 8-bit integer.
- **tr-infer stores `tiles`** in its own files, not `trellis`.
- **SlenderEngine** computes `experts` for single tokens and nearly `experts_f16` for a few, on NVIDIA GPUs; on AMD GPUs the latter for single tokens as well. For
  long prompts it also rounds `x` and `f` to float16. The sums of its rotations are formed in another order, so some values are rounded otherwise.

## Accuracy

Each token's output row is compared with the float64 reference by relative L2 error, integers and float16 bits
exactly, and `experts_f16` as said there. The bounds and where they come from are in [`cases.py`](cases.py).

## Speed

The recorded times are for one matrix multiplied again and again. The largest has 12 MB and fits in the
last-level cache of the hardware measured, so **these are times for a matrix in cache**; those of the experts are for pools that do not fit there, a new set of experts for
each token but the same tokens again and again, so that what few tokens take is in cache as well. A model walks through all of its
matrices for every token.
