# Variance-normalised key/value cache

A cache of keys in 4 bits and values in 2 bits, for ordinary grouped-query attention: about 21% of the
size of float16. It is encoded in tiles of 128 positions. Each tile is rotated by a Hadamard matrix, then
scaled along both axes, tokens and channels in turns, until all rows and all columns have nearly the same
variance. Only then do so few bits do.

The method is **KVarN** ([paper](https://arxiv.org/abs/2606.03458),
[code](https://github.com/huawei-csl/KVarN)). This is its preset `kvarn_k4v2_g128` with 8 iterations; the
bytes of a record are the same.

[`reference.py`](reference.py) is the same thing as code, in float64, and decides any disagreement.

## Shapes

Row-major and contiguous. `T = 128` throughout: the positions of a tile. `dim`, the channels of a head, is
a power of two, at least 4.

| Tensor | Type | Shape | |
|---|---|---|---|
| `k`, `v` of `encode` | uint16 | `[tiles][128][kv_heads][dim]` | float16 bits |
| `records` | uint8 | `[tiles][kv_heads][record_bytes]` | |
| `k`, `v` of `decode` | float32 | `[tiles][128][kv_heads][dim]` | |
| `q`, `y` | float32 | `[m][heads][dim]` | queries and results of the last `m` positions |
| `k`, `v` of `attend` | uint16 | `[128 + ring][kv_heads][dim]` | float16 bits: the plain part of the cache |

### A record

Keys and values of one head in one tile. Numbers are little-endian float16; `d` is `dim`.

| Bytes from | Length | | |
|---|---|---|---|
| `0` | `64 d` | `kq` | 4-bit codes of the keys, channel by channel: token `t` of channel `c` is in byte `(128 c + t) / 2`, the low half if `t` is even |
| `64 d` | `2 d` | `kstep[c]` | |
| `66 d` | `2 d` | `klow[c]` | |
| `68 d` | `256` | `ktoken[t]` | |
| `68 d + 256` | `32 d` | `vq` | 2-bit codes of the values, token by token: channel `c` of token `t` is in byte `(d t + c) / 4` of this part, at bit `2 (c mod 4)` |
| `100 d + 256` | `2 d` | `vchannel[c]` | |
| `102 d + 256` | `256` | `vstep[t]` | |
| `102 d + 512` | `256` | `vlow[t]` | |

That is `102 d + 768` bytes. `record_bytes` is this number rounded up to a multiple of 8 if `d < 256`, and to
a power of two if `d >= 256`. What is left over is zero.

| `dim` | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| used | 1176 | 1584 | 2400 | 4032 | 7296 | 13824 | 26880 | 52992 |
| `record_bytes` | 1176 | 1584 | 2400 | 4032 | 7296 | 13824 | 32768 | 65536 |

## Operations

`f16(x)` is `x` rounded to float16, halves to even. `H[i][j] = (-1)^popcount(i & j)` is the Hadamard matrix.

### `encode`: `k, v` -> `records`

Parameters: `tiles`, `kv_heads`, `dim`. For each tile and head, once for the keys and once for the values,
with `x[t][c]` one or the other:

```
r[t][c] = f16(f16(1 / sqrt(d)) * sum over j of x[t][j] * H[j][c])

token[t] = channel[c] = 1
z[t][c] = r[t][c] / (token[t] * channel[c])        always with the present scales
keep state 0
for i = 1 .. 8:
    keys:    update(token), then update(channel)
    values:  update(channel), then update(token)
    keep state i if its unevenness is not above that of the state kept so far

update(token):    token[t]   = exp(clip(ln token[t]   + ln clip(sd over c of z[t][c], 1e-3, 1e3), -0.3, 10))
update(channel):  channel[c] = exp(clip(ln channel[c] + ln clip(sd over t of z[t][c], 1e-3, 1e3), -0.3, 10))

unevenness = R(sd over c of z[t][c], for all t) + R(sd over t of z[t][c], for all c)
R(s) = max s / max(min s, 1e-8)
```

`sd` is the standard deviation with `n - 1` in the denominator. A state is `token` and `channel` together;
of equally uneven ones the last is kept. The updates go on from the present state, not from the one kept.
With the scales and the `z` of the kept state:

```
keys, for each channel c:                          values, for each token t:
    lo = min over t of z[t][c], hi = max               lo = min over c of z[t][c], hi = max
    step = max((hi - lo) / 15, 1e-10)                  step = max((hi - lo) / 3, 1e-10)
    kq[t][c] = clip(rint((z[t][c] - lo) / step), 0, 15)    vq[t][c] = clip(rint((z[t][c] - lo) / step), 0, 3)
    kstep[c] = f16(step * channel[c])                  vstep[t] = f16(step * token[t])
    klow[c]  = f16(lo * channel[c])                    vlow[t]  = f16(lo * token[t])
ktoken[t] = f16(token[t])                          vchannel[c] = f16(channel[c])
```

- **Two roundings before anything else:** the factor `1 / sqrt(d)` and the rotated numbers are both rounded
  to float16. The factor is exact if `log2 d` is even.
- **`rint`** rounds halves to even. Codes come from the unrounded `step` and `lo`; only decoding sees float16.
- **Scales** lie between `exp(-0.3) = 0.74` and `exp(10) = 22026`, or are 1 in state 0. The lower limit makes
  the result depend on the size of the numbers: see "How much the format loses".
- **Range:** rotated numbers, steps and lowest values must fit into float16. NaN and infinity are not supported.

### `decode`: `records` -> `k, v`

```
k'[t][c] = (kq[t][c] * kstep[c] + klow[c]) * ktoken[t]
v'[t][c] = (vq[t][c] * vstep[t] + vlow[t]) * vchannel[c]
k[t][c] = sum over j of k'[t][j] * H[j][c] / sqrt(d)            v the same from v'
```

Here `1 / sqrt(d)` is not rounded to float16. Every byte is a valid code; the parameters may be any finite float16 numbers.
Same parameters as `encode`.

### `attend`: `q, k, v, records` -> `y`

The queries belong to the positions `n - m .. n - 1` of a sequence whose keys and values are all in the
cache. With `p` the position of a query and `g = h / (heads / kv_heads)`, rounded down, its head in the cache:

```
s[j] = scale * sum over c of q[c] * K[j][c]        for the positions j = first .. p
w = softmax(s)
y = sum over j of w[j] * V[j]
first = max(0, p - window + 1) if window > 0, otherwise 0
```

`K[j]` and `V[j]` are read from one of two places, depending on the tile of `j` and that of the query:

```
from tile j / 128 - 1 of records, decoded      if 0 < j / 128 < p / 128        (divisions rounded down)
from the plain part, float16, in row
    j                          if j < 128
    128 + (j - 128) mod ring   otherwise
```

- **The first 128 positions are always read plain**, and so is the tile the query itself is in, up to and
  including the query.
- **Record 0 is that of positions 128 .. 255.** `records` has `tiles` of them; those not needed may hold anything.
- **It depends on a query's position only, never on the batch.** In a batch that crosses from one tile to the
  next, the tile just finished is read plain by the queries inside it and from its record by those behind it. So
  that tile has to be encoded before the call, and still be in the ring.
- **`ring`** is a multiple of 128, at least `n - max(128, 128 * floor((n - m) / 128))`. Rows without a visible
  position, and records and tokens of records before the window, may hold anything, NaN included.

Parameters: `m`, `n`, `heads` (a multiple of `kv_heads`), `kv_heads`, `dim`, `window`, `scale`, `ring`, `tiles`. The
cases also carry `spread` and `trend`, which only describe their random inputs.

## Reading records in attention

Rows need not be decoded one by one. The transform keeps dot products, so rotate the query once and take the
scores from the stored numbers; add up the stored values and transform the sum once. A tile's factors then come
out of the sums over its codes:

```
s[t] = scale * ktoken[t] * (sum over c of q'[c] klow[c]  +  sum over c of (q'[c] kstep[c]) kq[t][c])
sum over t of w[t] v'[t][c] = vchannel[c] * (sum over t of w[t] vlow[t]  +  sum over t of (w[t] vstep[t]) vq[t][c])
```

## How other caches differ

- **KVarN** has more presets (4-bit values, tiles of 64) and takes another number of iterations from the
  environment. It also keeps the first tile and the unfinished one in float16, but manages them as blocks of a
  server's pool. The paper gives neither the number of iterations nor the clips at 1e-3 and 1e3; they are from its code.
- **tr-infer** has the same records. For latent attention it has another tile, with one 4-bit
  plane, 16 iterations and other limits; that one is not covered here.
- **[Quantized key/value cache](../kv-cache-quant/SPEC.md)** in this repository rotates too, but scales each run of
  32 channels alone. It encodes any row at once; this format needs a whole tile first.

## Accuracy

Two different things. The tests are about the first only.

### How closely an implementation follows this arithmetic

**`encode`: every byte must be one that float32 arithmetic can give.** Three steps turn a rounding error into a
visible difference: rotated numbers are rounded to float16, one of nine states is chosen, and codes are rounded.
The choice matters most. Once a plane has converged, several states are equally even but for the last bits, and
they differ by a factor that has moved from `token` to `channel`: other bytes, the same decoded numbers.
So `encode_errors` in [`cases.py`](cases.py) carries an interval with every number, and asks whether all of a
plane's codes and parameters come from the same one of the states that may have been the most even. A number that
does not is an error, and none is allowed. (So a test cannot see which of two exactly equal states was kept.) Records made with 6, 7 or 9 iterations fail unless the plane had
converged. Of the codes of ordinary planes, one or two in a thousand have a choice between two neighbours.

**`decode` and `attend`** have a bound on each row's relative L2 error. For `attend` it is divided by
`1 + |scale| * sum over j, c of w[j] |q[c] K[j][c]|`: rounding a logit of size `a` changes a weight by `a` rounding
errors, whatever the implementation. Caches of 10,000 positions and more are listed apart, as `long`.

### How much the format loses

Relative L2 error of each row of `decode(encode(x))`, computed with the reference on 400 tiles of 128 channels.
"Outliers": normal values, but channels 17 and 90 are 30 times larger. "Uneven tokens": every token is
multiplied by `exp` of a normal number. "Offset": every channel has its own mean, with a deviation of 3.
"Unscaled" is state 0: the same codes without the iterations.

| Rows | Keys, mean | worst | unscaled | worst | Values, mean | worst | unscaled | worst |
|---|---|---|---|---|---|---|---|---|
| normal | 9.9% | 11.7% | 10.0% | 13.9% | 49.4% | 82.2% | 49.8% | 83.9% |
| outliers | 7.8% | 10.2% | 13.9% | 54.4% | 38.3% | 71.9% | 38.2% | 69.7% |
| uneven tokens | 12.6% | 432% | 86.2% | 4260% | 49.6% | 77.4% | 49.8% | 82.7% |
| offset | 3.2% | 4.2% | 3.2% | 4.4% | 50.4% | 78.2% | 49.7% | 76.7% |

- **Two bits lose half of a value vector's length.** What makes them usable is that the errors of many tokens
  are independent and average out in the sum over the cache.
- **Balancing is for keys with uneven tokens**, whose steps are shared by all tokens of a channel. Values
  have a step for each token, so there it changes little.
- **Tokens much smaller than 1 stay badly off**: no scale goes below 0.74, so in a tile with larger ones they
  get few distinct codes. That is the worst row above.

These are synthetic rows: the effect on a model's output has to be measured on that model.
