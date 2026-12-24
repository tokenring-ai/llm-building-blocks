# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the variance-normalised key/value cache."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("kvarn_cache_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

T, KEY, VALUE = ref.T, ref.KEY, ref.VALUE

# encode: no byte may be one that float32 arithmetic cannot give; see encode_errors.
# decode: the worst row of the suite and of some 500 random cases was 1.6e-7 (8 channels, CPU), 1.4e-7 on CUDA.
# attend: the worst of some 2000 random cases was 2.2e-6, at 4 channels, where few numbers can all but cancel; from 32
# channels on 9e-7 on the CPU and 6e-7 on CUDA. Caches of 10,000 positions and more: 6e-7 and 4e-7. Running sums over
# 100,000 positions give 6.5e-6 and do not pass.
BOUNDS = {
    "encode": {"records": 0.0},
    "decode": {"k": 2e-7, "v": 2e-7},
    "attend": {"y": 3e-6, "long": 1.5e-6},
}
BENCH_PARAMS = ("tiles", "m", "n", "heads", "kv_heads", "dim")

U = 2.0**-24  # float32 unit roundoff
LONG = 10000


def errors(op, p, inputs, got, want):
    if op == "encode":
        return {"records": encode_errors(p, inputs, got["records"])}
    if op == "decode":
        return {name: row_error(got[name], want[name]).max() for name in ("k", "v")}
    off = row_error(got["y"], want["y"]) / (1 + ref.steepness(p, inputs))
    return {"long" if p["n"] >= LONG else "y": float(off.max())}


def row_error(got, want):
    """Relative L2 error along the last axis; NaN and infinity count as infinite."""
    off = np.linalg.norm(np.asarray(got, np.float64) - want, axis=-1)
    off = off / np.maximum(np.linalg.norm(want, axis=-1), np.finfo(np.float32).tiny)
    return np.where(np.isfinite(off), off, np.inf)


# --- encode ---------------------------------------------------------------------------------------
# An implementation computes in float32, and three things in this format turn a rounding error into a
# visible difference: rotated values are rounded to float16, the most even of nine states is kept, and
# codes are rounded. So what follows carries, beside every float64 number, how far a float32 one may be
# from it, and asks whether the record can be explained: all of a plane by the same one of the states
# that may have been the most even. A byte that cannot is an error; none is allowed.
#
# The margins, in units of U: a rotated value may be off by ROTATED times the RMS of its row; a standard
# deviation by SUMMED times the RMS of the numbers it is of, and by SPREAD standard deviations of what
# independent errors of those numbers do to it; a logarithm or exponential by LOG.
ROTATED, SUMMED, SPREAD, LOG = 32, 16, 3, 4


def rotated_with_margin(x):
    """Rotated planes and how far each value may be from what an implementation has: 0 unless the exact
    value is so near the middle of two float16 numbers that either may be found."""
    dim = x.shape[-1]
    exact = x @ ref.signs(dim) * ref.f16(dim**-0.5)
    # Sums of float16 numbers are exact in float32 while they fit into 24 bits. Then so is the product with
    # a power of two, and the rule for ties has to be followed.
    grid = np.where(x == 0, np.inf, 2.0 ** (np.maximum(np.frexp(x)[1], -13) - 11)).min(axis=-1, keepdims=True)
    fits = np.abs(x).sum(axis=-1, keepdims=True) <= grid * 2.0**24
    slack = ROTATED * U * np.sqrt((x**2).mean(axis=-1, keepdims=True))
    slack = np.where(fits, 0 if np.log2(dim) % 2 == 0 else 3 * U * np.abs(exact), slack)
    y = ref.f16(exact)
    return y, np.maximum(ref.f16(exact + slack) - y, y - ref.f16(exact - slack))


def deviation_with_margin(x, off, along):
    """The standard deviation of x along an axis, and how far off it may be if the values are by `off`."""
    n = x.shape[along]
    d = x - x.mean(axis=along, keepdims=True)
    sd = np.sqrt((d**2).sum(axis=along) / (n - 1))
    size = np.sqrt((off**2).sum(axis=along) / (n - 1))
    effect = np.sqrt(((d * off) ** 2).sum(axis=along)) / (n - 1) / np.maximum(sd, 1e-300) + size**2 / np.maximum(sd, 1e-300)
    return sd, np.minimum(SPREAD * effect, size) + SUMMED * U * np.sqrt((x**2).mean(axis=along))


def states(x, off, kind):
    """The states 0 to ITERATIONS of ref.balance: for each the lower and upper ends of the logarithms of
    the scales by axis, and of its unevenness."""
    low = {1: np.zeros(x.shape[:2]), 2: np.zeros((len(x), x.shape[2]))}
    high = {a: v.copy() for a, v in low.items()}

    def without(axis):
        """The deviations if only the other axis were scaled, and their margins."""
        other = 3 - axis
        mid = np.expand_dims((low[other] + high[other]) / 2, axis)
        rel = np.expand_dims((high[other] - low[other]) / 2, axis) + LOG * U
        y = x * np.exp(-mid)
        return deviation_with_margin(y, off * np.exp(-mid) + np.abs(y) * rel, other)

    def ends(axis):
        sd, slack = without(axis)
        return np.maximum(sd - slack, 0) * np.exp(-high[axis] - LOG * U), (sd + slack) * np.exp(-low[axis] + LOG * U)

    def unevenness():
        lo = hi = 0
        for axis in (1, 2):
            a, b = ends(axis)
            lo = lo + a.max(axis=1) / np.maximum(b.min(axis=1), 1e-8)
            hi = hi + b.max(axis=1) / np.maximum(a.min(axis=1), 1e-8)
        return lo, hi

    out = [({a: (low[a].copy(), high[a].copy()) for a in low}, *unevenness())]
    for _ in range(ref.ITERATIONS):
        for axis in (1, 2) if kind == KEY else (2, 1):
            sd, slack = without(axis)
            with np.errstate(divide="ignore"):
                a = low[axis] + np.log(np.clip(np.maximum(sd - slack, 0) * np.exp(-low[axis]), 1e-3, 1e3))
                b = high[axis] + np.log(np.clip((sd + slack) * np.exp(-high[axis]), 1e-3, 1e3))
            low[axis], high[axis] = np.clip(a - LOG * U, -0.3, 10), np.clip(b + LOG * U, -0.3, 10)
        out.append(({a: (low[a].copy(), high[a].copy()) for a in low}, *unevenness()))
    return out


def between(value, low, high):
    return (value >= ref.f16(low)) & (value <= ref.f16(high))


def explained(x, off, scales, kind, codes, step, lowest, other):
    """Whether the codes [planes][T][dim], the steps and lowest values of the lines, and the scales of the other
    axis can come from a state: the fraction that cannot, by plane. Also the fraction of codes with a choice."""
    line, along = (2, 1) if kind == KEY else (1, 2)  # the axis with a step for each line, and the other
    (a, b), (la, lb) = scales[along], scales[line]
    bad = [~between(other, np.exp(a) * (1 - LOG * U), np.exp(b) * (1 + LOG * U))]
    # In units before the line's own scale is divided out: it is multiplied back into step and lowest.
    mid = np.expand_dims((a + b) / 2, line)
    y = x * np.exp(-mid)
    slack = off * np.exp(-mid) + np.abs(y) * (np.expand_dims((b - a) / 2, line) + LOG * U)
    lo, lo_a, lo_b = y.min(axis=along), (y - slack).min(axis=along), (y + slack).min(axis=along)
    hi, hi_a, hi_b = y.max(axis=along), (y - slack).max(axis=along), (y + slack).max(axis=along)
    top = ref.LEVELS[kind]
    floor_a, floor_b = 1e-10 * np.exp(la) * (1 - LOG * U), 1e-10 * np.exp(lb) * (1 + LOG * U)
    size = np.maximum(np.abs(lo), np.abs(hi))
    s = np.maximum((hi - lo) / top, np.sqrt(floor_a * floor_b))
    s_a = np.maximum((hi_a - lo_b) / top - LOG * U * size, floor_a)
    s_b = np.maximum((hi_b - lo_a) / top + LOG * U * size, floor_b)
    bad.append(~between(step, s_a * (1 - LOG * U), s_b * (1 + LOG * U)))
    bad.append(~between(lowest, lo_a - LOG * U * np.abs(lo), lo_b + LOG * U * np.abs(lo)))
    lo, s, s_a, s_b, lo_a, lo_b, size = (np.expand_dims(v, along) for v in (lo, s, s_a, s_b, lo_a, lo_b, size))
    v = (y - lo) / s
    margin = (slack + (lo_b - lo_a) / 2 + LOG * U * size) / s_a + v * (s_b - s_a) / s_a + LOG * U * top
    first, last = [np.clip(np.rint(v + e), 0, top) for e in (-margin, margin)]
    bad.append((codes < first) | (codes > last))
    n = len(x)
    wrong = sum(b.reshape(n, -1).sum(axis=1) for b in bad) / sum(b[0].size for b in bad)
    return wrong, (first != last).reshape(n, -1).mean(axis=1)


def plane_errors(x, kind, f):
    """By plane: the fraction of a record's numbers that no state explains, and of codes with a choice."""
    x, off = rotated_with_margin(x)
    if kind == KEY:
        parts = f["k_codes"], f["k_step"], f["k_low"], f["k_token"]
    else:
        parts = f["v_codes"], f["v_step"], f["v_low"], f["v_channel"]
    every = states(x, off, kind)
    least = np.min([high for _, _, high in every], axis=0)
    wrong, choice = np.full(len(x), np.inf), np.zeros(len(x))
    for scales, low, _ in every:
        i = np.flatnonzero((low <= least) & (wrong > 0))
        if len(i):
            now, free = explained(x[i], off[i], {a: (lo[i], hi[i]) for a, (lo, hi) in scales.items()}, kind, *(v[i] for v in parts))
            choice[i] = np.where(now < wrong[i], free, choice[i])
            wrong[i] = np.minimum(wrong[i], now)
    return wrong, choice


def encode_errors(p, inputs, got):
    dim = p["dim"]
    r = got.reshape(p["tiles"] * p["kv_heads"], -1)
    f = ref.fields(r, dim)
    worst = float((r[:, ref.record_bytes(dim)[0] :] != 0).any())  # what fills a record up is zero
    if any(not np.isfinite(v).all() for v in f.values()):
        return np.inf
    for name, kind in (("k", KEY), ("v", VALUE)):
        x = ref.halves(inputs[name]).transpose(0, 2, 1, 3).reshape(-1, T, dim)
        for i in range(0, len(x), 16):  # not at once: memory
            worst = max(worst, plane_errors(x[i : i + 16], kind, {k: v[i : i + 16] for k, v in f.items()})[0].max())
    return float(worst)


# --- inputs ---------------------------------------------------------------------------------------

GAUSSIAN, UNEVEN, EDGES, LEADING = 0, 1, 2, 3


def edges(dim, rng):
    """Planes [13][T][dim] where something is zero, constant, tied, huge or tiny."""
    x = rng.normal(0, 1, (13, T, dim))
    x[0] = 0
    x[1] = x[1, :1]  # every token the same: channels have no deviation at all
    x[2, 5] = 0
    x[3] = np.where(np.arange(dim) == dim // 2, x[3], 0)  # rotated, all channels are the same but for signs
    x[4] = 1.7  # rotated, only channel 0 is not zero
    x[5] = np.rint(4 * x[5])  # whole numbers: sums that lie exactly between two float16 numbers
    x[6] *= 12000 / np.abs(x[6]).max() / np.sqrt(dim) * 4
    x[7] *= 2e-6  # subnormal in float16
    x[8] *= np.exp(rng.normal(0, 3, (T, 1)))  # not balanced after eight iterations
    x[9, 77, dim // 3] = 1000
    x[10] = np.where(np.arange(T) % 2, 1, -1)[:, None] * np.abs(x[10])
    x[11] = 0
    x[11, 3, 1] = -2.3
    x[12, :, dim - 1] += 30
    return x


def planes(p, rng):
    """Keys or values [tiles][T][kv_heads][dim]."""
    n, heads, dim, data = p["tiles"], p["kv_heads"], p["dim"], p["data"]
    if data == EDGES:
        x = np.resize(edges(dim, rng), (n * heads, T, dim)).reshape(n, heads, T, dim).transpose(0, 2, 1, 3)
    else:
        x = rng.normal(0, 1, (n, T, heads, dim))
        if data == LEADING:  # rotated, the first tokens and channels are far from the others: a mean guessed from them is wrong
            x[..., :8] += 6
            x[:, :8] += 6
            x = ref.rotate(x)
        if data == UNEVEN:  # tokens and channels of different sizes, and a channel with an offset, as real keys have
            x *= np.exp(rng.normal(0, 1, (n, T, heads, 1))) * np.exp(rng.normal(0, 0.7, (n, 1, heads, dim)))
            x[:, :, ::2, dim // 3] += 20
    return np.clip(x, -12000, 12000).astype(np.float16)


def random_records(count, dim, rng, token=1.0, pull=None):
    """Records [count][bytes] of random codes with keys and values of about unit size. `token` [count][T] scales
    the keys of a token; `pull` [dim] is added to the rotated keys before that."""
    used, size = ref.record_bytes(dim)
    r = np.zeros((count, size), np.uint8)
    token = np.broadcast_to(token, (count, T))
    codes = rng.integers(0, 256, (count, dim, T // 2), np.uint8)
    step = np.exp(rng.normal(0, 0.3, (count, dim))) / 4.6
    low = -7.5 * step + rng.normal(0, 0.3, (count, dim)) + (0 if pull is None else pull)
    channel = np.exp(rng.normal(0, 0.5, (count, dim)))
    channel[:, 0] *= 5
    channel[:, dim // 2] = 1e-6  # subnormal in float16
    v_step = np.exp(rng.normal(0, 0.3, (count, T))) / 1.1
    parts = [codes, step, low, token, rng.integers(0, 256, (count, 32 * dim), np.uint8), channel, v_step, -1.5 * v_step + 0.2]
    at = 0
    for x in parts:
        b = x.reshape(count, -1) if x.dtype == np.uint8 else ref.bits16(x)
        r[:, at : at + b.shape[1]] = b
        at += b.shape[1]
    assert at == used
    return r


def attention(p, rng):
    """Random inputs of one case of attend. The logits have about the standard deviation `spread`; `trend` adds
    a rise (or fall) along the cache. What no token reads holds NaN."""
    m, n, heads, kvh, dim, ring, tiles = (p[k] for k in ("m", "n", "heads", "kv_heads", "dim", "ring", "tiles"))
    first = n - m  # the position of the first token
    seen = int(ref.first_seen(first, p["window"]))
    count = (n - 1) // T + 1
    pull, token = np.zeros(dim), np.ones((count, T))
    q = rng.normal(0, 1, (m, heads, dim)) * p["spread"] / (p["scale"] * np.sqrt(dim))
    if p["trend"]:
        pull = 2 * rng.choice([-1.0, 1.0], dim)
        q += ref.rotate(pull) * abs(p["trend"]) / (p["scale"] * 4 * dim)
        token = 0.02 + np.arange(count * T).reshape(count, T) / (count * T)
        token = token if p["trend"] > 0 else 1.04 - token
    token = token[:, None] * np.exp(rng.normal(0, 0.1, (count, kvh, T)))
    r = random_records(count * kvh, dim, rng, token.reshape(-1, T), pull)  # of every tile, for the plain rows too
    out = {name: np.full((T + ring, kvh, dim), np.nan, np.float16) for name in "kv"}
    sealed = np.full((tiles, kvh, r.shape[1]), 0xFF, np.uint8)
    r = r.reshape(count, kvh, -1)
    j = np.arange(seen, n)
    plain = j[(j < T) | (j >= first // T * T)]
    for tile in np.unique(plain // T):
        at = plain[plain // T == tile]
        for name, rows in (("k", ref.stored_keys), ("v", ref.stored_values)):
            out[name][ref.plain_row(at, ring)] = ref.rotate(rows(r[tile], dim))[:, at % T].transpose(1, 0, 2)
    last = (n - 1) // T  # tiles 1 to last - 1 are read from records by some token, from position `seen` on
    lo = max(1, seen // T)
    if last > lo:
        sealed[lo - 1 : last - 1] = r[lo:last]
        hidden = np.arange(T) < seen - lo * T  # the window starts within the first of them
        params = sealed[lo - 1].copy().view(np.uint16)
        for at in (68 * dim, 102 * dim + 2 * T, 102 * dim + 4 * T):  # the parameters of a token
            params[:, at // 2 : at // 2 + T][:, hidden] = 0x7FFF
        sealed[lo - 1] = params.view(np.uint8)
    return {"q": q.astype(np.float32), **{k: v.view(np.uint16) for k, v in out.items()}, "records": sealed}


def tensors(op, p, rng):
    """Random inputs of one case."""
    if op == "attend":
        return attention(p, rng)
    if op == "encode":
        return {name: planes(p, rng).view(np.uint16) for name in "kv"}
    count = p["tiles"] * p["kv_heads"]
    token = np.exp(rng.normal(0, 1, (count, T)))
    return {"records": random_records(count, p["dim"], rng, token).reshape(p["tiles"], p["kv_heads"], -1)}


def tile(op, tiles, kv, dim, data=GAUSSIAN):
    return op, {"tiles": tiles, "kv_heads": kv, "dim": dim, **({"data": data} if op == "encode" else {})}


def case(m, n, heads=4, kv=2, dim=128, window=0, spread=1.0, trend=0.0, scale=None, ring=None):
    return "attend", {"m": m, "n": n, "heads": heads, "kv_heads": kv, "dim": dim, "window": window, "scale": scale or dim**-0.5,
                      "ring": ring or T * ((m - 1) // T + 2), "tiles": n // T + 1, "spread": spread, "trend": trend}  # fmt: skip


BATCHES = (1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 72, 127, 128, 129, 257)
TESTS = (
    [tile("encode", 2, 3, dim, data) for dim in (4, 8, 16, 32, 64, 128, 256, 512) for data in (GAUSSIAN, UNEVEN, LEADING)]
    + [tile("encode", 1, 13, dim, EDGES) for dim in (4, 8, 16, 32, 64, 128, 256, 512)]
    + [tile("encode", 5, 8, 128, UNEVEN), tile("encode", 1, 1, 128), tile("encode", 1, 32, 64, UNEVEN)]
    # here deviations summed one after another around a guess of the mean are not accurate enough
    + [tile("encode", 1, 8, 256, LEADING), tile("encode", 2, 8, 512, LEADING)]
    + [tile("decode", tiles, kv, dim) for dim in (4, 8, 16, 32, 64, 128, 256, 512) for tiles, kv in ((1, 1), (3, 5))]
    # around every boundary of a tile, for few and many tokens
    + [case(m, n, dim=dim) for dim in (64, 128, 256) for m, n in ((1, 1), (2, 2), (1, 127), (1, 128), (1, 129), (1, 256), (1, 257),
       (1, 384), (1, 385), (3, 258), (100, 300), (300, 300), (200, 700))]
    + [case(m, 900 + 13 * m % 128) for m in BATCHES] + [case(m, m, 3, 1) for m in BATCHES]
    + [case(m, 700, 6, 2, 32) for m in (1, 9, 65, 140)]
    + [case(m, 700, 4, 2, dim) for dim in (4, 8, 16, 512) for m in (1, 9, 140)]
    # heads: up to four and more to a head of the cache
    + [case(m, 520, h, kv, dim) for h, kv in ((1, 1), (3, 1), (4, 1), (5, 1), (8, 1), (16, 16), (24, 8), (12, 6)) for dim in (64, 128) for m in (1, 5, 70)]
    # windows that start anywhere, within the batch and before it
    + [case(m, 1100, 4, 2, dim, w) for dim in (64, 128) for w in (1, 2, 127, 128, 129, 200, 256, 500, 1099, 5000) for m in (1, 6, 65, 400)]
    # a ring longer than needed
    + [case(m, 1500, 4, 2, 128, ring=1280) for m in (1, 80)]
    # flat weights, one-hot weights, logits that rise or fall along the cache
    + [case(m, 3000, 4, 2, dim, spread=s, trend=r) for dim in (128, 256) for s, r in ((0.01, 0), (30, 0), (1, 200), (1, -200)) for m in (1, 70)]
    + [case(m, 1000, scale=s) for s in (1.0, 0.02) for m in (1, 80)]
    # long caches
    + [case(1, 100000, 2, 1, dim, spread=s) for dim in (64, 128) for s in (0.01, 1)] + [case(80, 20000, 3, 1, spread=0.01)]
    # flat weights over few channels: long sums of codes of one sign, which the lowest values then take away again
    + [case(m, 464, 18, 3, 4, spread=s) for m in (1, 374) for s in (0.01, 5)]
    # sizes of real models
    + [case(m, n, 32, 8) for m, n in ((1, 8192), (512, 512), (256, 2048))]
)  # fmt: skip

# The 8 heads of 128 channels of Llama 3 8B's cache.
BENCH = [tile(op, tiles, 8, 128, *((UNEVEN,) if op == "encode" else ())) for op in ("encode", "decode") for tiles in (1, 4, 16)] + [
    case(m, n, 32, 8) for m, n in ((1, 1024), (1, 16384), (1, 65536), (16, 4096), (64, 2048), (256, 2048), (512, 512))
]
