# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of attention over a key/value cache."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("kv_attention_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
FP8 = ref.FP8  # what the cache of attend_fp8 is

# The error of a head of a token is |got - want| / (|want| (1 + a)), in L2 norms over its channels; the
# worst one counts. `a` is the size of the terms that a logit is a sum of (`steepness` in reference.py):
# float32 rounds a logit in proportion to it, and the exponential makes that a relative error of the
# weight, so no float32 kernel can do better than some multiple of 1 + a. Flat weights have a near 0, the
# steepest cases here 200.
# Two classes: "long" for LONG positions or more, "y" for the others. The first implementation reaches
# 4.3e-7 (y) and 1.4e-6 (long). A plain float32 sum over all positions reaches 1.3e-6 and 5.9e-6: a long
# sum needs partial sums. Rounding only the queries, or only the weights, to float16 gives up to 5.0e-5
# and 2.5e-5; to bfloat16, 4.5e-4 and 2.0e-4.
# attend_fp8 has the same bounds: its cache holds other numbers, and the arithmetic after that is the same. Only there can the
# value with nearly all the weight be zeros, so that `want` consists of what tiny weights bring. So `a` is there the larger of two
# averages, by weight and by what a position adds to y, and of |got - want| the weights below 2^-126 of the largest one do not
# count (`too_small`), which float32 has no normal numbers for.
BOUNDS = {"attend": {"y": 1.5e-6, "long": 3e-6}, "attend_fp8": {"y": 1.5e-6, "long": 3e-6}}
BENCH_PARAMS = ("m", "n", "heads", "kv_heads", "dim", "k_type", "v_type")

LONG = 10000


def errors(op, p, inputs, got, want):
    a, b = np.asarray(got["y"], np.float64), want["y"]
    size = np.maximum(np.linalg.norm(b, axis=2), np.finfo(np.float32).tiny)
    off = np.linalg.norm(a - b, axis=2)
    if op == "attend_fp8":
        off = np.maximum(off - too_small(p, inputs), 0)
    off = off / size / (1 + (ref.steepness_fp8 if op == "attend_fp8" else ref.steepness)(p, inputs))
    return {"long" if p["n"] >= LONG else "y": float(np.where(np.isfinite(off), off, np.inf).max())}


def too_small(p, t):
    """[token][head]: what the values a token sees add up to in size, times 2^-126."""
    size = np.nan_to_num(np.linalg.norm(ref.stored(t, "v", FP8, slice(0, p["n"]), slice(None)), axis=2))
    upto = np.concatenate([np.zeros((1, p["kv_heads"])), np.cumsum(size, axis=0)])
    last = p["n"] - p["m"] + np.arange(p["m"])
    seen = upto[last + 1] - upto[[ref.first_seen(i, p["window"]) for i in last]]
    return np.repeat(seen, p["heads"] // p["kv_heads"], axis=1) * 2.0**-126


E4M3 = ref.e4m3(np.arange(127, dtype=np.uint8))  # the numbers from 0 to 448


def stored(x, type):
    """float32 x [positions][kv_heads][dim] as a cache holds it: a list of arrays, two for Q8_0 and FP8."""
    if type == Q8_0:  # as kv-cache-quant's encode does with bits = 8, rot = 0
        b = x.reshape(*x.shape[:2], -1, 32)
        d = np.abs(b).max(axis=-1, keepdims=True).astype(np.float64) / 127
        y = np.divide(b, d, out=np.zeros(b.shape), where=d >= 2.0**-126)
        return [np.copysign(np.floor(np.abs(y) + 0.5), y).astype(np.int8).view(np.uint8).reshape(x.shape),
                d[..., 0].astype(np.float16).view(np.uint16)]  # fmt: skip
    if type == FP8:  # as SPEC.md says a writer does
        scale = (abs(x).max(axis=-1, keepdims=True).astype(np.float64) / 448).astype(np.float32).astype(np.float64)
        y = np.divide(x, scale, out=np.zeros(x.shape), where=scale > 0)
        size = np.minimum(abs(y), 448)
        code = np.searchsorted(E4M3, size)  # the first number that is not smaller; 0x7e, 448, is the last
        below = np.maximum(code - 1, 0)
        off = (E4M3[code] - size) - (size - E4M3[below])
        code = np.where((off > 0) | ((off == 0) & (code & 1 == 1)), below, code)  # the nearer one, halves to even
        return [(code | np.where(np.signbit(y), 128, 0)).astype(np.uint8), scale[..., 0].astype(np.float32)]
    if type == F16:
        return [x.astype(np.float16).view(np.uint16)]
    if type == BF16:
        u = x.view(np.uint32)
        return [((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)]
    return [x]


def store(t, name, x, type, hidden):
    """float32 x [cap][kv_heads][dim] -> the tensors of a cache. Positions `hidden` hold NaN."""
    names = [name + "_codes", name + "_scales"] if type in (Q8_0, FP8) else [name]
    for i in range(0, len(x), 1024):  # not at once: long caches would need many times their size
        for key, part in zip(names, stored(x[i : i + 1024], type)):
            if i == 0:
                t[key] = np.empty((len(x), *part.shape[1:]), part.dtype)
            t[key][i : i + 1024] = part
    t[names[-1]][hidden] = np.nan if type in (F32, FP8) else 0x7FFF
    if type == FP8:
        t[names[0]][hidden] = 0x7F  # NaN too


def tensors(op, p, rng):
    """Random inputs of one case. Their logits have about the standard deviation `spread`, and `trend`
    is added along the cache. A key channel with an offset of 30, as real keys have, moves all logits of
    a query together. The positions that no token sees hold NaN.

    attend_fp8 has a scale for each head of a position, which matters more than its codes. `uneven` spreads the sizes of the
    values of a head by a factor of 2^(uneven * N(0, 1)), those of the keys by 2 at most, and makes some all zeros. So a position
    with a tiny weight may bring the largest values. `level` multiplies keys and values by 10^level and divides the queries by it."""
    m, n, cap, heads, kvh, dim = (p[k] for k in ("m", "n", "cap", "heads", "kv_heads", "dim"))
    unit = p["spread"] / (abs(p["scale"]) * np.sqrt(dim))
    q = rng.standard_normal((m, heads, dim), np.float32) * np.float32(unit)
    k = rng.standard_normal((cap, kvh, dim), np.float32)
    v = rng.standard_normal((cap, kvh, dim), np.float32)
    v += rng.standard_normal((1, kvh, dim), np.float32)
    a, b, c = 0, dim // 2, dim - 1
    if dim >= 16:
        k[:, :, b] += 30
        v[:, :, b] *= 5
        v[:, :, c] *= 1e-6  # subnormal in float16
    else:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        v = abs(v)
    if n >= 8:  # keys that differ by almost nothing: near-ties, at the top for some query
        i = rng.integers(max(0, n - m - (p["window"] or n) + 1), n, (2, max(1, n // 16)))
        k[i[0]] = k[i[1]] * np.float32(1 + 2.0**-9)
    if p.get("huge"):  # channels of the query that meet only zeros: they must not take the digits of the others
        k[:, :, [5, 6, dim - 5]] = 0
        q[:, :, [5, 6, dim - 5]] = np.float32(unit * p["huge"]) * np.array([1, 0.03, -0.3], np.float32)
    if p["trend"]:
        q[:, :, a] = 1 / p["scale"]
        k[:, :, a] = (p["trend"] * (np.arange(cap) / n - 0.5))[:, None]
    if p.get("uneven"):
        for x, u in ((k, min(p["uneven"], 1)), (v, p["uneven"])):
            x *= np.exp2(u * rng.standard_normal((cap, kvh, 1), np.float32))
            x[rng.random((cap, kvh)) < 1 / 16] = 0
    if p.get("level"):
        ten = np.float32(10.0 ** p["level"])
        q, k, v = q / ten, k * ten, v * ten
    t = {"q": q}
    hidden = np.ones(cap, bool)
    hidden[max(0, n - m - p["window"] + 1) if p["window"] else 0 : n] = False
    store(t, "k", k, p.get("k_type", FP8), hidden)
    store(t, "v", v, p.get("v_type", FP8), hidden)
    return t


def case(m, n, heads=4, kv=2, dim=64, k=F16, v=None, window=0, spread=1.0, trend=0.0, scale=None, cap=None):
    return "attend", {"m": m, "n": n, "cap": cap or n + 3, "heads": heads, "kv_heads": kv, "dim": dim, "window": window,
                      "scale": scale or dim**-0.5, "k_type": k, "v_type": k if v is None else v,
                      "spread": spread, "trend": trend}  # fmt: skip


def fp8(*sizes, uneven=0, level=0, **more):
    _, p = case(*sizes, **more)
    del p["k_type"], p["v_type"]
    return "attend_fp8", {**p, "uneven": uneven, "level": level}


TYPES = (F32, F16, BF16, Q8_0)
BATCHES = (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257)
TESTS = (
    [case(m, n, k=t) for t in TYPES for m, n in ((1, 1), (2, 2), (3, 7), (1, 63), (1, 65), (5, 300), (17, 130), (64, 64), (100, 1000))]
    # keys and values of different types
    + [case(m, n, k=k, v=v) for k in TYPES for v in TYPES if k != v for m, n in ((1, 700), (40, 200))]
    # channels of a head
    + [case(m, n, dim=d, k=t) for d in (1, 8, 16, 20, 33, 48, 80) for t in (F32, F16, BF16) for m, n in ((1, 100), (33, 200))]
    + [case(m, n, dim=d, k=t) for d in (32, 96, 128, 160, 192, 224, 256) for t in TYPES for m, n in ((1, 100), (3, 1100), (33, 200))]
    # heads
    + [case(m, 333, h, kv, 32, t) for h, kv in ((1, 1), (3, 1), (8, 1), (13, 1), (24, 2), (16, 16), (32, 32), (20, 4), (48, 8), (14, 2))
       for t in (F16, Q8_0) for m in (1, 3, 21)]
    # every way to split a batch, and tokens whose own position is anywhere in a tile
    + [case(m, 400, 8, 2, 128, F16) for m in BATCHES] + [case(m, m + 90, 3, 1, 96, t) for t in (BF16, Q8_0) for m in BATCHES]
    # windows that start anywhere, within the batch and before it
    + [case(m, 300, 6, 2, 64, t, window=w) for t in TYPES for w in (1, 2, 63, 64, 65, 100, 299, 300, 500) for m in (1, 5, 90, 300)]
    # flat weights, nearly one-hot weights with near-ties, logits that rise or fall along the cache
    + [case(m, n, 4, 2, 128, t, spread=s, trend=r) for t in TYPES for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200), (0.01, 5))
       for m, n in ((1, 5000), (70, 3000))]
    + [case(m, 500, scale=s, k=t) for s in (1.0, 0.02) for t in (F16, Q8_0) for m in (1, 50)]
    # long caches
    + [case(1, 131072, 2, 1, 64, t, spread=s) for t in TYPES for s in (0.01, 1)] + [case(48, 20000, 3, 1, 64, t, spread=0.01) for t in TYPES]
    + [case(1, 131072, 1, 1, 64, F16, window=100001)]
    # sizes of real models
    + [case(m, n, 32, 8, 128, t) for t in (F16, Q8_0) for m, n in ((1, 8192), (512, 512))]
    + [case(256, 2048, 16, 4, 128, t) for t in (F16, Q8_0)]
    + [case(m, 3000, 8, 4, 256, BF16, window=1024, cap=3000) for m in (1, 100)]
)  # fmt: skip
TESTS += [("attend", {**case(m, 300, 8, 2, d, t)[1], "huge": 1e5}) for d in (64, 128, 256) for t in TYPES for m in (1, 3, 40)]
TESTS += (
    [fp8(m, n) for m, n in ((1, 1), (2, 2), (3, 7), (1, 63), (1, 65), (5, 300), (17, 130), (64, 64), (100, 1000))]
    + [fp8(m, n, dim=d) for d in (1, 8, 20, 33, 48, 80) for m, n in ((1, 100), (33, 200))]
    + [fp8(m, n, dim=d) for d in (32, 96, 128, 160, 192, 224, 256) for m, n in ((1, 100), (3, 1100), (33, 200))]
    + [fp8(m, 333, h, kv, 128) for h, kv in ((1, 1), (3, 1), (13, 1), (24, 2), (16, 16), (20, 4), (48, 8), (14, 2)) for m in (1, 3, 21)]
    + [fp8(m, 400, 8, 2, 128) for m in BATCHES] + [fp8(m, m + 90, 3, 1, 256) for m in BATCHES]
    + [fp8(m, 300, 6, 2, 64, window=w) for w in (1, 2, 63, 64, 65, 100, 299, 300, 500) for m in (1, 5, 90, 300)]
    + [fp8(m, 700, 6, 2, 256, window=w) for w in (1, 65, 100, 500) for m in (5, 300)]
    + [fp8(m, n, 4, 2, d, spread=s, trend=r) for d in (128, 256) for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200), (0.01, 5))
       for m, n in ((1, 5000), (70, 3000))]
    + [fp8(m, 500, scale=s) for s in (1.0, 0.02) for m in (1, 50)]
    # what the scales do: from nearly alike to a factor of thousands, and numbers that float16 cannot hold
    + [fp8(m, 1500, 4, 2, d, uneven=u, spread=s, trend=r) for d in (64, 128, 256) for u, s, r in ((0.3, 1, 0), (1, 5, 0), (4, 0.01, 0), (4, 5, 0), (4, 1, 30), (4, 1, -30))
       for m in (1, 6, 70)]
    + [fp8(m, 900, 4, 2, d, level=e, uneven=1) for d in (64, 128, 256) for e in (-12, -3, 3, 12) for m in (1, 70)]
    + [fp8(1, 131072, 2, 1, 64, spread=s) for s in (0.01, 1)] + [fp8(48, 20000, 3, 1, d, spread=0.01, uneven=u) for d, u in ((64, 0), (128, 0), (256, 1))]
    + [fp8(m, n, 32, 8, 128) for m, n in ((1, 8192), (512, 512))] + [fp8(256, 2048, 16, 4, 128), fp8(100, 3000, 8, 4, 256, window=1024, cap=3000)]
)  # fmt: skip

# Llama 3 8B's heads: a token after a short, a long and a very long text; a few tokens; a batch in a text
# and at its beginning. Then Qwen3.8-Flash-Next's, 12 to a head of the cache. The float64 reference takes far longer
# than the kernels, which limits the sizes.
BENCH = [case(m, n, 32, 8, 128, t) for m, n, types in (
    (1, 1024, (F16,)), (1, 16384, (F32, F16, BF16, Q8_0)), (1, 131072, (F16, Q8_0)),
    (16, 4096, (F16,)), (64, 2048, (F32, F16, BF16, Q8_0)), (256, 2048, (F16, Q8_0)), (512, 512, (F16,)),
) for t in types] + [case(m, 2048, 24, 2, 256, t) for t in (F16, Q8_0) for m in (1, 8)]  # fmt: skip
# The same sizes in FP8, to be compared with float16 and Q8_0.
BENCH += [fp8(m, n, 32, 8, 128) for m, n in ((1, 1024), (1, 16384), (1, 131072), (16, 4096), (64, 2048), (256, 2048), (512, 512))]
BENCH += [fp8(m, 2048, 24, 2, 256) for m in (1, 8)]
