# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of attention with a relative-position bias, a sink and a gate."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("relative_attention_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
U = 2.0**-24  # float32 unit roundoff

BOUNDS = {
    "attend": {"y": 1.5e-6, "long": 3e-6},
    "prepare": {"q": 6e-7, "r": 6e-7, "gate": 6e-7, "k": 6e-7, "v": 6e-7, "codes": 0.0, "kept": 0.0},
}
SLACK = 16 * U  # `prepare`: relative error of a float32 number before it is rounded to a cache type
BENCH_PARAMS = ("m", "n", "heads", "kv_heads", "dim", "window", "k_type", "v_type")

LONG = 10000  # positions a token sees


# ---- errors

def attend_errors(p, t, got):
    """One head of one token at a time, |got - want| / (size * (1 + a)). `a` is how large the terms are that its logits are sums of
    (steepness): float32 rounds a logit in proportion to it, and the exponential makes that a relative error of a weight. `size` is
    |want|, or, where the sink leaves the values less than 2^-20, 2^-20 of what they would be without it."""
    y = np.asarray(got["y"], np.float64)
    worst = 0.0
    for tokens, h, v, s, size in ref.heads(p, t):
        sink = t["sink"][tokens, h].astype(np.float64)
        w, w_sink = ref.softmax(s, sink)
        alone, _ = ref.softmax(s, np.full(len(tokens), -np.inf))
        gate = t["gate"][tokens, h]
        a = ((alone + w) * size).sum(axis=1) + w_sink * np.abs(np.where(np.isfinite(sink), sink, 0.0))
        most = np.linalg.norm((alone @ v) * gate, axis=1) * np.maximum(1 - w_sink, 2.0**-20)
        off = np.linalg.norm(y[tokens, h] - (w @ v) * gate, axis=1) / np.maximum(most, np.finfo(np.float32).tiny) / (1 + a)
        worst = max(worst, float(np.where(np.isfinite(off), off, np.inf).max()))
    seen = min(p["n"], p["window"] or p["n"])
    return {"long" if seen >= LONG else "y": worst}


def vectors_error(got, want):
    """The relative L2 error of the worst vector (last axis)."""
    off = np.linalg.norm(np.asarray(got, np.float64) - want, axis=-1)
    off = np.where(off == 0, 0.0, off / np.maximum(np.linalg.norm(want, axis=-1), np.finfo(np.float32).tiny))
    return float(np.where(np.isfinite(off), off, np.inf).max())


def prepare_errors(p, t, got, want):
    out = {name: vectors_error(got[name], want[name]) for name in ("q", "r", "gate")}
    rows = np.arange(p["n"] - p["m"], p["n"]) % p["cap"]
    others = np.setdiff1d(np.arange(p["cap"]), rows)
    wrong, changed = 0, 0
    for name, type, exact in zip("kv", (p["k_type"], p["v_type"]), ref.exact_rows(p, t)):
        for key in ref.names(name, type):
            before = np.asarray(t[key], np.float32 if type == F32 else t[key].dtype)
            changed += int((got[key][others].tobytes()) != before[others].tobytes())
        if type == F32:
            out[name] = vectors_error(got[name][rows], exact)
        elif type == Q8_0:
            wrong = max(wrong, q8_wrong(exact, got[name + "_codes"][rows], got[name + "_scales"][rows]))
        else:  # the number must be what some number within SLACK of the exact one is rounded to
            low, high = [values(ref.encoded(exact * (1 + s), type)[0], type) for s in (-SLACK, SLACK)]
            x = values(got[name][rows], type)
            wrong = max(wrong, float(1 - ((x >= np.minimum(low, high)) & (x <= np.maximum(low, high))).mean()))
    return {**out, "codes": wrong, "kept": float(changed)}


def values(bits, type):
    if type == F16:
        return bits.view(np.float16).astype(np.float64)
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def q8_wrong(exact, codes, scales):
    """The fraction of codes and scales that no rounding of float32 explains, as in kv-cache-quant."""
    y = exact.reshape(-1, 32)
    d = np.abs(y).max(axis=1, keepdims=True) / 127
    v = np.divide(y, d, out=np.zeros_like(y), where=d >= 2.0**-126)
    slack = np.abs(v) * 2 * SLACK
    low, high = [np.copysign(np.floor(np.abs(v) + s + 0.5), v) for s in (-slack, slack)]
    q = codes.reshape(-1, 32).view(np.int8).astype(np.float64)
    ok = (np.abs(q) >= np.abs(low)) & (np.abs(q) <= np.minimum(127, np.abs(high))) & (q * v >= 0)
    low, high = [(d * (1 + s)).astype(np.float16) for s in (-SLACK, SLACK)]
    scale = scales.reshape(-1, 1).view(np.float16)
    return max(float(1 - ok.mean()), float(1 - ((scale >= low) & (scale <= high)).mean()))


def errors(op, p, inputs, got, want):
    return attend_errors(p, inputs, got) if op == "attend" else prepare_errors(p, inputs, got, want)


# ---- inputs

def store(t, name, x, type, rows, cap):
    """float32 x [positions][kv_heads][dim] into rows `rows` of a cache. The other rows hold NaN."""
    for i in range(0, max(1, len(x)), 1024):  # not at once: long caches would need many times their size
        for key, part in zip(ref.names(name, type), ref.encoded(x[i : i + 1024].astype(np.float64), type)):
            if i == 0:
                t[key] = np.full((cap, *part.shape[1:]), np.nan if type == F32 else 0x7FFF if part.dtype == np.uint16 else 0x81, part.dtype)
            t[key][rows[i : i + 1024]] = part


def attend_tensors(p, rng):
    """The logits have about the standard deviation `spread` from keys and queries and `bias` from the table; `trend` is added along
    the positions. A key channel with an offset of 30, as real keys have, moves all logits of a query together."""
    m, n, heads, kvh, dim, rel, extent = (p[k] for k in ("m", "n", "heads", "kv_heads", "dim", "rel", "extent"))
    unit = p["spread"] / (abs(p["scale"]) * np.sqrt(dim))
    j = np.arange(ref.first_seen(n - m, p["window"]), n)  # the positions that some token sees
    q = rng.standard_normal((m, heads, dim), np.float32) * np.float32(unit)
    k = rng.standard_normal((len(j), kvh, dim), np.float32)
    v = rng.standard_normal((len(j), kvh, dim), np.float32)
    v += rng.standard_normal((1, kvh, dim), np.float32)
    if dim >= 16:
        k[:, :, dim // 2] += 30
        v[:, :, dim // 2] *= 5
        v[:, :, dim - 1] *= 1e-6  # subnormal in float16
    else:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        v = abs(v)
    if len(j) >= 8:  # keys that differ by almost nothing: near-ties, at the top for some query
        i = rng.integers(0, len(j), (2, max(1, len(j) // 16)))
        k[i[0]] = k[i[1]] * np.float32(1 + 2.0**-9)
    if p["trend"]:
        q[:, :, 0] = 1 / p["scale"]
        k[:, :, 0] = (p["trend"] * (j / n - 0.5))[:, None]
    # The bias is largest nearby, and does not fade to nothing at the end of the table.
    table = rng.standard_normal((rel, extent), np.float32) * (0.5 + 2 / (1 + np.arange(extent) / 8)).astype(np.float32)
    r = rng.standard_normal((m, heads, rel), np.float32) * np.float32(p["bias"] / np.sqrt(rel))
    t = {"q": q, "r": r, "table": table}
    store(t, "k", k, p["k_type"], j % p["cap"], p["cap"])
    store(t, "v", v, p["v_type"], j % p["cap"], p["cap"])
    # Sinks: none, far below the largest logit, near it, above it, and so far above that next to nothing is left; or any number.
    sink = np.zeros((m, heads), np.float32)
    for tokens, h, _, s, _ in ref.heads(p, t):
        kind = (tokens + h) % 6
        away = np.select([kind == 0, kind == 1, kind == 2, kind == 3, kind == 4], [-np.inf, -25.0, 0.5, 4.0, 40.0], 0.0)
        sink[tokens, h] = np.where(kind == 5, rng.standard_normal(len(tokens)), s.max(axis=1) + away)
    t["sink"] = sink
    t["gate"] = (1 / (1 + np.exp(-3 * rng.standard_normal((m, heads, dim))))).astype(np.float32)
    return t


def lengths(x, most, rng):
    """Vectors x [...][dim] made shorter than `most`, as long, a little longer, or much longer; and one of zeros."""
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    kind = rng.integers(0, 5, size.shape)
    want = np.choose(kind, [0.3, 1.0, 1 + 1e-6, 1.7, 60.0]) * most
    x = x / size * want
    x.reshape(-1, x.shape[-1])[len(x) // 2] = 0
    return x


def prepare_tensors(p, rng):
    m, heads, kvh, dim, rel, cap = (p[k] for k in ("m", "heads", "kv_heads", "dim", "rel", "cap"))

    def vectors(*shape):  # a few channels are large in every vector
        x = rng.standard_normal(shape)
        x[..., rng.integers(0, shape[-1])] *= 12
        return x

    q_scale, r_scale = (np.exp(rng.normal(0, 0.5, (heads, d))) for d in (dim, rel))
    most_q = p["qk_max"] if np.isfinite(p["qk_max"]) else 20.0
    t = {
        "q": lengths(vectors(m, heads, dim), most_q, rng) / q_scale,
        "r": lengths(vectors(m, heads, rel), p["rel_max"], rng) / r_scale,
        "gate": 4 * rng.standard_normal((m, heads, dim)) + rng.choice([0, 0, 0, -30, 30], (m, heads, 1)),
        "q_scale": q_scale,
        "r_scale": r_scale,
        "k_new": lengths(vectors(m, kvh, dim), most_q, rng),
        "v_new": lengths(vectors(m, kvh, dim), np.sqrt(dim), rng),
    }
    t = {k: x.astype(np.float32) for k, x in t.items()}
    for name, type in (("k", p["k_type"]), ("v", p["v_type"])):  # what is in the cache before
        for key, part in zip(ref.names(name, type), ref.encoded(rng.standard_normal((cap, kvh, dim)), type)):
            t[key] = part
    return t


def tensors(op, p, rng):
    """Random inputs of one case."""
    return attend_tensors(p, rng) if op == "attend" else prepare_tensors(p, rng)


# ---- the cases

def attend(m, n, heads=6, kv=2, dim=128, k=F16, v=None, window=0, spread=1.0, bias=1.0, trend=0.0, scale=None, cap=None, rel=16, extent=1024):
    return "attend", {"m": m, "n": n, "cap": cap or n + 3, "heads": heads, "kv_heads": kv, "dim": dim, "rel": rel, "extent": extent,
                      "window": window, "scale": scale or dim**-0.5, "k_type": k, "v_type": k if v is None else v,
                      "spread": spread, "bias": bias, "trend": trend}  # fmt: skip


def ring(m, n, window, **other):
    """A cache with just the rows that a batch and its window need."""
    return attend(m, n, window=window, cap=window + m - 1, **other)


def prepare(m, n, heads=6, kv=2, dim=128, k=F16, v=None, cap=None, rel=16, floor=8192.0, alpha=0.1, qk_max=None):
    return "prepare", {"m": m, "n": n, "cap": cap or n + 3, "heads": heads, "kv_heads": kv, "dim": dim, "rel": rel,
                       "k_type": k, "v_type": k if v is None else v, "qk_max": 2 * dim**0.5 if qk_max is None else qk_max,
                       "rel_max": 2 * rel**0.5, "norm_eps": 1e-6, "log_floor": floor, "log_alpha": alpha}  # fmt: skip


TYPES = (F32, F16, BF16, Q8_0)
BATCHES = (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 66, 79, 80, 81, 129)
TESTS = (
    [attend(m, n, k=t) for t in TYPES for m, n in ((1, 1), (2, 2), (3, 7), (1, 31), (1, 32), (1, 33), (1, 65), (1, 129), (5, 300), (17, 130), (64, 64), (65, 65), (100, 1000))]
    # keys and values of different types
    + [attend(m, n, k=k, v=v) for k in TYPES for v in TYPES if k != v for m, n in ((1, 700), (70, 200))]
    # the table: shorter than the text, as long, longer; and other sizes of the relative input
    + [attend(m, 400, extent=e, bias=3.0) for e in (1, 2, 33, 399, 400, 401) for m in (1, 6, 100)]
    + [attend(m, 300, rel=r, extent=200, bias=3.0) for r in (1, 4, 7, 8, 12, 24, 32) for m in (1, 80)]
    # channels of a head
    + [attend(m, n, dim=d, k=t) for d in (1, 8, 16, 20, 48) for t in (F32, F16, BF16) for m, n in ((1, 100), (70, 200))]
    + [attend(m, n, dim=d, k=t) for d in (32, 64, 96, 192, 256) for t in TYPES for m, n in ((1, 300), (3, 1100), (70, 200))]
    # heads
    + [attend(m, 333, h, kv, 64, t) for h, kv in ((1, 1), (3, 1), (8, 1), (13, 1), (24, 2), (16, 16), (20, 4), (48, 8), (14, 2), (15, 5))
       for t in (F16, Q8_0) for m in (1, 3, 70)]
    # every way to split a batch, and tokens whose own position is anywhere in a tile
    + [attend(m, m + 270, 6, 2, 128, F16) for m in BATCHES] + [attend(m, m + 90, 3, 1, 64, t) for t in (BF16, Q8_0) for m in BATCHES]
    # windows that start anywhere, within the batch and before it, in a cache that holds every position and in the smallest ring
    + [attend(m, 300, 6, 2, 64, t, window=w) for t in TYPES for w in (1, 2, 63, 64, 65, 100, 299, 300, 500) for m in (1, 5, 90, 300)]
    + [ring(m, n, w, heads=6, kv=2, dim=64, k=t, extent=e) for t in TYPES for w, e in ((1, 9), (31, 64), (100, 40), (256, 256)) for m, n in ((1, 700), (5, 256), (90, 701))]
    + [ring(1, 5000, 1024, k=t, bias=3.0) for t in (F16, Q8_0)] + [ring(200, 5000, 1024, k=t, bias=3.0) for t in (F16, Q8_0)]
    # flat weights, nearly one-hot weights with near-ties, logits that rise or fall along the text, a bias that decides alone
    + [attend(m, n, 3, 1, 128, t, spread=s, bias=b, trend=r) for t in TYPES
       for s, b, r in ((0.01, 0.01, 0), (40, 1, 0), (1, 1, 200), (1, 1, -200), (0.01, 0.01, 5), (0.01, 40, 0)) for m, n in ((1, 5000), (70, 3000))]
    + [attend(m, 500, scale=s, k=t) for s in (1.0, 0.02) for t in (F16, Q8_0) for m in (1, 70)]
    # long texts
    + [attend(1, 131072, 2, 1, 128, t, spread=s, bias=s) for t in (F16, Q8_0) for s in (0.01, 1)] + [attend(66, 20000, 3, 1, 128, t, spread=0.01, bias=0.01) for t in (F32, F16)]
    + [attend(1, 60000, 1, 1, 128, F16, window=50001)]
    # sizes of real models
    + [attend(m, n, 24, 8, 128, t) for t in (F16, Q8_0) for m, n in ((1, 8192), (9, 8192), (512, 512))]
    + [attend(16, 9000, 24, 8, 128, F16, window=1024, cap=1040)]

    + [prepare(m, m + n, k=t) for t in TYPES for m, n in ((1, 0), (1, 500), (2, 1), (16, 100), (17, 0), (33, 64), (130, 9))]
    + [prepare(m, m + 20, k=k, v=v) for k in TYPES for v in TYPES if k != v for m in (1, 40)]
    + [prepare(m, m + 20, dim=d, k=t) for d in (1, 8, 20, 48) for t in (F32, F16, BF16) for m in (1, 9)]
    + [prepare(m, m + 20, dim=d, k=t) for d in (32, 64, 96, 192, 256) for t in TYPES for m in (1, 9)]
    + [prepare(m, m + 20, h, kv, 64, t) for h, kv in ((1, 1), (3, 1), (13, 1), (16, 16), (24, 8), (20, 4), (15, 5)) for t in (F16, Q8_0) for m in (1, 9)]
    + [prepare(m, m + 20, rel=r) for r in (1, 4, 7, 8, 12, 24, 32) for m in (1, 9)]
    # a ring that the batch runs around; positions about and beyond the start of the logarithm; no logarithm; no clip of keys and queries
    + [prepare(m, n, cap=c, k=t) for t in TYPES for m, n, c in ((1, 65, 64), (40, 100, 64), (64, 1000, 64))]
    + [prepare(40, n, cap=100) for n in (8191, 8192, 8193, 8220, 100000, 1000000)] + [prepare(40, 60, floor=30.0, alpha=0.7), prepare(9, 9000, cap=50, alpha=0.0)]
    + [prepare(9, 20, qk_max=np.inf)]
    + [prepare(m, 512, 24, 8, 128, t) for t in (F16, Q8_0) for m in (1, 512)]
)  # fmt: skip

# Inkling 2 Mini's heads, 24 on 8: one token in a window layer and in the others after a short, a long and a very long text; a few
# tokens; a batch in a text and at its beginning. The last two have 15 heads on 5, whose rows are no power of two.
BENCH = (
    [attend(1, 5000, 24, 8, 128, t, window=1024, cap=1088) for t in (F16, Q8_0)]
    + [attend(1, n, 24, 8, 128, t) for n, types in ((1024, (F16,)), (16384, (F32, F16, BF16, Q8_0)), (131072, (F16,))) for t in types]
    + [attend(16, 4096, 24, 8, 128, F16), attend(64, 2048, 24, 8, 128, F16)]
    + [attend(256, 5000, 24, 8, 128, t, window=1024, cap=1280) for t in (F16, Q8_0)]
    + [attend(256, 2048, 24, 8, 128, t) for t in (F32, F16, BF16, Q8_0)] + [attend(512, 512, 24, 8, 128, F16)]
    + [attend(1, 16384, 15, 5, 128, F16), attend(256, 2048, 15, 5, 128, F16)]
    + [prepare(m, 1024, 24, 8, 128, t) for m in (1, 16, 512) for t in (F16, Q8_0)] + [prepare(m, 1024, 15, 5, 128, F16) for m in (1, 512)]
)  # fmt: skip
