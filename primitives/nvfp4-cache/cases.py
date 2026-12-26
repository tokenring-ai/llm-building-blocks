# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the key/value cache in NVFP4."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("nvfp4_cache_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

BOUNDS = {
    "encode": {"rows": 0.0},
    "decode": {"x": 0.0},
    "attend": {"y": 1.5e-6, "long": 3e-6},
}
BENCH_PARAMS = ("m", "n", "k", "heads", "kv_heads", "dim")  # the parameters that tell benchmark cases apart

LONG = 10000
U = 2.0**-24  # float32 unit roundoff
TINY = np.finfo(np.float32).tiny


# ---- errors ----


def errors(op, p, inputs, got, want):
    if op == "encode":
        return {"rows": encode_errors(inputs["x"].astype(np.float64), got["rows"])}
    if op == "decode":
        return {"x": 0.0 if np.array_equal(got["x"], want["x"]) else float("inf")}
    g, w = got["y"].astype(np.float64), want["y"]
    if not np.isfinite(g).all():
        return {"long" if p["k"] >= LONG else "y": float("inf")}
    steep = np.zeros((p["m"], p["heads"]))
    for i, h, q, k, _ in ref.groups(p, {**inputs, "q": inputs["q"].astype(np.float64)}):
        s = p["scale"] * (q @ k.T)
        weight = np.exp(s - s.max(axis=1, keepdims=True))
        steep[i, h] = abs(p["scale"]) * (weight * (abs(q) @ abs(k).T)).sum(axis=1) / weight.sum(axis=1)
    off = np.linalg.norm(g - w, axis=2) / np.maximum(np.linalg.norm(w, axis=2), TINY) / (1 + steep)
    return {"long" if p["k"] >= LONG else "y": float(off.max())}


def encode_errors(x, rows):
    """The fraction of scales and codes that float32 arithmetic cannot give, in the worst position. A quotient so near the
    middle between two numbers that two float32 roundings can carry it across may go either way. A code is judged by
    the scale that was written."""
    dim = x.shape[-1]
    pairs, scale = rows[..., : dim // 2], rows[..., dim // 2 :]
    codes = np.stack([pairs & 15, pairs >> 4], axis=-1).reshape(x.shape)
    b = x.reshape(*x.shape[:2], -1, ref.BLOCK)
    top = np.abs(b).max(axis=-1) / 6
    wrong = (scale < ref.nearest(top * (1 - 3 * U), ref.E4M3)) | (scale > ref.nearest(top * (1 + 3 * U), ref.E4M3))
    d = ref.E4M3[np.minimum(scale, 126)][..., None]
    y = np.divide(np.abs(b), d, out=np.zeros(b.shape), where=d > 0)
    slack = np.where(np.frexp(d)[0] == 0.5, 0, 3 * U)  # nothing rounds in a division by a power of two
    low, high = ref.nearest(y * (1 - slack), ref.E2M1), ref.nearest(y * (1 + slack), ref.E2M1)
    size, minus = (codes & 7).reshape(b.shape), (codes >> 3).reshape(b.shape)
    bad = (size < low) | (size > high) | (minus != (b < 0)) & (size > 0)  # a zero may have either sign
    return float(np.concatenate([wrong.reshape(len(x), -1), bad.reshape(len(x), -1)], axis=1).mean(axis=1).max())


# ---- inputs ----

GAUSSIAN, OUTLIERS, TIES, RANGE, EDGES = range(5)  # the parameter `data`


def heads_of(p, rng):
    """Keys or values [m][heads][dim] to encode."""
    shape, data = (p["m"], p["heads"], p["dim"]), p["data"]
    x = rng.normal(0, 1, shape)
    if data == OUTLIERS:  # a few channels far larger than the rest, as real keys have
        x[..., p["dim"] // 7 :: 48] *= 30
    if data == RANGE:  # blocks of every size, below the smallest scale and above the largest among them
        x *= np.exp2(rng.uniform(-14, 14, (*shape[:2], p["dim"] // 16))).repeat(16, axis=-1)
    if data in (TIES, EDGES):  # numbers in the middle between two codes, for scales that are powers of two and others
        d = ref.E4M3[rng.integers(1, 127, (*shape[:2], p["dim"] // 16))].repeat(16, axis=-1)
        if data == TIES:
            d = np.exp2(np.floor(np.log2(d)))
        middle = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6])
        x = d * rng.choice(middle, shape) * rng.choice([-1, 1], shape)
        x[..., ::16] = 6 * d[..., ::16]
    if data == EDGES:
        b = x.reshape(-1, 16)
        special = [np.zeros(16), np.full(16, -0.0), np.full(16, -6 / 1024), np.full(16, 6.01 / 1024), np.full(16, 6 * 448.0),
                   np.full(16, -3e38), np.full(16, 1e-42), np.where(np.arange(16) == 11, -7.0, -1e-30),
                   np.where(np.arange(16) == 15, 5.0, -0.0), np.full(16, 6 * 1.5 / 512), np.full(16, 6 * 7.5 / 512)]  # fmt: skip
        for i, row in enumerate(special):
            if i < len(b):
                b[(i * 7) % len(b)] = row
        x = b.reshape(shape)
    return x.astype(np.float32)


def rows_of(x):
    return np.concatenate([ref.encode({}, {"x": x[i : i + 1024].astype(np.float64)})["rows"] for i in range(0, len(x), 1024)])


def lists(p, rng):
    """[m][k]: ascending positions, then -1. The tokens are the last m of n. run = 0: every position up to the token's own.
    Otherwise runs of `run` neighbours, as Qwen's sparse attention chooses them; neighbouring tokens choose mostly the same, and
    about a fifth of the runs nobody chooses."""
    m, n, k, run = p["m"], p["n"], p["k"], p["run"]
    idx = np.full((m, k), -1, np.int32)
    if run == 0:
        for t in range(m):
            idx[t, : n - m + t + 1] = np.arange(n - m + t + 1)
        return idx
    order = rng.permutation(-(-n // run))
    if n > k:
        order = order[: max(1, len(order) - len(order) // 5)]
    favour = rng.random(len(order) + len(order) // 4 + 2)
    for t in range(m):
        seen = n - m + t + 1
        may = order[order * run < seen]
        best = may[np.argsort(favour[may % len(favour)] + 0.05 * rng.random(len(may)))]
        places = (best[: k // run + 1, None] * run + np.arange(run)).reshape(-1)
        places = places[places < seen][:k]
        if p["short"]:  # lists of every length, an empty one and one of a single position among them
            count = len(places)
            places = places[: (0, 1, max(1, count - 1), int(rng.integers(0, count + 1)))[(t + p["short"]) % 4]]
        idx[t, : len(places)] = np.sort(places)
    return idx


def tensors(op, p, rng):
    if op == "encode":
        return {"x": heads_of(p, rng)}
    if op == "decode":  # every pair of codes, and every scale but the one that is no number
        rows = rng.integers(0, 256, (p["m"], p["heads"], 9 * p["dim"] // 16), np.uint8)
        rows[..., p["dim"] // 2 :] = rng.integers(0, 127, (p["m"], p["heads"], p["dim"] // 16))
        return {"rows": rows}
    # Logits with about the standard deviation `spread`; `trend` is added along the text. A key channel with an
    # offset of 30, as real keys have, moves all logits of a query together.
    m, n, cap, heads, kvh, dim = (p[k] for k in ("m", "n", "cap", "heads", "kv_heads", "dim"))
    unit = p["spread"] / (abs(p["scale"]) * np.sqrt(dim))
    q = rng.standard_normal((m, heads, dim), np.float32) * np.float32(unit)
    k = rng.standard_normal((cap, kvh, dim), np.float32)
    v = rng.standard_normal((cap, kvh, dim), np.float32)
    v += rng.standard_normal((1, kvh, dim), np.float32)
    k[:, :, dim // 2] += 30
    v[:, :, dim // 2] *= 5
    v[:, :, dim - 16 :] *= 1e-2  # the smallest scales
    if p["uneven"]:  # queries with channels of very different sizes, the large ones where keys are small
        q[:, :, 3::16] *= 100
        k[:, :, 3::16] *= 0.01
    if p["trend"]:
        q[:, :, 0] = 1 / p["scale"]
        k[:, :, 0] = (p["trend"] * (np.arange(cap) / n - 0.5))[:, None]
    idx = lists(p, rng)
    hidden = np.ones(cap, bool)
    hidden[idx[idx >= 0]] = False
    t = {"q": q, "idx": idx, "k": rows_of(k), "v": rows_of(v)}
    for name in "kv":  # positions on no list hold large numbers, and scales that are none
        t[name][hidden] = 0x77
        t[name][hidden, :, dim // 2 :: 2] = 0x7F
    return t


# ---- cases ----


def store(op, m, heads, dim, data=GAUSSIAN):
    return op, {"m": m, "heads": heads, "dim": dim, **({"data": data} if op == "encode" else {})}


def read(m, n, k, heads=4, kv=2, dim=64, run=4, short=0, spread=1.0, trend=0.0, scale=None, cap=None, uneven=0):
    return "attend", {"m": m, "n": n, "cap": cap or n + 3, "heads": heads, "kv_heads": kv, "dim": dim, "k": k, "scale": scale or dim**-0.5,
                      "run": run, "short": short, "spread": spread, "trend": trend, "uneven": uneven}  # fmt: skip


def dense(m, n, heads=4, kv=2, dim=64, **p):
    return read(m, n, n, heads, kv, dim, run=0, **p)


DIMS = (16, 32, 48, 64, 80, 96, 128, 160, 192, 256)
# lists around every size at which a kernel changes its way: a tile, a chunk, a block of threads
LENGTHS = (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000)
SMALL = ((1, 1, 1), (1, 7, 16), (3, 40, 5), (2, 300, 65), (17, 300, 100), (40, 40, 64), (9, 900, 259))  # m, n, k
BATCHES = (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65)
QWEN = {"heads": 24, "kv": 2, "dim": 256}  # Qwen3.8-Flash-Next
QWEN_35B = {"heads": 16, "kv": 2, "dim": 256}  # Qwen4-35B-A3B
LLAMA = {"heads": 32, "kv": 8, "dim": 128}  # Llama 3 8B

TESTS = (
    [store("encode", m, h, d, data) for d in DIMS for data in range(5) for m, h in ((1, 1), (5, 3))]
    + [store("encode", 300, 2, 256, data) for data in range(5)] + [store("encode", 1, 2, 256), store("encode", 2, 32, 128, OUTLIERS), store("encode", 3, 2, 512, RANGE)]
    + [store("decode", m, h, d) for d in (*DIMS, 512) for m, h in ((1, 1), (5, 3), (130, 2))]

    + [read(m, n, k, dim=d) for d in (64, 128, 256) for m, n, k in SMALL]
    + [read(m, 1200, k, 6, 2, d) for d in (64, 256) for k in LENGTHS for m in (1, 11)]
    + [read(m, 700, 300, dim=d) for d in DIMS for m in (1, 12, 70)]
    + [read(m, 300, 77, h, kv, d) for h, kv in ((1, 1), (2, 1), (3, 1), (5, 1), (7, 1), (9, 1), (12, 1), (13, 1), (16, 2), (24, 2), (16, 16), (20, 4), (17, 1), (48, 2), (64, 2))
       for d in (64, 256) for m in (1, 3, 40)]
    + [read(m, 500, 150, 8, 2, 128) for m in BATCHES]
    + [read(m, 500, 100, 8, 2, d, short=s) for d in (128, 256) for s, m in ((1, 1), (2, 1), (3, 1), (4, 1), (1, 30), (2, 70))]
    + [read(m, 500, 100, 4, 1, 128, run=r) for r in (1, 7, 16) for m in (1, 5, 40)]
    + [read(m, 5000, 2051, 8, 2, d, spread=s, trend=r) for d in (128, 256) for s, r in ((0.01, 0), (10, 0), (40, 0), (1, 200), (1, -200), (1, -20)) for m in (1, 5, 50)]
    + [read(m, 900, 200, 8, 2, d, uneven=1, spread=s) for d in (64, 256) for s in (0.01, 1, 20) for m in (1, 33)]
    + [read(m, 900, 200, 4, 2, 128, scale=s) for s in (1.0, 0.02) for m in (1, 33)]
    # every position up to the token's own
    + [dense(m, n, 8, 2, d) for d in (128, 256) for m, n in ((1, 1), (2, 2), (1, 63), (1, 64), (1, 65), (64, 64), (100, 1000))] + [dense(m, m + 90, 6, 1, 64) for m in BATCHES]
    # long lists
    + [read(m, 30000, k, 8, 2, 128) for m in (1, 2) for k in (6137, 9000)] + [dense(1, 131072, 2, 1, 64, spread=s) for s in (0.01, 1)] + [dense(20, 20000, 3, 1, 64, spread=0.01)]
    # sizes of real models
    + [read(m, 6000, 2051, **shape) for shape in (QWEN, QWEN_35B) for m in (1, 3, 40)] + [dense(m, n, **LLAMA) for m, n in ((1, 8192), (512, 512), (256, 2048))]
)  # fmt: skip

# Qwen's sizes, with positions chosen from a text; Llama 3 8B's with all of them, as in kv-attention's benchmark.
BENCH = (
    [store(op, m, h, d, *((OUTLIERS,) if op == "encode" else ())) for op in ("encode", "decode") for m, h, d in ((1, 2, 256), (512, 2, 256), (1, 8, 128), (512, 8, 128))]
    + [read(m, 32768, 2051, **QWEN) for m in (1, 8, 32, 256)] + [read(m, 32768, 2051, **QWEN_35B) for m in (1, 256)]
    + [dense(m, n, **LLAMA) for m, n in ((1, 1024), (1, 16384), (64, 2048), (256, 2048), (512, 512))]
)  # fmt: skip
