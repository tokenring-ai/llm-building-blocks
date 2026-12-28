# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the matrix product with float weights."""
import numpy as np

F32, F16, BF16 = 0, 1, 30
TYPES = (F32, F16, BF16)
BOUNDS = {"mul": {"y": 1e-6}, "mul_bf16": {"y": 1e-6}, "mul_bf16x2": {"y": 1e-6}}
BENCH_PARAMS = ("m", "type", "n", "k")  # what tells the benchmark's rows apart


def weights(p, t):
    if p["type"] == BF16:
        return (t["W"].view("<u2").astype("<u4") << 16).view("<f4").reshape(p["n"], p["k"])
    return t["W"].view({F32: "<f4", F16: "<f2"}[p["type"]]).astype(np.float32).reshape(p["n"], p["k"])


def errors(op, p, inputs, got, want):
    """Relative L2 error of the worst token over the outputs that are finite numbers, each output first
    divided by the length of its row of W, so that a row of small weights counts as much as one of large ones.
    An output is NaN or infinite exactly where the reference has a NaN: one too many or too few fails."""
    got, want = np.asarray(got["y"], np.float64), want["y"]
    with np.errstate(invalid="ignore", over="ignore"):
        length = np.linalg.norm(weights(p, inputs).astype(np.float64), axis=1)
    finite = np.isfinite(want)
    if (np.isfinite(got) != finite).any():
        return {"y": float("inf")}
    scale = 1 / np.where(np.isfinite(length) & (length > 0), length, 1)
    got, want = np.where(finite, got, 0) * scale, np.where(finite, want, 0) * scale
    size = np.maximum(np.linalg.norm(want, axis=1), 1e-300)
    return {"y": float((np.linalg.norm(got - want, axis=1) / size).max())}


def tensors(op, p, rng):
    """Weights: rows of very different sizes with a few large numbers among them, and in every other row (at random)
    numbers of all sizes. Activations with what makes real ones hard: tokens and groups of
    very different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, type, spread = p["m"], p["n"], p["k"], p["type"], p["spread"]
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    w = rng.standard_normal((n, k), np.float32)
    kind = rng.integers(0, 1 << 16, (n, k), np.uint16)
    wild = rng.integers(0, 2, n).astype(bool)
    top = 13 if type == F16 else 20
    w[wild] = np.ldexp(w[wild], (kind[wild] >> 4).astype(np.int32) % (top + 24) - 24)
    w[~wild] *= (0.02 * np.exp(rng.normal(0, spread, (n, 1))))[~wild].astype(np.float32)
    w[kind < 256] *= 30
    w[kind >> 7 == 2] = 0
    w[kind >> 7 == 3] *= 1e-6  # subnormal as float16
    if few:
        w = abs(w)
    w *= np.float32(p.get("lift", 1))
    if p.get("idle"):
        w[:, k // 3] = 0
    if p.get("idle") == 2:  # more such columns, whose activations are far larger only in some tokens, and there by different powers
        columns = np.unique(np.linspace(0, k - 1, 6).astype(int))
        w[:, columns] = 0
    if type == F16:
        w = np.clip(w, -65504, 65504).astype("<f2")
    else:
        w = w.astype("<f4")
        if type == BF16:
            w = ((w.view("<u4") + 0x8000) >> 16).astype("<u2")
    if p["bad"]:  # NaN and the infinities
        nan, inf = {F32: (np.nan, np.inf), F16: (np.nan, np.inf), BF16: (0x7FC0, 0x7F80)}[type]
        w[n // 3, k - 1] = nan
        w[n - 1, k // 2] = inf
        w[n // 2, 0] = 0xFF80 if type == BF16 else -inf

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, -(-k // 32)))).repeat(32, axis=1)[:, :k]
    if few:
        x = abs(x)
    if spread and k >= 64:
        x[:, k // 3] *= p["peak"]
        if p.get("idle") == 2:
            some = rng.random((m, 1)) < 0.6
            x[:, columns] *= np.where(some, p["peak"] ** rng.uniform(0.4, 1, (m, len(columns))), 1)
    x = (x * p["gain"]).astype(np.float32)
    if p["ties"]:  # halfway between two bfloat16, or with a remainder halfway between two
        low = np.where(rng.integers(0, 2, (m, k)) == 0, 0x8000, rng.integers(128, 256, (m, k)) << 7 | 64)
        x = (x.view(np.uint32) & 0xFFFF0000 | low.astype(np.uint32)).view(np.float32)
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    if p["bad"] and m > 1:
        x[0, k - 1] = np.inf
        x[m - 1, k // 2] = np.nan
    return {"W": np.frombuffer(w.tobytes(), np.uint8), "x": x.reshape(-1)}


def case(op, type, n, k, m, spread=1.0, peak=300.0, gain=1.0, bad=0, ties=0):
    return op, {"type": type, "n": n, "k": k, "m": m, "spread": spread, "peak": peak, "gain": gain, "bad": bad, "ties": ties}


ROUNDED = ("mul_bf16", "mul_bf16x2")
KINDS = [("mul", t) for t in TYPES] + [(op, BF16) for op in ROUNDED]
BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 97, 98, 127, 128, 129, 200, 257)
TESTS = (
    # small and awkward
    [case(op, t, n, k, m) for op, t in KINDS for n, k, m in ((1, 1, 1), (1, 1, 20), (3, 65, 2), (17, 97, 3), (33, 1055, 5), (65, 291, 40), (130, 4001, 9), (67, 77, 130))]
    # every way to split a batch, at columns that are a multiple of 64, of 32, of 16, of 8 and of nothing
    + [case(op, t, 100, 1280, m) for op, t in KINDS for m in BATCHES]
    + [case(op, t, 101, k, m) for op, t in KINDS for k in (672, 688, 696, 701) for m in (1, 2, 7, 8, 9, 16, 17, 33, 65, 97, 129)]
    # every number of columns in the last step
    + [case(op, t, 37, k, m) for op, t in KINDS for k in (*range(2, 34), *range(40, 300, 24)) for m in (1, 3, 18)]
    # rows: each side of the tiles' heights
    + [case(op, t, n, 208, m) for op, t in KINDS for n in (2, 4, 5, 7, 8, 9, 15, 16, 31, 33, 48, 63, 64, 66, 90, 127, 129, 255, 257) for m in (1, 6, 19, 100)]
    # rows and columns: each side of every rule by which a GPU shares out the work, for a few tokens
    + [case(op, t, n, k, m) for op, t in KINDS for n in (300, 384, 385, 2047, 2048) for k in (1024, 2040, 2048, 2056) for m in (1, 3, 8)]
    + [case(op, t, n, k, m) for op, t in KINDS for n in (100, 3072, 3073) for k in (4088, 4096, 4112) for m in (1, 5)]
    # and for many
    + [case(op, t, n, k, m) for op, t in KINDS for n, k, m in ((6100, 2048, 100), (400, 2048, 200), (6001, 200, 2000), (24001, 64, 16))]
    + [case(op, BF16, n, k, m) for op in ROUNDED for n, k, m in ((3000, 2112, 300), (12800, 2048, 40), (13001, 2056, 64), (6144, 128, 2048))]
    + [case(op, t, 200, 2048, m, s) for op, t in KINDS for m in (1, 18, 70, 130) for s in (0.0, 3.0)]
    # one activation far larger than all others
    + [case(op, t, 200, k, m, 0.5, 1e5) for op, t in KINDS for k in (256, 4096) for m in (1, 6, 20, 130)]
    # activations beyond float16's range, and very small and very large ones
    + [case(op, t, 100, 1280, m, gain=g) for op, t in KINDS for m in (1, 5, 20, 130) for g in (1e-25, 1e6, 1e25)]
    # one that is larger still, and meets nothing but zeros, so that the others have to keep their digits
    + [(op, {**p, "idle": 1}) for op, t in KINDS for m in (1, 6, 20, 130) for v in (1e7, 1e12) for op, p in [case(op, t, 200, 1280, m, 0.5, v)]]
    + [(op, {**p, "idle": 2}) for op, t in KINDS for n, k, m in ((90, 701, 19), (200, 1280, 40), (4100, 1030, 130)) for op, p in [case(op, t, n, k, m, 0.5, 1e12)]]
    # weights and activations far from 1 whose products are not
    + [(op, {**p, "lift": 1e32}) for op, t in KINDS if t != F16 for m in (1, 5, 20, 130) for op, p in [case(op, t, 100, 1280, m, gain=1e-30)]]
    # activations halfway between two bfloat16
    + [case(op, BF16, 100, k, m, ties=1) for op in ROUNDED for k in (1280, 701) for m in (1, 5, 20, 130)]
    # NaN and infinities among the weights and the activations
    + [case(op, t, 100, k, m, bad=1) for op, t in KINDS for k in (1280, 701) for m in (1, 3, 9, 20, 70, 130)]
    # an output head's rows
    + [case(op, t, 131080, 64, 2) for op, t in KINDS]
    # sizes of real models
    + [case(op, t, n, k, m) for op, t in KINDS for n, k, m in ((4096, 4096, 1), (2048, 12288, 2), (1024, 4096, 16), (1024, 4096, 256))]
)  # fmt: skip
BENCH = (
    [case(op, t, 4096, 4096, m) for op, t in KINDS for m in (1, 4, 16, 64, 256)]
    + [case(op, BF16, n, k, m) for op in ("mul", "mul_bf16") for n, k in ((12288, 4096), (4096, 12288)) for m in (1, 256)]
)
