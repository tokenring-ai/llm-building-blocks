# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the scaled causal convolution with residual."""
import numpy as np

BOUNDS = {op: {"y": 3e-7, "history": 0.0} for op in ("static", "dynamic")}
BENCH_PARAMS = ("m", "channels", "heads", "taps")


def errors(op, p, inputs, got, want):
    """y: |got - want| of a token relative to the sizes of the terms, x and the weighted inputs, whose sum may cancel; in L2 norms over
    16 channels at a time, so that a fault in a few of them does not drown. history: the fraction of numbers that differ."""
    m, taps = p["m"], p["taps"]
    rows = np.abs(np.concatenate([inputs["history"], inputs["x"]]).astype(np.float64))
    size = np.abs(inputs["x"]).astype(np.float64)
    for lag in range(taps):
        if op == "static":
            w = np.abs(inputs["weight"][:, taps - 1 - lag])
        else:
            w = np.abs(inputs["weight"][lag]) + np.abs(inputs["own"][:, :, lag]).repeat(p["channels"] // p["heads"], axis=1)
        size += w * rows[taps - 1 - lag : taps - 1 - lag + m]
    starts = np.arange(0, p["channels"], 16)
    norm = lambda x: np.sqrt(np.add.reduceat(x * x, starts, axis=1))
    off = norm(np.asarray(got["y"], np.float64) - want["y"]) / np.maximum(norm(abs(p["scale"]) * size), np.finfo(np.float32).tiny)
    same = np.asarray(got["history"], np.float32).view(np.uint32) == want["history"].view(np.uint32)
    return {"y": float(np.where(np.isfinite(off), off, np.inf).max()), "history": float(1 - same.mean()) if same.size else 0.0}


def tensors(op, p, rng):
    """Random inputs of one case: the weights of a model are below 1, and a few channels are much larger than the rest."""
    m, c, taps = p["m"], p["channels"], p["taps"]
    size = np.exp(rng.normal(0, 1, c))
    t = {"x": rng.standard_normal((m, c)) * size, "history": rng.standard_normal((taps - 1, c)) * size}
    if p["start"]:  # of a text
        t["history"][:] = 0
    if op == "static":
        t["weight"] = rng.normal(0, 0.5, (c, taps))
        t["weight"][:: 7, taps - 1] = -0.999  # takes nearly all of the residual away
    else:
        t["weight"] = rng.normal(0, 0.5, (taps, c))
        t["own"] = rng.normal(0, 0.3, (m, p["heads"], taps))
    return {k: x.astype(np.float32) for k, x in t.items()}


def static(m, channels, taps=4, start=0):
    return "static", {"m": m, "channels": channels, "taps": taps, "scale": (taps + 1) ** -0.5, "start": start}


def dynamic(m, heads, size, taps=4, start=0):
    return "dynamic", {"m": m, "channels": heads * size, "heads": heads, "taps": taps, "scale": (2 * taps + 1) ** -0.5, "start": start}


BATCHES = (1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 64, 100)
TESTS = (
    [static(m, c) for m in BATCHES for c in (1, 15, 16, 17, 255, 256, 257, 511, 513, 1024, 2304)]
    + [static(m, c, k, s) for k in (2, 3, 4, 5, 7, 8) for c in (40, 300) for m in (1, 2, 6, 7, 8, 40) for s in (0, 1)]
    + [static(3000, 64), static(2048, 2304)]
    + [dynamic(m, h, d) for m in BATCHES for h, d in ((1, 1), (3, 5), (5, 16), (3, 20), (8, 128), (5, 128), (7, 96))]
    + [dynamic(m, h, d, k, s) for k in (2, 3, 4, 5, 7, 8) for h, d in ((2, 20), (4, 64)) for m in (1, 2, 6, 7, 8, 40) for s in (0, 1)]
    + [dynamic(2048, 8, 128)]
)  # fmt: skip

# Inkling 2 Mini: 2304 channels after attention and experts, 8 heads of 128 for keys and values. 1920 and 5 heads are no powers of two.
BENCH = [static(m, c) for m, c in ((1, 1024), (1, 2304), (1, 1920), (16, 2304), (512, 1024), (512, 2304), (512, 1920))] + [
    dynamic(m, h, 128) for m, h in ((1, 8), (1, 5), (16, 8), (512, 8), (512, 5))]  # fmt: skip
