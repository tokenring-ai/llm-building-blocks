# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the short convolutions."""
import pathlib
import runpy
from types import SimpleNamespace

import numpy as np

REF = SimpleNamespace(**runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py"))))

# The largest errors of 70,000 random cases on a CPU and a GPU were 2.2e-7, 3.3e-7 and 2.7e-7.
SILU = 3e-7
BOUNDS = {
    "silu": {"y": SILU, "history": 0.0},
    "silu_bf16": {"y": 0.0, "history": 0.0},
    "gated": {"y": 4e-7, "history": 0.0},
    "block": {"y": 3.5e-7},
}
BENCH_PARAMS = ("m", "channels", "taps")
LEAST = 1e-20  # added to every size: outputs far below it need not be right


def sizes(op, p, inputs):
    """For each number of y the exact result, unrounded, and the size its error is measured by."""
    t = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
    if op == "block":
        a = {**t, "x": abs(t["x"]), "weight": abs(t["weight"]), "own": abs(t["own"])}
        return REF.block(p, t)["y"], REF.block(p, a)["y"] + LEAST
    if op == "gated":
        a = {k: abs(v) for k, v in t.items()}
        return REF.gated(p, t)["y"], REF.gated(p, a)["y"] + LEAST
    x = REF.to_bf16(t["x"]) if op == "silu_bf16" else t["x"]
    z = REF.history_convolution(p, x, t["history"], t["weight"])[0]
    terms = REF.history_convolution(p, abs(x), abs(t["history"]), abs(t["weight"]))[0]
    y = REF.silu(z)
    s = 1 / (1 + np.exp(np.clip(-z, -700, 700)))
    return y, abs(y) + abs(s * (1 + z * (1 - s))) * terms + LEAST  # silu'(z) = s (1 + z (1 - s))


def errors(op, p, inputs, got, want):
    """y: the largest |got - exact| over the size of what was added up, carried through the SiLU. In bfloat16: the fraction of numbers
    that are not the rounding of any value within SILU of the exact one. history: the fraction of numbers that differ."""
    exact, size = sizes(op, p, inputs)
    y = np.asarray(got["y"], np.float64)
    if op == "silu_bf16":
        good = (y >= REF.to_bf16(exact - SILU * size)) & (y <= REF.to_bf16(exact + SILU * size)) & (y == REF.to_bf16(y))
        out = {"y": float(1 - good.mean())}
    else:
        off = abs(y - exact) / size
        out = {"y": float(np.where(np.isfinite(off), off, np.inf).max())}
    if "history" in want:
        same = np.asarray(got["history"], np.float32).view(np.uint32) == want["history"].view(np.uint32)
        out["history"] = float(1 - same.mean()) if same.size else 0.0
    return out


def tensors(op, p, rng):
    """Random inputs of one case. A few channels are much larger than the rest; in some the sum nearly cancels, in some it is far into
    either end of the SiLU."""
    m, c, taps = p["m"], p["channels"], p["taps"]
    size = np.exp(rng.normal(0, 1, c)) * p.get("size", 1)
    normal = lambda *shape: rng.standard_normal(shape)
    if op == "block":
        x = normal(m, c) * size
        ends = np.arange(m) // p["length"] if p["length"] else np.sort(rng.integers(0, 1 + m // 3, m))
        t = {"x": x, "weight": rng.normal(0, 0.5, (p["sides"], taps, c)), "own": rng.normal(0, 0.3, (m, p["sides"], taps, c // p["group"]))}
        t = {k: v.astype(np.float32) for k, v in t.items()}
        return {**t, "segment": (ends % 2 * 7 - 3).astype(np.int32)}  # only a change counts, not the number
    history = normal(taps - 1, c) * size
    if p["start"]:  # of a text
        history[:] = 0
    weight = rng.normal(0, 0.5, (c, taps))
    weight[::7, taps - 1] = -weight[::7, 0]  # with equal inputs below: a sum that cancels
    if op == "gated":
        x = normal(m, 3, c)
        x[:, 2] *= size
        x[:, :, ::7] = 1.1
        history[:, ::7] = 1.21 * (not p["start"])
    else:
        x = normal(m, c) * size
        x[:, ::7] = 1.1
        history[:, ::7] = 1.1 * (not p["start"])
    t = {"bcx" if op == "gated" else "x": x, "history": history, "weight": weight}
    t = {k: v.astype(np.float32) for k, v in t.items()}
    if op == "silu_bf16":
        t["history"] = REF.to_bf16(t["history"]).astype(np.float32)  # as an earlier call leaves it
        t["x"][:, 3::5] = REF.to_bf16(t["x"][:, 3::5]) * (1 + 2.0**-8)  # ties, or next to one
    return t


def case(op, m, channels, taps=4, start=0, **more):
    return op, {"m": m, "channels": channels, "taps": taps, "start": start, **more}


def block(m, channels, taps=2, group=16, sides=2, side=0, length=8):
    return "block", {"m": m, "channels": channels, "taps": taps, "group": group, "sides": sides, "side": side, "length": length}


HISTORY = ("silu", "silu_bf16", "gated")
BATCHES = (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100)
TESTS = (
    [case(op, m, c) for op in HISTORY for m in BATCHES for c in (1, 15, 16, 17, 63, 65, 255, 256, 257, 1000)]
    + [case(op, m, c, k, s) for op in HISTORY for k in (2, 3, 5, 6, 7, 8) for c in (40, 300) for m in (1, 2, 6, 7, 8, 40) for s in (0, 1)]
    + [case(op, m, 300, k, size=z) for op in HISTORY for k in (3, 4, 8) for m in (1, 40) for z in (1e-18, 1e-3, 30.0, 1e6)]
    + [case(op, m, c, k) for op in HISTORY for m, c, k in ((1, 8192, 4), (1, 1040, 7), (3000, 48, 4), (2049, 33, 3), (513, 1300, 4), (70, 4100, 8))]
    + [block(m, c, group=g) for m in BATCHES for c, g in ((1, 1), (15, 5), (16, 16), (48, 3), (255, 17), (256, 16), (272, 16), (1000, 8))]
    + [block(m, 80, k, g, n, s, b) for k in (1, 2, 3, 5, 8) for g in (1, 16, 80) for n, s in ((1, 0), (2, 0), (2, 1)) for m, b in ((1, 1), (7, 7), (40, 0), (40, 3))]
    + [block(m, c, 2, 16, 2, s, b) for m, c, s, b in ((8, 5120, 0, 8), (16, 2048, 1, 16), (256, 5120, 1, 8), (2100, 640, 0, 0))]
    + [block(230, 4720, 3, 8)]  # more numbers than 4096 blocks of 256
    + [case(op, m, 16, k) for op in HISTORY for k in (1, 9) for m in (1, 3)] + [block(3, 16, 9)]  # more or fewer taps than an implementation may take
)  # fmt: skip

# Qwen3.5-35B 8192 channels and 4 taps, Qwen3.5-27B 10240, Kimi Linear 12288; LFM2 2048 and 3 taps, LFM3 7 taps; drafters: 2 taps, blocks of
# 8 or 16 tokens and 5120 or 2048 channels.
BENCH = (
    [case("silu", m, c) for m, c in ((1, 8192), (1, 10240), (16, 8192), (512, 8192), (512, 10240), (2048, 12288))]
    + [case("silu_bf16", m, c) for m, c in ((1, 8192), (512, 8192), (512, 10240))]
    + [case("gated", m, c, k) for m, c, k in ((1, 2048, 3), (1, 2048, 7), (16, 2048, 3), (512, 2048, 3), (512, 2560, 3), (512, 2048, 7))]
    + [block(m, c, length=b) for m, c, b in ((8, 5120, 8), (16, 2048, 16), (128, 5120, 8))]
)  # fmt: skip
