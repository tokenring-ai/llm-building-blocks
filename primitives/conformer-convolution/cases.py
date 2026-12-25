# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the gate and the depthwise convolution of a Conformer layer."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("conformer_convolution_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# |got - want| of GROUP neighbouring channels of a row in L2 norm. gate: relative to the output. convolve: relative to the sizes of the terms, whose
# sum may cancel. Its error grows with the number of taps, most of all if the bias is much larger than the other terms and comes first.
# The first implementations reach 1.9e-7 (gate) and 7.6e-7 (convolve, 54 taps) on 200000 random cases with up to 70 taps.
# Input or weights rounded to 18 bits do not pass: 2.4e-6 and more.
BOUNDS = {"gate": {"y": 3e-7}, "convolve": {"y": 1e-6}}
BENCH_PARAMS = ("n", "channels", "taps", "before", "valid")

GROUP = 16  # neighbouring channels that are measured together
UNSEEN = 1e15  # what rows of the padding hold


def errors(op, p, inputs, got, want):
    a, b = np.asarray(got["y"], np.float64), want["y"]
    if op == "gate":  # a factor below 2^-100 may as well be 0
        size = np.maximum(abs(b), 2.0**-100 * abs(inputs["x"][:, : p["channels"]].astype(np.float64)))
        size[p["valid"] :] = 0
    else:
        size = ref.terms(p, inputs)
    first = np.arange(0, p["channels"], GROUP)
    norm = lambda x: np.sqrt(np.add.reduceat(x * x, first, axis=1))
    off = norm(a - b) / np.maximum(norm(size), np.finfo(np.float32).tiny)
    return {"y": float(np.where(np.isfinite(off), off, np.inf).max())}


def tensors(op, p, rng):
    n, c = p["n"], p["channels"]
    size = np.exp(rng.normal(0, 1, c))
    if op == "gate":
        x = rng.standard_normal((n, 2 * c))
        x[:, :c] *= size
        x[:, c:] *= p["spread"]
        x[p["valid"] :] = UNSEEN
        return {"x": x.astype(np.float32)}
    x = rng.standard_normal((n, c)) * size
    weight = rng.standard_normal((c, p["taps"])) / np.sqrt(p["taps"]) * p["spread"]
    bias = rng.standard_normal(c) * 0.3
    if p["cancel"]:  # rows that are nearly alike under weights whose sum is nearly 0
        x = x[:1] * (1 + 1e-3 * rng.standard_normal((n, c)))
        weight -= weight.mean(axis=1, keepdims=True)
        bias *= 1e-3
    t = {"x": x, "weight": weight, "bias": bias}
    if p["norm"]:
        t["norm_scale"] = np.exp(rng.normal(0, 1, c)) / size
        t["norm_shift"] = rng.standard_normal(c)
    return {k: a.astype(np.float32) for k, a in t.items()}


def gate(n, channels, valid=None, spread=2.0):
    return "gate", {"n": n, "channels": channels, "valid": n if valid is None else valid, "spread": spread}


def convolution(n, channels, taps=9, before=None, norm=1, silu=1, spread=1.0, cancel=0):
    return "convolve", {"n": n, "channels": channels, "taps": taps, "before": taps // 2 if before is None else before, "norm": norm, "silu": silu,
                        "spread": spread, "cancel": cancel}  # fmt: skip


WIDTHS = (1, 3, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65, 79, 80, 100, 128, 130, 144, 255, 256, 257, 300)
TESTS = (
    [gate(n, c) for c in WIDTHS for n in (1, 5)]
    + [gate(40, c, valid) for c in (64, 100, 512) for valid in (0, 1, 7, 39, 40)]
    + [gate(50, 256, spread=s) for s in (0.01, 20, 60, 1000)]
    + [gate(375, 512, 300), gate(1500, 1024, 1499), gate(66000, 3, 65999)]
    + [convolution(n, c) for c in WIDTHS for n in (1, 4, 5, 9, 40)]
    + [convolution(n, 40, taps) for taps in (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64) for n in (1, 2, 3, 16, 31, 70)]
    + [convolution(n, 50, taps, before) for taps, before in ((9, 0), (9, 8), (9, 3), (31, 30), (31, 0), (4, 1), (2, 1)) for n in (1, 7, 60)]
    + [convolution(30, 70, 9, None, norm, silu) for norm in (0, 1) for silu in (0, 1)]
    + [convolution(100, 64, taps, spread=s) for taps in (9, 31) for s in (0.01, 10, 1000)]
    + [convolution(200, 350, taps, spread=0.03, silu=0) for taps in (1, 9, 47, 70)]  # the bias is much larger than the rest
    + [convolution(100, 64, taps, None, norm, silu, cancel=1) for taps in (9, 31) for norm in (0, 1) for silu in (0, 1)]
    + [convolution(375, 512), convolution(1500, 1024), convolution(375, 512, 31), convolution(66000, 3, 5)]
)  # fmt: skip

# 30 and 120 s of audio at 12.5 rows a second; 512 channels (a small FastConformer) and 1024 (Parakeet) with 9 taps; 31 as in the first Conformers.
BENCH = [gate(375, 512), gate(375, 1024, 200), gate(1500, 1024), convolution(125, 512), convolution(375, 512), convolution(375, 1024), convolution(1500, 1024), convolution(375, 512, 31), convolution(375, 512, 9, 8)]  # fmt: skip
