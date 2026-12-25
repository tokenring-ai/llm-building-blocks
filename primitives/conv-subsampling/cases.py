# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the masked 2D convolution of an audio encoder's input."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("conv_subsampling_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# Relative to the sizes of the terms, whose sum may cancel; the error grows with their number, and shows most where a row has only one or two bins.
# The first implementations reach 5.0e-7 on 55000 random cases with up to 15000 terms.
# Input or weights rounded to 18 bits do not pass: 3.6e-6 and more.
BOUNDS = {"convolve": {"y": 7e-7}}
BENCH_PARAMS = ("in", "out", "frames", "bins", "kernel", "stride", "depthwise", "valid")

UNSEEN = 1e15  # what frames of the padding hold


def errors(op, p, inputs, got, want):
    """|got - want| of the bins of one output channel in one frame, against the sizes of the terms, in L2 norms."""
    off = np.linalg.norm(np.asarray(got["y"], np.float64) - want["y"], axis=2)
    off = off / np.maximum(np.linalg.norm(ref.terms(p, inputs), axis=2), np.finfo(np.float32).tiny)
    return {"y": float(np.where(np.isfinite(off), off, np.inf).max())}


def tensors(op, p, rng):
    inner = 1 if p["depthwise"] else p["in"]
    x = rng.standard_normal((p["in"], p["frames"], p["bins"])) * np.exp(rng.normal(0, 1, (p["in"], 1, 1)))
    if p["positive"]:  # as after a ReLU
        x = np.maximum(x, 0)
    x[:, p["valid"] :] = UNSEEN
    weight = rng.standard_normal((p["out"], inner, p["kernel"], p["kernel"])) / np.sqrt(inner * p["kernel"] ** 2)
    if p["cancel"]:  # weights whose sum is nearly 0, over numbers that are nearly alike
        x[:, : p["valid"]] = 1 + 1e-3 * x[:, : p["valid"]]
        weight -= weight.mean(axis=(1, 2, 3), keepdims=True)
    bias = rng.standard_normal(p["out"]) * 0.1
    return {k: a.astype(np.float32) for k, a in (("x", x), ("weight", weight), ("bias", bias))}


def convolution(inputs, outputs, frames, bins, kernel=3, stride=2, pad=None, pad_end=None, depthwise=0, relu=1, valid=None, positive=0, cancel=0):
    pad = kernel // 2 if pad is None else pad
    return "convolve", {"in": inputs, "out": outputs, "frames": frames, "bins": bins, "kernel": kernel, "stride": stride, "pad": pad,
                        "pad_end": pad if pad_end is None else pad_end, "depthwise": depthwise, "relu": relu,
                        "valid": frames if valid is None else valid, "positive": positive, "cancel": cancel}  # fmt: skip


def depthwise(channels, frames, bins, kernel=3, stride=2, **more):
    return convolution(channels, channels, frames, bins, kernel, stride, depthwise=1, relu=0, positive=1, **more)


def pointwise(inputs, outputs, frames, bins, **more):
    return convolution(inputs, outputs, frames, bins, 1, 1, **more)


BINS = (1, 2, 3, 5, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 80, 97, 127, 128, 129, 130)
CHANNELS = (1, 3, 5, 6, 7, 8, 9, 13, 16, 17, 31, 33, 64, 65, 129)
TESTS = (
    [convolution(1, 7, t, f) for f in BINS for t in (1, 2, 9)]
    + [depthwise(5, t, f) for f in BINS for t in (1, 2, 9)]
    + [pointwise(5, 7, t, f) for f in BINS for t in (1, 2, 9)]
    + [pointwise(i, o, 11, 13, positive=1) for i in CHANNELS for o in CHANNELS]
    + [convolution(i, o, 9, 20) for i, o in ((2, 3), (16, 33), (17, 8), (64, 64))]
    + [depthwise(c, 12, 21) for c in CHANNELS]
    # other kernels, strides and paddings, causal ones among them
    + [convolution(2, 9, 20, 41, k, s, a, b, relu=r) for k, s, a, b in ((1, 1, 0, 0), (3, 1, 1, 1), (3, 2, 2, 1), (3, 2, 0, 0), (5, 2, 2, 2), (4, 2, 1, 1), (4, 4, 0, 0), (7, 3, 3, 3), (2, 1, 1, 0), (1, 2, 0, 0), (5, 1, 4, 0), (3, 3, 0, 2)) for r in (0, 1)]
    + [depthwise(9, 20, 41, k, s, pad=a, pad_end=b) for k, s, a, b in ((1, 1, 0, 0), (3, 1, 1, 1), (3, 2, 2, 1), (3, 2, 0, 0), (5, 2, 2, 2), (4, 2, 1, 1), (7, 3, 3, 3), (2, 1, 1, 0), (1, 2, 0, 0))]
    # padding
    + [c for v in (1, 2, 3, 29, 30) for c in (convolution(1, 8, 30, 80, valid=v), depthwise(8, 30, 40, valid=v), pointwise(8, 16, 30, 20, valid=v), convolution(1, 8, 30, 80, pad=2, pad_end=1, valid=v), convolution(3, 4, 30, 20, relu=0, valid=v), depthwise(3, 30, 20, pad=0, valid=v))]
    # sums that cancel, long sums
    + [convolution(1, 64, 60, 80, relu=0, cancel=1), depthwise(64, 60, 40, cancel=1), pointwise(256, 64, 20, 20, relu=0, cancel=1), pointwise(256, 64, 20, 20, cancel=1)]
    + [convolution(256, 24, 12, 20, positive=1), pointwise(1500, 20, 9, 9, relu=0, cancel=1)]
    + [convolution(188, 140, 10, 2, 2, 3, 1, 0, relu=0, valid=8), pointwise(900, 100, 12, 2, relu=0)]
    # the layers of real models
    + [convolution(1, 256, 300, 128, valid=280), depthwise(256, 150, 64, valid=140), pointwise(256, 256, 75, 32, valid=70, positive=1), pointwise(1, 2, 70000, 1)]
)  # fmt: skip

# The five layers that make one row of 8 frames (10 ms each) of audio with 128 bands, for 30 s, with 256 channels; and the third one for 8 s.
BENCH = [convolution(1, 256, 3000, 128), depthwise(256, 1500, 64), pointwise(256, 256, 750, 32, positive=1), depthwise(256, 750, 32),
         pointwise(256, 256, 375, 16, positive=1), pointwise(256, 256, 200, 32, positive=1, valid=150)]  # fmt: skip
