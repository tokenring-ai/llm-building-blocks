# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the attention with Transformer-XL's relative positions."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("transformer_xl_attention_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# |got - want| / (|want| (1 + a)) of a head of a row, in L2 norms over its channels, where `a` is the size of the terms that a logit is a sum of
# (`steepness` in reference.py). Three classes by the number of rows that count, because the error grows with it: "short" up to SHORT rows, "long" from
# LONG rows on, "y" between them. The bounds are those of encoder-attention. The first implementations reach 3.2e-7 (short), 4.1e-7 (y) and 6.2e-7
# (long) here, and 5.5e-7 and 5.3e-7 (short, y) on 1300 other random cases. Plain float32 sums over all rows, one term after the other,
# reach 1.7e-6 with 4000 rows and 4.6e-6 with 10000: a long sum needs partial sums. With "short", queries, keys, values or positions
# rounded to 16 bits do not pass: 2.1e-6 and more; to bfloat16, 3.6e-4 and more; to float16's 11 bits, 4.6e-5 and more.
BOUNDS = {"attend": {"short": 8e-7, "y": 1e-6, "long": 1.5e-6}}
BENCH_PARAMS = ("n", "valid", "heads", "dim")

SHORT, LONG = 128, 3000
UNSEEN = 1e15  # what rows hold that nobody attends to


def errors(op, p, inputs, got, want):
    a, b = np.asarray(got["y"], np.float64), want["y"]
    size = np.maximum(np.linalg.norm(b, axis=2), np.finfo(np.float32).tiny) * (1 + ref.steepness(p, inputs))
    off = np.linalg.norm(a - b, axis=2) / size
    name = "long" if p["valid"] >= LONG else "short" if p["valid"] <= SHORT else "y"
    return {name: float(np.where(np.isfinite(off), off, np.inf).max())}


def tensors(op, p, rng):
    n, valid, heads, dim = p["n"], p["valid"], p["heads"], p["dim"]
    # The two halves of the logits have about the standard deviation `spread` each. A key channel with an offset moves all logits of a
    # query together, and pairs of nearly equal keys compete.
    unit = np.float32(p["spread"] / (abs(p["scale"]) * np.sqrt(dim)))
    q = rng.standard_normal((n, heads, dim), np.float32) * unit
    k = rng.standard_normal((n, heads, dim), np.float32)
    v = rng.standard_normal((n, heads, dim), np.float32) + rng.standard_normal((1, heads, dim), np.float32)
    u, v_bias = (rng.standard_normal((2, heads, dim), np.float32) * unit)
    if dim >= 16:
        k[:, :, dim // 2] += 10
        v[:, :, dim // 2] *= 5
        v[:, :, dim - 1] *= 1e-6
    else:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        v = abs(v)
    if valid >= 8:
        i = rng.integers(0, valid, (2, valid // 8))
        k[i[0]] = k[i[1]] * np.float32(1 + 2.0**-9)
    # Waves of the distance, from fast ones to slow ones, as a matrix times sinusoids gives them; no two rows are alike.
    distance = np.arange(n - 1, -n, -1)[:, None, None]
    speed = 10000.0 ** -rng.uniform(0, 1, (heads, dim))
    pos = np.sqrt(2) * np.sin(distance * speed + rng.uniform(0, 2 * np.pi, (heads, dim)))
    if p["trend"]:  # logits that rise or fall with the distance
        v_bias[:, 0] = 1 / p["scale"]
        q[:, :, 0] = 0
        pos[:, :, 0] = p["trend"] * distance[:, :, 0] / n
    pos = pos.astype(np.float32)
    for x in (q, k, v):
        x[valid:] = UNSEEN
    pos[: n - valid] = pos[n + valid - 1 :] = UNSEEN
    return {"q": q, "k": k, "v": v, "pos": pos, "u": u, "v_bias": v_bias}


def attention(n, heads=2, dim=64, valid=None, spread=1.0, trend=0.0, scale=None):
    return "attend", {"n": n, "valid": n if valid is None else valid, "heads": heads, "dim": dim, "scale": scale or dim**-0.5,
                      "spread": spread, "trend": trend}  # fmt: skip


TESTS = (
    # sizes on each side of the tiles
    [attention(n, 2, d) for d in (64, 128) for n in (1, 2, 3, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 97, 127, 128, 129, 145, 257, 700)]
    + [attention(n, 3, d) for d in (1, 2, 3, 4, 7, 8, 14, 16, 18, 31, 32, 40, 48, 63, 66, 72, 80, 82, 96, 98, 127, 176, 200, 255, 256) for n in (1, 37, 200)]
    + [attention(150, h, 64) for h in (1, 4, 5, 8, 16, 32)]
    # padding
    + [attention(n, 2, d, valid) for d in (64, 72, 176) for n, valid in ((2, 1), (40, 1), (40, 7), (40, 39), (200, 64), (200, 65), (200, 100), (300, 129), (300, 299), (20, 0))]
    + [attention(1000, 1, 64, 130), attention(5000, 1, 32, 3), attention(5000, 1, 32, 700)]
    # flat weights, nearly one-hot weights with near-ties, logits that rise or fall with the distance
    + [attention(1500, 1, d, spread=s, trend=r) for d in (72, 128) for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200), (0.01, 5))]
    + [attention(300, 2, 64, scale=s) for s in (1.0, 0.02)]
    # few channels and nearly equal weights: here numbers of 16 or 17 bits instead of 24 show
    + [attention(n, 32, d, spread=0.03) for d in (2, 4, 10, 24, 36) for n in (1, 3, 6, 17, 40, 100)]
    + [attention(10000, 1, 16, spread=0.01), attention(4000, 1, 98, spread=0.01)]
    # sizes of real models: up to 100 s of audio at 12.5 rows a second
    + [attention(375, 8, 64, 375, 3), attention(1250, 8, 128, 1100, 3)]
)  # fmt: skip

# 10, 30 and 120 s of audio at 12.5 rows a second; 8 heads of 64 channels (a small FastConformer) and of 128 (Parakeet).
BENCH = [attention(n, 8, d, valid, spread=2) for n, d, valid in ((125, 64, 125), (375, 64, 375), (375, 64, 200), (1500, 64, 1500), (125, 128, 125), (375, 128, 375), (1500, 128, 1500))]  # fmt: skip
