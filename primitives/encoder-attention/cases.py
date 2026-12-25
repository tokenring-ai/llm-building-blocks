# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the attention of a vision encoder."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("encoder_attention_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# rotate: |got - want| / (|want| (1 + a)) of a head of a row, in L2 norms over its channels, where `a` is the row's largest angle: float32
# rounds an angle in proportion to it. The first implementations reach 7e-8, and 1.3e-7 on other random cases.
# attend: the same, where `a` is the size of the terms that a logit is a sum of (`steepness` in reference.py), as in kv-attention. Three
# classes by the number of rows, because the error grows with it: "short" up to SHORT rows, "long" from LONG rows on, "y" between them.
# The first implementations reach 5.1e-7 (short), 3.9e-7 (y) and 8.2e-7 (long), and 6.9e-7, 5.8e-7 and 9.4e-7 on other random cases with up to
# 16000 rows. Plain float32 sums over all rows, one term after the other, reach 1.9e-6 with 3000 rows and 5.5e-6 with 16000: a long sum
# needs partial sums. "short" is tight so that numbers of about 17 bits do not pass: two bfloat16 parts instead of three, for the queries
# and weights or for the keys and values, give 1.5e-6 and more there. Rounding only the queries, or only the weights, to bfloat16 gives up
# to 4.6e-4 and 8.8e-4; to float16, 4.4e-5 and 1.1e-4.
BOUNDS = {"rotate": {"x": 3e-7}, "attend": {"short": 8e-7, "y": 1e-6, "long": 1.5e-6}}
BENCH_PARAMS = ("n", "heads", "dim", "sections", "adjacent", "ranges", "window")

SHORT, LONG = 128, 3000
UNSEEN = 1e15  # what rows hold that nobody attends to

FULL, PADDED, WINDOWS, ANY = 0, 1, 2, 3  # `ranges`


def errors(op, p, inputs, got, want):
    name = "x" if op == "rotate" else "y"
    a, b = np.asarray(got[name], np.float64), want[name]
    if op == "rotate":
        size = 1 + np.abs(ref.angles(p, inputs)).max(axis=1)[:, None]
    else:
        size = 1 + ref.steepness(p, inputs)
        name = "long" if p["n"] >= LONG else "short" if p["n"] <= SHORT else "y"
    size = np.maximum(np.linalg.norm(b, axis=2), np.finfo(np.float32).tiny) * size
    off = np.linalg.norm(a - b, axis=2) / size
    return {name: float(np.where(np.isfinite(off), off, np.inf).max())}


def windows(n, columns, size):
    """The rows of a grid with `columns` patches a line, window by window of size x size patches: their line and column, and for each
    the first row of its window and the one after its last."""
    line, column = np.arange(n) // columns, np.arange(n) % columns
    key = line // size * columns + column // size
    order = np.argsort(key, kind="stable")
    _, first, inverse, count = np.unique(key[order], return_index=True, return_inverse=True, return_counts=True)
    return line[order], column[order], first[inverse], (first + count)[inverse]


def tensors(op, p, rng):
    n, heads, dim = p["n"], p["heads"], p["dim"]
    if op == "rotate":
        x = rng.standard_normal((n, heads, dim)) * np.exp(rng.normal(0, 1, dim))
        j = np.arange(dim // 2)
        if p["mixed"]:  # the two axes take turns with the frequencies
            power = np.where(j < p["split"], 2 * j, 2 * (j - p["split"]) + 1)
            freq = p["base"] ** (-2.0 * power / dim)
        else:
            quarter = max(1, dim // 4)
            freq = p["base"] ** (-(j % quarter) / quarter)
        line, column = np.arange(n) // p["columns"], np.arange(n) % p["columns"]
        pos = np.stack([line, column], axis=1) + p["offset"]
        return {"x": x.astype(np.float32), "pos": pos.astype(np.int32), "freq": freq.astype(np.float32)}

    # Logits have about the standard deviation `spread`. A key channel with an offset moves all logits of a query together, and
    # pairs of nearly equal keys compete, at the top for some query.
    unit = p["spread"] / (abs(p["scale"]) * np.sqrt(dim))
    q = rng.standard_normal((n, heads, dim), np.float32) * np.float32(unit)
    k = rng.standard_normal((n, heads, dim), np.float32)
    v = rng.standard_normal((n, heads, dim), np.float32) + rng.standard_normal((1, heads, dim), np.float32)
    if dim >= 16:
        k[:, :, dim // 2] += 10
        v[:, :, dim // 2] *= 5
        v[:, :, dim - 1] *= 1e-6
    else:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        v = abs(v)
    if n >= 8:
        i = rng.integers(0, n, (2, n // 8))
        k[i[0]] = k[i[1]] * np.float32(1 + 2.0**-9)
    if p["trend"]:  # logits that rise or fall along the rows
        q[:, :, 0] = 1 / p["scale"]
        k[:, :, 0] = (p["trend"] * (np.arange(n) / n - 0.5))[:, None]
    t = {"q": q, "k": k, "v": v}
    if p["ranges"] == FULL:
        return t
    begin, end = np.zeros(n, np.int64), np.full(n, n)
    if p["ranges"] == PADDED:
        end[:] = p["window"]  # here: the rows that count
    elif p["ranges"] == WINDOWS:
        begin, end = windows(n, p["columns"], p["window"])[2:]
    else:
        begin = rng.integers(0, n, n)
        end = np.minimum(n, begin + rng.integers(0, p["window"] + 1, n))  # some see nothing
    seen = np.zeros(n + 1, np.int64)
    np.add.at(seen, begin[end > begin], 1)
    np.add.at(seen, end[end > begin], -1)
    unseen = np.cumsum(seen)[:n] == 0
    k[unseen], v[unseen] = UNSEEN, -UNSEEN
    return {**t, "begin": begin.astype(np.int32), "end": end.astype(np.int32)}


def rotation(n, heads=4, dim=64, sections=1, adjacent=0, split=None, columns=24, offset=0, base=10000.0, mixed=0):
    return "rotate", {"n": n, "heads": heads, "dim": dim, "sections": sections, "adjacent": adjacent,
                      "split": dim // 4 if split is None else split, "columns": columns, "offset": offset, "base": base, "mixed": mixed}  # fmt: skip


def attention(n, heads=2, dim=64, ranges=FULL, window=0, columns=24, spread=1.0, trend=0.0, scale=None):
    return "attend", {"n": n, "heads": heads, "dim": dim, "scale": scale or dim**-0.5, "ranges": ranges, "window": window,
                      "columns": columns, "spread": spread, "trend": trend}  # fmt: skip


LAYOUTS = ((1, 0), (1, 1), (2, 0), (2, 1))
DIMS = (2, 4, 6, 8, 14, 16, 18, 32, 40, 48, 56, 62, 64, 66, 72, 78, 80, 82, 88, 96, 98, 104, 112, 126, 128)
TESTS = (
    [rotation(n, h, d, s, a) for s, a in LAYOUTS for n, h, d in ((1, 1, 4), (1, 16, 72), (7, 3, 8), (50, 1, 12), (100, 5, 20), (33, 12, 64), (65, 16, 72),
     (40, 16, 80), (30, 16, 96), (20, 8, 128), (9, 3, 256), (5, 2, 36), (11, 7, 100))]
    + [rotation(40, 3, d, s, a) for s, a in ((1, 0), (1, 1)) for d in (2, 6, 10, 30, 34, 66)]  # not a multiple of 4
    # one axis only, uneven shares, frequencies that alternate between the axes, positions that start at 1 and large ones
    + [rotation(60, 4, 64, s, a, split=x) for s, a in LAYOUTS for x in (0, 1, 5, 17, 31, 32)]
    + [rotation(60, 16, 64, s, a, mixed=1) for s, a in LAYOUTS] + [rotation(500, 12, 72, s, a, offset=1, columns=23) for s, a in LAYOUTS]
    + [rotation(3000, 2, 64, s, a, columns=1500, offset=o, base=b) for s, a in LAYOUTS for o, b in ((0, 100.0), (30000, 10000.0))]
    + [rotation(4096, 16, 72, columns=64), rotation(2304, 16, 96, 2, 1, offset=1, columns=48)]
    # sizes on each side of the tiles
    + [attention(n, 2, d) for d in (64, 72, 96, 128) for n in (1, 2, 5, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 97, 127, 128, 129, 145, 257, 700)]
    + [attention(n, 3, d) for d in DIMS for n in (1, 37, 200)]
    + [attention(150, h, d) for h in (1, 5, 6, 7, 16, 32) for d in (64, 72)]
    # padding, windows of a grid, any ranges
    + [attention(n, 2, d, PADDED, w) for d in (64, 72, 120) for n, w in ((40, 1), (40, 39), (200, 64), (200, 65), (200, 100), (300, 299), (300, 300), (20, 0))]
    + [attention(n, 2, d, WINDOWS, w, c) for d in (64, 80, 96, 128) for n, w, c in ((576, 8, 24), (576, 7, 24), (600, 14, 25), (1000, 1, 40), (330, 3, 33), (1200, 32, 48))]
    + [attention(n, 3, d, ANY, w) for d in (32, 64, 72, 98) for n, w in ((10, 4), (100, 1), (100, 30), (333, 100), (500, 500), (900, 40))]
    # flat weights, nearly one-hot weights with near-ties, logits that rise or fall along the rows
    + [attention(1500, 1, d, spread=s, trend=r) for d in (72, 128) for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200), (0.01, 5))]
    + [attention(800, 2, 72, WINDOWS, 9, 32, spread=s, trend=r) for s, r in ((0.01, 0), (40, 0), (1, 300), (1, -300))]
    + [attention(300, 2, 64, scale=s) for s in (1.0, 0.02)]
    # few channels and nearly equal weights: here numbers of 16 or 17 bits instead of 24 show
    + [attention(n, 32, d, spread=0.03) for d in (2, 4, 10, 24, 36) for n in (1, 3, 6, 17, 40, 100)]
    + [attention(120, 32, d, WINDOWS, 3, 12, spread=0.03) for d in (2, 10, 36)]
    + [attention(10000, 1, 16, spread=0.01), attention(4000, 1, 98, spread=0.01)]
    # sizes of real models
    + [attention(1216, 16, 72, spread=4), attention(2304, 4, 64, spread=4)]
)  # fmt: skip

# 16 heads of 72 channels (Qwen3-VL and others with SigLIP's shape), 12 of 64, and 16 of 96 in windows of 32 x 32 patches. The float64
# reference takes far longer than the kernels, which limits the sizes.
BENCH = [rotation(1024, 16, 72, columns=32), rotation(4096, 16, 72, columns=64), rotation(4096, 12, 64, 2, 0, columns=64),
         rotation(2304, 16, 96, 2, 1, columns=48, offset=1)] + [
    attention(256, 16, 72), attention(1024, 16, 72), attention(1024, 12, 64), attention(2304, 16, 72),
    attention(2304, 16, 96, WINDOWS, 32, 48), attention(1024, 16, 72, PADDED, 700)]  # fmt: skip
