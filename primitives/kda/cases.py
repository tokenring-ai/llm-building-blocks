# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of Kimi Delta Attention's recurrence."""
import numpy as np

# The largest error an implementation may have, over all cases: the relative L2 error of the worst
# token (y) or head (state). The same for every implementation. The formulas as they are written, with
# every step rounded to float32, reach 2.3e-6 (y) and 1.3e-6 (state) on these cases; the first two
# implementations 1.3e-6 and 1.3e-6. The bounds are those of plain float32 and a small margin. Two
# cases set them: a token that reads almost nothing back, so that its output is a small difference of
# large terms (y), and one token repeated 65 times into a state that forgets almost nothing, where the
# same rounding is made every time (state). Most cases are below 5e-7.
BOUNDS = {"scan": {"y": 3e-6, "state": 2e-6}}


def tensors(op, p, rng):
    """Random inputs of one case, float32, distributed as in a model: q, k and v come out of a SiLU."""
    m, heads, dk, dv = p["m"], p["heads"], p["dk"], p["dv"]

    def silu(shape):
        z = rng.normal(0, 1, shape)
        return z / (1 + np.exp(-z))

    t = {
        "q": silu((m, heads, dk)),
        "k": silu((m, heads, dk)),
        "v": silu((m, heads, dv)),
        # `lower` < g < 0: near 0 the state remembers everything, at -120 exp(g) underflows
        "g": p["lower"] / (1 + np.exp(-rng.normal(0, 2, (m, heads, dk)))),
        "beta": 1 / (1 + np.exp(-rng.normal(0, 2, (m, heads)))),
        "state": rng.normal(0, 0.3, (heads, dk, dv)),
    }
    if p["repeat"]:  # one token over and over: v - S^T k cancels
        for name in ("q", "k", "v", "g", "beta"):
            t[name][:] = t[name][:1]
    if m > 4:  # a token with nothing in it: the epsilon is all there is to divide by
        t["q"][3] = t["k"][3] = 0
    if min(dk, dv) < 16:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        t = {name: x if name == "g" else abs(x) for name, x in t.items()}
    return {name: x.astype(np.float32) for name, x in t.items()}


def case(m, heads=32, dk=128, dv=128, chunk=None, lower=-5.0, repeat=0, qk_eps=1e-6):
    return "scan", {"m": m, "heads": heads, "dk": dk, "dv": dv, "qk_eps": qk_eps,
                    "chunk": chunk or m, "lower": lower, "repeat": repeat}  # fmt: skip


TESTS = (
    [case(m, heads=3, dk=d, dv=d) for d in (1, 2, 15, 16, 17, 31, 32, 33, 64, 96, 100, 128, 200, 256) for m in (1, 7)]
    + [case(5, heads=2, dk=dk, dv=dv) for dk, dv in ((128, 1), (128, 48), (1, 128), (64, 130), (256, 64), (48, 300))]
    + [case(m, heads=2) for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 65)]
    + [case(33, heads=2, chunk=c) for c in (1, 2, 5, 32)]
    + [case(65, heads=2, dk=64, dv=64, chunk=c, lower=g, repeat=r)
       for c in (65, 7) for g in (0.0, -1e-3, -5.0, -120.0) for r in (0, 1)]
    + [case(9, heads=2, qk_eps=1e-5), case(1), case(16), case(512, heads=1, lower=-1e-3)]
)  # fmt: skip

# Kimi Linear 48B's layer: 32 heads of 128 x 128.
BENCH = [case(m) for m in (1, 16, 256)]
BENCH_PARAMS = ("m", "heads", "dk", "dv")
