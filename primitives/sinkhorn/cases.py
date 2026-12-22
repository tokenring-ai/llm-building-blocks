# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the Sinkhorn residual."""
import numpy as np

# The largest error an implementation may have, over all cases: the relative L2 error of the worst
# token, by output. The same for every implementation. 1e-6 is about 8 float32 roundings; the first
# two implementations measured 4e-7 or less.
BOUNDS = {
    "split": {"pre": 1e-6, "post": 1e-6, "comb": 1e-6},
    "pre": {"x": 1e-6, "pre": 1e-6, "post": 1e-6, "comb": 1e-6},
    "post": {"streams": 1e-6},
}

EPS = {"split_eps": 1e-6, "mix_eps": 1e-6, "rms_eps": 1e-6}


def tensors(op, p, rng):
    """Random inputs of one case, float32."""
    m, hc = p["m"], p["hc"]
    r = 2 * hc + hc * hc
    # `spread` widens the logits of the mixing matrix: near-permutations are the hard case
    scale = np.array([1.0, 1.0, p.get("spread", 1.0)])
    base = rng.normal(0, 0.5, r)
    if op == "split":
        t = {"mixes": rng.normal(0, 1, (m, r)), "scale": scale, "base": base}
    elif op == "pre":
        h = p["h"]
        t = {
            "streams": rng.normal(0, 1, (m, hc, h)) * np.exp(rng.normal(0, 1, (m, 1, 1))),
            "W": rng.normal(0, 1 / np.sqrt(hc * h), (r, hc * h)),
            "scale": scale,
            "base": base,
            "norm": rng.uniform(0.2, 2.0, h),
        }
    else:
        h = p["h"]
        t = {
            "streams": rng.normal(0, 1, (m, hc, h)),
            "y": rng.normal(0, 1, (m, h)),
            "post": rng.uniform(0, 2, (m, hc)),
            "comb": rng.dirichlet(np.ones(hc), (m, hc)).reshape(m, hc * hc),
        }
        if h < 16:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
            t["streams"], t["y"] = abs(t["streams"]), abs(t["y"])
    return {k: v.astype(np.float32) for k, v in t.items()}


def case(op, **p):
    if op != "post":
        p = {"iters": 20, "spread": 1.0, **{k: EPS[k] for k in (["split_eps"] if op == "split" else EPS)}, **p}
    else:
        p = {"src_minor": 0, **p}
    return op, p


TESTS = (
    [case("split", m=m, hc=hc) for hc in range(1, 9) for m in (1, 65)]
    + [case("split", m=33, hc=hc, iters=i, spread=s) for hc in (2, 4) for i in (1, 2, 20) for s in (0.1, 8.0)]
    + [case("pre", m=m, hc=hc, h=h) for hc in range(1, 9) for m, h in ((1, 4), (3, 132), (5, 1024))]
    + [case("pre", m=m, hc=4, h=h) for m, h in ((1, 4096), (17, 4096), (2, 5120), (3, 7))]
    # Many tokens with a width hc * h that is no multiple of a tile's
    + [case("pre", m=m, hc=hc, h=h) for hc in range(1, 9) for m, h in ((16, 132), (39, 1024))]
    + [case("post", m=m, hc=hc, h=h) for hc in range(1, 9) for m, h in ((1, 1), (3, 130), (5, 1024))]
    + [case("post", m=3, hc=hc, h=4096, src_minor=s) for hc in (2, 3, 4) for s in (0, 1)]
)

BENCH = [case(op, m=m, hc=4, h=4096) for op in ("pre", "post") for m in (1, 16, 256)] + [
    case("split", m=m, hc=4) for m in (1, 16, 256)
]
