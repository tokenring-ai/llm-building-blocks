# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the Gated Delta Product recurrence."""
import numpy as np

# The largest error an implementation may have, over all cases: the relative L2 error of the worst token
# (y) or head (state). Plain float32, token by token as the formulas are written, measured up to 1.4e-6
# and 2.5e-6; the first three implementations 2.1e-6 and 2.3e-6. Those are 1500 tokens of REFLECT (y)
# and ALIGNED (state), where nothing is forgotten and the roundings of 4500 updates add up. Of the
# other kinds none is above 8e-7.
BOUNDS = {"delta": {"y": 2.5e-6, "state": 3e-6}}

PLAIN, RESET, ALIGNED, LONG, SCALES, FADING, REFLECT = range(7)  # what is hard about a case's inputs


def tensors(op, p, rng):
    """Random inputs of one case, float32."""
    m, nk, nv, nh, dk, dv, kind = (p[n] for n in ("m", "nk", "nv", "nh", "dk", "dv", "kind"))
    k = rng.normal(0, 1, (m, nk, nh, dk))
    if kind == ALIGNED:  # nearly equal, in a token and from token to token
        k = rng.normal(0, 1, (1, nk, 1, dk)) + 0.01 * k
    # partly along its last key: a query at right angles to everything stored reads a sum that cancels to
    # nearly nothing, where the relative error says nothing about the kernel
    q = 0.6 * k[:, :, -1] + 0.8 * rng.normal(0, 1, (m, nk, dk))
    v = rng.normal(0, 1, (m, nv, nh, dv))
    # log decay and gates as models make them: -exp(a_log) softplus(..) and sigmoid(..)
    g = -rng.uniform(0.01, 1.0, nv) * np.logaddexp(0, rng.normal(0, 2, (m, nv)))
    beta = 1 / (1 + np.exp(-rng.normal(0, 2, (m, nv, nh))))
    state = rng.normal(0, 0.3, (nv, dk, dv))
    if kind == RESET:  # tokens that wipe the state among tokens that keep it: running sums of g lose the small ones
        g = np.where(rng.random((m, nv)) < 0.2, -rng.choice([30.0, 300.0, 3000.0], (m, nv)), g * 0.01)
    elif kind == ALIGNED:  # and fully written: v - S^T k cancels, and a block's system is far from I
        v = rng.normal(0, 1, (1, nv, 1, dv)) + 0.1 * v
        beta, g = 1 - 0.001 * beta, 0.001 * g
    elif kind == LONG:  # nothing is forgotten; some gates are exactly open, shut or lossless
        g = np.where(rng.random((m, nv)) < 0.3, 0.0, 1e-5 * g)
        beta = np.where(rng.random((m, nv, nh)) < 0.3, rng.choice([0.0, 1.0], (m, nv, nh)), beta)
    elif kind == SCALES:  # rows and states of very different sizes; the smallest rows are where eps counts
        q = q * 10 ** rng.uniform(-3, 3, (m, nk, 1))
        k = k * 10 ** rng.uniform(-3, 3, (m, nk, nh, 1))
        if not p["l2norm"]:
            k = k / np.linalg.norm(k, axis=-1, keepdims=True) * rng.uniform(0.5, 1.1, (m, nk, nh, 1))
        size = 10 ** rng.uniform(-6, 6, nv)
        v, state = v * size[:, None, None], state * size[:, None, None]
    elif kind == FADING:  # a state that decays through the subnormal numbers while new values come in
        state, g = state * 1e-30, g - 3
    elif kind == REFLECT:  # beta up to 2, where I - beta k k^T is a reflection and keeps everything
        beta, g = np.where(rng.random((m, nv, nh)) < 0.5, 2.0, 2 * beta), 1e-3 * g
    if not p["l2norm"] and kind != SCALES:
        q, k = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (q, k))
    if p["fresh"]:
        state = 0 * state
    if min(dk, dv) < 16:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        q, k, v, state = abs(q), abs(k), abs(v), abs(state)
    t = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "state": state}
    return {n: np.ascontiguousarray(x, np.float32) for n, x in t.items()}


def case(m, nk=3, nv=3, nh=3, dk=128, dv=64, **p):
    """`piece`: the tokens arrive in calls of this many, each continuing the state of the last (0: one
    call). The result has to be the same. `periodic`, `l2norm` and `eps` are the operation's own."""
    return "delta", {"m": m, "nk": nk, "nv": nv, "nh": nh, "dk": dk, "dv": dv, "piece": 0, "fresh": 0, "kind": PLAIN,
                     "periodic": 0, "l2norm": 1, "eps": 1e-6, **p}  # fmt: skip


TESTS = (
    [case(m) for m in (*range(1, 18), 31, 32, 33, 47, 48, 49, 64, 100, 257)]
    + [case(m, nh=nh) for nh in (1, 2, 4, 5, 7) for m in (1, 2, 5, 8, 15, 16, 17, 40)]
    + [case(m, piece=n) for m, n in ((5, 1), (16, 3), (33, 16), (100, 17), (100, 33), (150, 128))]
    + [case(m, kind=k, l2norm=n) for k in range(1, 7) for n in (0, 1) for m in (1, 7, 16, 100)]
    + [case(m, kind=k, nh=nh) for k in range(1, 7) for nh in (1, 2, 4) for m in (3, 50)]
    + [case(m, fresh=1) for m in (1, 40)]
    + [case(m, l2norm=0) for m in (1, 40)]
    + [case(m, nk=n, nv=n * r, periodic=o) for m in (2, 35) for n, r in ((1, 1), (1, 3), (3, 2), (5, 1)) for o in (0, 1)]
    + [case(m, nk=n, nv=n) for m in (1, 48) for n in (24, 40)]
    + [case(m, nk=1, nv=2, kind=k) for m, k in ((1500, PLAIN), (1500, LONG), (1500, ALIGNED), (1500, REFLECT))]
    # the same as calls of one token, where a library expf loses: 1.8e-5
    + [case(1500, nk=1, nv=2, kind=ALIGNED, piece=1)]
    # and in one call, where exp and the products of 16 decays, both in float32, lose: 6.5e-6
    + [case(1500, nk=1, nv=2, kind=ALIGNED, periodic=1)]
    # more reflections than dimensions: 16 updates in one block lose, 2.7e-6 and 9.1e-6
    + [case(163, nk=1, nv=1, nh=1, dk=3, dv=8, kind=REFLECT, l2norm=0, salt=139502154),
       case(64, nk=1, nv=1, nh=1, dk=2, dv=3, kind=REFLECT, l2norm=0, salt=717692215)]
    + [case(m, nk=1, nv=1, nh=16) for m in (1, 3)]
    + [case(m, nh=nh, dk=dk, dv=dv) for m in (1, 2, 21) for nh in (1, 3)
       for dk, dv in ((1, 1), (4, 16), (7, 5), (64, 96), (33, 130), (96, 64), (128, 16), (128, 128), (128, 40), (256, 64))]
)  # fmt: skip

BENCH_PARAMS = ("m", "nk", "nv", "nh")  # recorded with the times
BENCH = [case(m, nk=24, nv=24) for m in (1, 16, 64, 512)]
