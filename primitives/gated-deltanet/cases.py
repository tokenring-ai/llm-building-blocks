# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the Gated DeltaNet recurrence."""
import numpy as np

# The largest error an implementation may have, over all cases: the relative L2 error of the worst
# token (y) or head (state). The first two implementations measured 1.4e-6 and 1.8e-6 or less. Those
# largest errors are of ALIGNED, where nothing is forgotten, so that the roundings of a hundred tokens
# add up: computing token by token in float32 gives the same. Elsewhere they are 1e-6 or less.
BOUNDS = {"delta": {"y": 2e-6, "state": 2.5e-6}}

PLAIN, RESET, ALIGNED, LONG, SCALES, FADING, LEAVING = range(7)  # what is hard about a case's inputs


def tensors(op, p, rng):
    """Random inputs of one case, float32."""
    m, nk, nv, dk, dv, kind = (p[n] for n in ("m", "nk", "nv", "dk", "dv", "kind"))
    k = rng.normal(0, 1, (m, nk, dk))
    # partly along its key: a query at right angles to everything stored reads a sum that cancels to
    # nearly nothing, where the relative error says nothing about the kernel
    q = 0.6 * k + 0.8 * rng.normal(0, 1, (m, nk, dk))
    v = rng.normal(0, 1, (m, nv, dv))
    # log decay and gate as models make them: -exp(a_log) softplus(..) and sigmoid(..)
    g = -rng.uniform(0.01, 1.0, nv) * np.logaddexp(0, rng.normal(0, 2, (m, nv)))
    beta = 1 / (1 + np.exp(-rng.normal(0, 2, (m, nv))))
    state = rng.normal(0, 0.3, (nv, dk, dv))
    if kind == RESET:  # tokens that wipe the state among tokens that keep it: running sums of g lose the small ones
        g = np.where(rng.random((m, nv)) < 0.2, -rng.choice([30.0, 300.0, 3000.0], (m, nv)), g * 0.01)
    elif kind == ALIGNED:  # nearly equal keys, fully written: v - k^T S cancels and the chunk's system is far from I
        k = rng.normal(0, 1, (1, nk, dk)) + 0.01 * k
        v = rng.normal(0, 1, (1, nv, dv)) + 0.1 * v
        beta, g = 1 - 0.001 * beta, 0.001 * g
    elif kind == LONG:  # nothing is forgotten; some gates are exactly open, shut or lossless
        g = np.where(rng.random((m, nv)) < 0.3, 0.0, 1e-5 * g)
        beta = np.where(rng.random((m, nv)) < 0.3, rng.choice([0.0, 1.0], (m, nv)), beta)
    elif kind == SCALES:  # rows and states of very different sizes; the smallest rows are where eps counts
        q, k = (x * 10 ** rng.uniform(-3, 3, (m, nk, 1)) for x in (q, k))
        if not p["l2norm"]:
            k = k / np.linalg.norm(k, axis=-1, keepdims=True) * rng.uniform(0.5, 1.1, (m, nk, 1))
        size = 10 ** rng.uniform(-6, 6, nv)
        v, state = v * size[:, None], state * size[:, None, None]
    elif kind == FADING:  # a state that decays through the subnormal numbers while new values come in
        state, g = state * 1e-30, g - 3
    elif kind == LEAVING:  # every token forgets much and adds almost nothing: what is left of the old state is the result
        g, beta = -rng.uniform(1, 4, (m, nv)), 1e-9 * beta
    if not p["l2norm"] and kind != SCALES:
        q, k = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (q, k))
    if p["fresh"]:
        state = 0 * state
    if dk < 16:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        q, k, v, state = abs(q), abs(k), abs(v), abs(state)
    t = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "state": state}
    return {n: np.ascontiguousarray(x, np.float32) for n, x in t.items()}


def case(m, nk=2, nv=4, dk=128, dv=128, **p):
    """`piece`: the tokens arrive in calls of this many, each continuing the state of the last (0: one
    call). The result has to be the same. `periodic`, `l2norm` and `eps` are the operation's own."""
    return "delta", {"m": m, "nk": nk, "nv": nv, "dk": dk, "dv": dv, "piece": 0, "fresh": 0, "kind": PLAIN,
                     "periodic": 0, "l2norm": 1, "eps": 1e-6, **p}  # fmt: skip


TESTS = (
    [case(m) for m in (*range(1, 18), 31, 32, 33, 64, 100, 257)]
    + [case(m, piece=n) for m, n in ((5, 1), (16, 3), (33, 16), (100, 17), (100, 33), (150, 128))]
    + [case(m, kind=k, l2norm=n) for k in range(1, 6) for n in (0, 1) for m in (1, 7, 8, 9, 100)]  # the CUDA kernel changes at 8
    + [case(m, fresh=1) for m in (1, 40)]
    + [case(m, l2norm=0) for m in (1, 40)]
    + [case(m, nk=n, nv=n * r, periodic=o) for m in (2, 35) for n, r in ((1, 1), (1, 3), (3, 2), (5, 1)) for o in (0, 1)]
    + [case(m, nk=16, nv=nv) for m in (1, 48) for nv in (16, 32, 64)]
    + [case(1500, nk=1, nv=2, kind=k) for k in (PLAIN, LONG)]
    + [case(600, nk=1, nv=2, kind=ALIGNED, piece=n) for n in (0, 1)]  # an exp that errs to one side adds up
    + [case(m, dk=dk, dv=dv) for m in (1, 2, 3, 6, 21) for dk, dv in ((1, 1), (4, 16), (7, 5), (64, 96), (33, 130), (96, 64))]
    + [case(m, kind=LEAVING, l2norm=n) for n in (0, 1) for m in (1, 2, 7, 8, 9, 16, 17)]
)

BENCH_PARAMS = ("m", "nk", "nv")  # recorded with the times
BENCH = [case(m, nk=16, nv=32) for m in (1, 16, 64, 512)]
