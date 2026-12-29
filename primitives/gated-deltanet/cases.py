# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the Gated DeltaNet recurrence."""
import numpy as np

# The largest error an implementation may have, over all cases: the relative L2 error of the worst
# token (y) or head (state). The first two implementations measured 1.4e-6 and 1.8e-6 or less. Those
# largest errors are of ALIGNED, where nothing is forgotten, so that the roundings of a hundred tokens
# add up: computing token by token in float32 gives the same. Elsewhere they are 1e-6 or less.
# `step`: the same formulas token by token in float32 gave 9.4e-7 and 1.2e-6 over the tests. The history is a copy.
BOUNDS = {"delta": {"y": 2e-6, "state": 2.5e-6}, "step": {"out": 2e-6, "state": 2.5e-6, "history": 0.0}}

PLAIN, RESET, ALIGNED, LONG, SCALES, FADING, LEAVING, HUGE = range(8)  # what is hard about a case's inputs


def step_tensors(p, rng):
    """The same kinds of difficulty, made with what the input projections deliver."""
    n, m, nk, nv, dk, dv, taps, kind = (p[i] for i in ("n", "m", "nk", "nv", "dk", "dv", "taps", "kind"))
    keys, c = nk * dk, 2 * nk * dk + nv * dv
    x = rng.normal(0, 1, (n, taps - 1 + m, c))
    if kind == ALIGNED:  # nearly the same token again and again
        x = rng.normal(0, 1, (n, 1, c)) + 0.01 * x
    x[:, :, :keys] = 0.8 * x[:, :, keys : 2 * keys] + 0.6 * x[:, :, :keys]  # queries partly along the keys, as for `delta`
    conv = rng.normal(0, 0.3, (c, taps))
    conv[:, -1] += 1
    conv[:keys] = conv[keys : 2 * keys]
    alpha, b = rng.normal(0, 2, (n, m, nv)), rng.normal(0, 2, (n, m, nv))
    a, dt = -np.exp(rng.uniform(np.log(0.01), np.log(16), nv)), rng.normal(-3, 1, nv)
    z, norm = rng.normal(0, 2, (n, m, nv, dv)), rng.normal(1, 0.3, dv)
    state = rng.normal(0, 0.05, (n, nv, dk, dv))
    if kind == RESET:
        alpha = np.where(rng.random((n, m, nv)) < 0.2, rng.choice([30.0, 300.0], (n, m, nv)), alpha - 6)
    elif kind == ALIGNED:  # fully written, almost nothing forgotten
        alpha, b = alpha - 9, b + 9
    elif kind == LONG:  # gates that are open, shut or lossless to the last bit of a float32
        alpha = np.where(rng.random((n, m, nv)) < 0.3, -200.0, alpha - 9)
        b = np.where(rng.random((n, m, nv)) < 0.3, rng.choice([-200.0, 200.0], (n, m, nv)), b)
    elif kind == SCALES:  # keys and queries where eps counts; values and states of other sizes, down to where eps_out counts; large gates
        x[:, :, : 2 * keys] *= np.repeat(10 ** rng.uniform(-4, 1, 2 * nk), dk)
        size = 10 ** rng.uniform(-4, 1, nv)
        x[:, :, 2 * keys :] *= np.repeat(size, dv)
        state *= size[:, None, None]
        z *= 10 ** rng.uniform(-3, 1.5, (n, m, nv, 1))
    if p["fresh"]:
        state, x[:, : taps - 1] = 0 * state, 0
    t = {"qkv": x[:, taps - 1 :], "history": x[:, : taps - 1], "conv": conv, "alpha": alpha, "b": b, "a": a, "dt": dt, "z": z, "norm": norm, "state": state}
    if dk < 16:  # see below
        t = {i: v if i in ("alpha", "b", "a", "dt") else abs(v) for i, v in t.items()}
    return {i: np.ascontiguousarray(v, np.float32) for i, v in t.items()}


def tensors(op, p, rng):
    """Random inputs of one case, float32."""
    if op == "step":
        return step_tensors(p, rng)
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
    elif kind == HUGE:  # an entry of the query that meets only zeros must not take the digits of the others
        k[:, :, 5], q[:, :, 5], state[:, 5] = 0, 1e4, 0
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


def step(m=1, n=1, nk=2, nv=4, dk=128, dv=128, **p):
    """`n` sequences with `m` new tokens each; `piece` as above."""
    return "step", {"m": m, "n": n, "nk": nk, "nv": nv, "dk": dk, "dv": dv, "taps": 4, "piece": 0, "fresh": 0, "kind": PLAIN, "periodic": 0,
                    "eps": 1e-6, "eps_out": 1e-6, **p}  # fmt: skip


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
    + [case(m, kind=HUGE, l2norm=n) for n in (0, 1) for m in (1, 7, 16, 64, 130)]
    # the joined step
    + [step(m, n) for m, n in ((1, 1), (1, 2), (1, 3), (1, 5), (1, 16), (2, 1), (3, 2), (4, 1), (5, 3), (8, 1), (17, 2), (33, 1))]
    + [step(m, n, piece=c) for m, n, c in ((5, 1, 1), (4, 3, 1), (9, 2, 4), (40, 1, 17))]
    + [step(m, n, kind=k) for k in (RESET, ALIGNED, LONG, SCALES) for m, n in ((1, 1), (1, 4), (3, 2), (7, 1), (20, 1))]
    + [step(m, n, fresh=1) for m, n in ((1, 1), (1, 3), (6, 2))]
    + [step(m, s, nk=n, nv=n * r, periodic=o) for m, s in ((1, 1), (1, 2), (3, 2)) for n, r in ((1, 1), (1, 3), (3, 2), (5, 1)) for o in (0, 1)]
    + [step(m, n, nk=16, nv=nv) for nv in (16, 32, 64) for m, n in ((1, 1), (2, 2))]
    # so many heads that a GPU starts the value heads of one key head at different times: one may not move the history on before all have read it
    + [step(m, m, nk=256, nv=512, periodic=1) for m in (1, 2)]
    + [step(600, nk=1, nv=2, kind=ALIGNED, piece=1)]  # one token a call, as in decoding, and nothing is forgotten
    + [step(200, 2, nk=1, nv=2, kind=k, piece=1) for k in (PLAIN, LONG)]
    + [step(m, n, eps_out=1e-5, kind=SCALES) for m, n in ((1, 1), (2, 3))]
    + [step(m, dk=dk, dv=dv, taps=taps) for m in (1, 3, 18) for dk, dv, taps in ((4, 16, 4), (7, 5, 2), (64, 96, 3), (33, 130, 4))]
)

BENCH_PARAMS = ("m", "n", "nk", "nv")  # recorded with the times
BENCH = [case(m, nk=16, nv=32) for m in (1, 16, 64, 512)]
# One layer of Qwen3-Next-80B: a token for one sequence, for several, and a draft of a few tokens to check
BENCH += [step(m, n, nk=16, nv=32) for m, n in ((1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (4, 1), (8, 1))]
