# SPDX-License-Identifier: MIT
"""The Gated DeltaNet recurrence in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def unit(x, eps):
    return x / np.sqrt((x**2).sum(axis=-1, keepdims=True) + eps)


def delta(p, t):
    q, k = t["q"], t["k"]
    if p["l2norm"]:
        q, k = unit(q, p["eps"]), unit(k, p["eps"])
    q = q / np.sqrt(p["dk"])
    heads = np.arange(p["nv"])
    key = heads % p["nk"] if p["periodic"] else heads // (p["nv"] // p["nk"])  # the key head of each value head
    S = t["state"].copy()
    y = np.empty_like(t["v"])
    for i in range(p["m"]):
        qi, ki = q[i, key], k[i, key]  # [nv][dk]
        S = S * np.exp(t["g"][i])[:, None, None]
        read = np.einsum("hk,hkv->hv", ki, S)
        d = t["beta"][i][:, None] * (t["v"][i] - read)
        S = S + ki[:, :, None] * d[:, None, :]
        y[i] = np.einsum("hk,hkv->hv", qi, S)
    return {"y": y, "state": S}


def silu(x):
    return x / (1 + np.exp(np.minimum(-x, 700)))  # 700: float64's end


def step(p, t):
    """Everything between a layer's input projections and its output projection, for `n` sequences of `m` tokens each."""
    n, m, nk, nv, dk, dv, taps = (p[i] for i in ("n", "m", "nk", "nv", "dk", "dv", "taps"))
    beta = 1 / (1 + np.exp(-t["b"]))
    g = t["a"] * np.logaddexp(0, t["alpha"] + t["dt"])
    y, state, history = [], [], []
    for s in range(n):
        rows = np.concatenate([t["history"][s], t["qkv"][s]])  # row taps - 1 + i is token i
        x = silu(sum(t["conv"][:, i] * rows[i : i + m] for i in range(taps)))
        q, k, v = np.split(x, [nk * dk, 2 * nk * dk], axis=1)
        tokens = {"q": q.reshape(m, nk, dk), "k": k.reshape(m, nk, dk), "v": v.reshape(m, nv, dv), "g": g[s], "beta": beta[s], "state": t["state"][s]}
        out = delta({**p, "l2norm": 1}, tokens)
        y.append(out["y"]), state.append(out["state"]), history.append(rows[m:])
    y = np.stack(y)
    out = y / np.sqrt((y**2).mean(axis=-1, keepdims=True) + p["eps_out"]) * t["norm"] * silu(t["z"])
    # The first axis is what an error is taken over: a head of a token, a head's state, a sequence's row of the history.
    return {"out": out.reshape(-1, dv), "state": np.stack(state).reshape(-1, dk, dv), "history": np.concatenate(history).astype(np.float32)}


OPS = {"delta": delta, "step": step}
