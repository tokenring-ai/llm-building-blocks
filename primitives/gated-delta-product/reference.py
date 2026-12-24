# SPDX-License-Identifier: MIT
"""The Gated Delta Product recurrence in float64: slow, plain, and the definition of a correct result."""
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
    y = np.empty((p["m"], p["nv"], p["dv"]))
    for i in range(p["m"]):
        S = S * np.exp(t["g"][i])[:, None, None]  # once a token
        for r in range(p["nh"]):
            kr = k[i, key, r]  # [nv][dk]
            read = np.einsum("hk,hkv->hv", kr, S)
            d = t["beta"][i, :, r, None] * (t["v"][i, :, r] - read)
            S = S + kr[:, :, None] * d[:, None, :]
        y[i] = np.einsum("hk,hkv->hv", q[i, key], S)  # once a token
    return {"y": y, "state": S}


OPS = {"delta": delta}
