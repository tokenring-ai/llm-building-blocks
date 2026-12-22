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


OPS = {"delta": delta}
