# SPDX-License-Identifier: MIT
"""Kimi Delta Attention's recurrence in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def scan(p, t):
    q, k, v, g, beta = t["q"], t["k"], t["v"], t["g"], t["beta"]
    q = q / np.sqrt((q**2).sum(axis=2, keepdims=True) + p["qk_eps"]) / np.sqrt(p["dk"])
    k = k / np.sqrt((k**2).sum(axis=2, keepdims=True) + p["qk_eps"])
    S = t["state"].copy()  # [head][key channel][value channel]
    y = np.zeros_like(v)
    for i in range(p["m"]):
        S = S * np.exp(g[i])[:, :, None]
        delta = beta[i][:, None] * (v[i] - np.einsum("hkv,hk->hv", S, k[i]))
        S = S + np.einsum("hk,hv->hkv", k[i], delta)
        y[i] = np.einsum("hkv,hk->hv", S, q[i])
    return {"y": y, "state": S}


OPS = {"scan": scan}
