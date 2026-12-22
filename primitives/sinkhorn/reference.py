# SPDX-License-Identifier: MIT
"""The Sinkhorn residual in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def split(p, t):
    hc, eps = p["hc"], p["split_eps"]
    mixes, scale, base = t["mixes"], t["scale"], t["base"]
    pre = sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).reshape(-1, hc, hc)  # [token][src][dst]
    comb = np.exp(comb - comb.max(axis=2, keepdims=True))
    comb = comb / comb.sum(axis=2, keepdims=True) + eps
    comb = comb / (comb.sum(axis=1, keepdims=True) + eps)
    for _ in range(p["iters"] - 1):
        comb = comb / (comb.sum(axis=2, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=1, keepdims=True) + eps)
    return {"pre": pre, "post": post, "comb": comb.reshape(-1, hc * hc)}


def pre(p, t):
    streams = t["streams"]
    flat = streams.reshape(p["m"], -1)
    mixes = flat @ t["W"].T / np.sqrt((flat**2).mean(axis=1, keepdims=True) + p["mix_eps"])
    out = split(p, {"mixes": mixes, "scale": t["scale"], "base": t["base"]})
    z = np.einsum("ts,tsh->th", out["pre"], streams)
    out["x"] = z * t["norm"] / np.sqrt((z**2).mean(axis=1, keepdims=True) + p["rms_eps"])
    return out


def post(p, t):
    comb = t["comb"].reshape(p["m"], p["hc"], p["hc"])
    order = "tds,tsh->tdh" if p["src_minor"] else "tsd,tsh->tdh"
    return {"streams": t["post"][:, :, None] * t["y"][:, None, :] + np.einsum(order, comb, t["streams"])}


OPS = {"split": split, "pre": pre, "post": post}
