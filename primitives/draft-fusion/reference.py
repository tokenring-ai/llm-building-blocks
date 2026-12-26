# SPDX-License-Identifier: MIT
"""The input of a multi-token-prediction layer, in float64: the definition of a correct result."""
import numpy as np

NVFP4, BF16 = 0, 1
EACH, ALL, MEAN = 0, 1, 2  # what `norm` normalises


def rms_norm(x, gain, eps):
    return x / np.sqrt((x**2).mean(axis=-1, keepdims=True) + eps) * gain


def weights(p, t):
    """-> We [n][k], Wh [n][k]. Nothing is rounded."""
    n, k = p["n"], p["k"]
    shape = (2, n, k) if p["separate"] else (1, n, 2 * k)
    if p["format"] == BF16:
        w = (t["W"].astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(shape)
    else:
        code = t["W"].reshape(shape[0], n, -1)
        code = np.stack([code & 15, code >> 4], axis=-1).reshape(shape)
        fp4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])[code & 7] * np.where(code & 8, -1, 1)
        s = t["scale"].astype(np.int64)
        fp8 = np.where(s < 8, s * 2.0**-9, (8 + s % 8) * 2.0 ** (s // 8 - 10))
        w = fp4 * fp8.repeat(16).reshape(shape) / t["global_scale"].reshape(-1, 1, 1)
    return (w[0], w[1]) if p["separate"] else (w[0][:, :k], w[0][:, k:])


def fuse(p, t):
    m, k, streams = p["m"], p["k"], p["streams"]
    We, Wh = weights(p, t)
    embed, hidden = t["embed"].reshape(m, 1, k), t["hidden"].reshape(m, streams, k)
    gain = t["hnorm"].reshape(-1, k)
    if p["norm"] == MEAN:
        hidden = hidden.mean(axis=1, keepdims=True)
    if p["norm"] == ALL:
        hidden = rms_norm(hidden.reshape(m, streams * k), gain.reshape(-1), p["eps"]).reshape(m, streams, k)
    else:
        hidden = rms_norm(hidden, gain, p["eps"])
    return {"y": rms_norm(embed, t["enorm"], p["eps"]) @ We.T + hidden @ Wh.T}


def gated(p, t):
    return {"y": t["embed"].reshape(-1, p["k"]) + t["gate"] * fuse(p, t)["y"][:, 0]}


OPS = {"fuse": fuse, "gated": gated}
