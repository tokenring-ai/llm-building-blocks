# SPDX-License-Identifier: MIT
"""The wide residual in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def rms(v, eps):
    return v / np.sqrt((v**2).mean(axis=-1, keepdims=True) + eps)


def read(p, t):
    mixed = np.einsum("ri,tih->rth", sigmoid(t["read"]), t["streams"])
    return {"x": rms(mixed, p["eps"]) * t["norm"][:, None, :]}


def write(p, t):
    keep = 1 - p["max_forget"] * sigmoid(-t["retain"])
    take = 2 * sigmoid(t["write"])
    return {"streams": keep[:, None] * t["streams"] + take[:, None] * t["y"].sum(axis=0)[:, None, :]}


def write_read(p, t):
    new = write(p, t)
    return {**new, **read(p, {**t, **new})}


def read_rows(p, t):
    return read(p, {**t, "streams": t["streams"][t["rows"]]})


OPS = {"read": read, "write": write, "write_read": write_read, "read_rows": read_rows}
