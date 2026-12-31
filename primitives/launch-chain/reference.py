# SPDX-License-Identifier: MIT
"""A chain of launches, each of which reads what the one before wrote: the definition of a correct result."""
import numpy as np


def chain(p, t):
    v = t["x"].astype(np.int64)
    at = (np.arange(len(v)) * 97 + 32) % len(v)
    for _ in range(p["launches"]):
        v = v[at] + 1
    return {"y": v.astype(np.int32)}


OPS = {"chain": chain}
