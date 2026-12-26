# SPDX-License-Identifier: MIT
"""The sum of two cards' partial results. The inputs come as float64, in which the sum of two float32 numbers, rounded once
more to float32, is the correctly rounded float32 sum: 53 bits are more than the 2 * 24 + 2 that this needs."""
import numpy as np


def total(p, t):
    x = t["x"]
    with np.errstate(over="ignore"):  # beyond float32's range the sum is infinite
        y = (x[0] + x[1]).astype(np.float32)
    return {"y": np.stack([y, y])}


OPS = {"sum": total}
