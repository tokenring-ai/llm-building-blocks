# SPDX-License-Identifier: MIT
"""The sparse attention index in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def score(p, t):
    scores = np.full((p["m"], p["n"]), -np.inf)
    for i, seen in enumerate(t["visible"]):
        for a in range(0, seen, 1024):  # a slice at a time: large temporaries are slow
            b = min(a + 1024, seen)
            dots = t["q"][i] @ t["keys"][a:b].T  # [heads][b - a]
            scores[i, a:b] = p["scale"] * (t["w"][i] @ np.maximum(dots, 0.0))
    return {"scores": scores}


def available(p, t):
    """[m][n]: the positions that may be chosen. False for NaN as well as for -infinity."""
    return (np.arange(p["n"]) < t["visible"][:, None]) & (t["scores"] > -np.inf)


def select(p, t):
    idx = np.full((p["m"], p["k"]), -1, np.int32)
    for i, may in enumerate(available(p, t)):
        positions = np.flatnonzero(may)
        best_first = positions[np.argsort(-t["scores"][i, positions], kind="stable")]
        chosen = np.sort(best_first[: p["k"]])
        idx[i, : len(chosen)] = chosen
    return {"idx": idx}


def index(p, t):
    return select(p, {**score(p, t), "visible": t["visible"]})


OPS = {"score": score, "select": select, "index": index}
