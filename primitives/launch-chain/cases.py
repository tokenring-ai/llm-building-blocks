# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the chain of launches."""
import numpy as np

BOUNDS = {"chain": {"y": 0.0}}  # integers: every one right
BENCH_PARAMS = ("groups", "launches")


def tensors(op, p, rng):
    return {"x": rng.integers(0, 1 << 30, p["groups"] * 32, dtype=np.int32)}


def case(groups, launches):
    return "chain", {"groups": groups, "launches": launches}


# Few groups keep a line in the cache of the unit that reads it next; many fill the GPU. 30,000 launches go round any queue.
TESTS = [case(g, l) for g in (1, 2, 40, 64, 1000, 1024) for l in (1, 2, 3, 200)] + [case(64, 30000), case(1024, 5000)]
BENCH = [case(g, 1000) for g in (1, 40, 640)]
