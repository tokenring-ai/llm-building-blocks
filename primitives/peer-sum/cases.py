# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the sum over two GPUs."""
import numpy as np

BOUNDS = {"sum": {"y": 0}}  # elements that differ from the only right answer


def errors(op, p, inputs, got, want):
    """The number of elements, on both cards, whose bits differ. An element that was not written is NaN and counts."""
    return {"y": float((got["y"].view(np.uint32) != want["y"].astype(np.float32).view(np.uint32)).sum())}


def wild(rng, count):
    """Pairs of finite numbers of every size, and of four kinds that a careless sum gets wrong."""
    bits = rng.integers(0, 2**32, (2, count), dtype=np.uint32)
    bits = np.where(bits >> 23 & 255 == 255, bits ^ 1 << 23, bits).astype(np.uint32)  # neither infinite nor NaN
    a, b = bits.view(np.float32)
    kind = rng.integers(0, 6, count)
    with np.errstate(over="ignore"):
        tie = np.nan_to_num(np.spacing(a) / 2, posinf=0, neginf=0)  # half of a's last bit
    near = (-a.astype(np.float64) * rng.uniform(0.5, 1.0, count)).astype(np.float32)
    b = np.select([kind == 1, kind == 2, kind == 3, kind == 4], [near, -a, tie, a], b)  # cancel, zero, tie, double
    return np.stack([a, b])


def tensors(op, p, rng):
    n, rounds = p["n"], p["rounds"]
    size = rng.integers(1, n + 1, rounds) if p["mixed"] else np.full(rounds, n)
    size[rounds // 2] = n
    count = int(size.sum())
    x = wild(rng, count) if p["wild"] else rng.normal(0, 1, (2, count))
    return {"len": size.astype(np.int32), "x": x.astype(np.float32)}


def case(**p):
    return "sum", {"rounds": 1, "mixed": 0, "wild": 0, "in_place": 0, "far": 0, "wait": 0, **p}


# Sizes on each side of a vector (4), of one in each of 16 blocks (64), of a block's threads (256), of 16 blocks of 256
# threads with one value or one vector each (4096, 16384) and of 188 blocks (48128)
EDGES = [k + d for k in (4, 64, 256, 4096, 16384, 48128) for d in (-1, 0, 1)]

TESTS = (
    [case(n=n, rounds=3, wild=n % 2) for n in [1, 2] + EDGES]
    + [case(n=n, rounds=5) for n in (2560, 100_003, 1_000_003)]
    # Beyond one buffer of 2 Mi values
    + [case(n=n, rounds=3) for n in (2**21 - 1, 2**21, 2**21 + 1, 2**22 + 5)]
    # Many exchanges, all different: an old, swapped or half-written buffer shows
    + [case(n=n, rounds=r, mixed=1, wild=1, in_place=i, wait=w)
       for n, r in ((7, 512), (3000, 512), (70_000, 64)) for i in (0, 1) for w in (0, 1)]
    + [case(n=n, rounds=r, in_place=i) for n, r in ((2048, 512), (65_536, 64), (1_000_003, 8)) for i in (0, 1)]
    + [case(n=n, rounds=r, mixed=1, far=1) for n, r in ((20_000, 256), (1_000_003, 8))]
)

BENCH_PARAMS = ("n", "wait")
BENCH = [case(n=n, wait=w) for w in (0, 1) for n in (2048, 8192, 32768, 524_288, 8_388_608)]
