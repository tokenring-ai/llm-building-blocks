# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the comparison of the per-layer embeddings."""
import numpy as np

BOUNDS = {"inputs": {"inputs": 3e-7}, "gate": {"a": 2e-7}, "add": {"x": 2.5e-7}}
BENCH_PARAMS = ("m", "layers", "dim", "h")  # the parameters shown with a benchmark


def worst(got, want, size):
    """The largest error of a row: its norm against the norm of the terms the row was added up from."""
    got = got.astype(np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    norm = lambda v: np.linalg.norm(v, axis=-1)  # noqa: E731
    return float((norm(got - want) / np.maximum(norm(size), np.finfo(np.float32).tiny)).max())


def errors(op, p, inputs, got, want):
    t = {k: v.astype(np.float64) for k, v in inputs.items()}
    if op == "gate":
        return {"a": worst(got["a"], want["a"], t["a"] * t["inputs"][:, p["layer"]])}
    if op == "add":
        old = abs(t["x"] * p["scale"])
        return {"x": worst(got["x"], want["x"], old + abs(want["x"] - t["x"] * p["scale"]))}
    table = abs(t["rows"]) * np.sqrt(p["dim"] / 2) if p["table"] else 0
    signed = t["rows"] * np.sqrt(p["dim"] / 2) if p["table"] else 0
    return {"inputs": worst(got["inputs"], want["inputs"], table + abs(want["inputs"] - signed))}


def tensors(op, p, rng):
    """`spread`: how much rows differ in size (a power of e). `peak`: one number in 100 is this many times larger."""

    def rows(*shape):
        v = rng.normal(0, 1, shape) * np.exp(rng.normal(0, p["spread"], (*shape[:-1], 1)))
        v[rng.random(shape) < 0.01] *= p["peak"]
        return v.astype(np.float32)

    def gains(n):
        return (rng.uniform(0.2, 2.0, n) * rng.choice([1, -1], n, p=[0.9, 0.1])).astype(np.float32)

    if op == "inputs":
        shape = (p["m"], p["layers"], p["dim"])
        t = {"projected": rows(*shape) * np.float32(p["hidden"] ** 0.5), "gain": gains(p["dim"])}
        t["projected"][rng.random(shape[:2]) < 0.05] = 0
        return t | ({"rows": rows(*shape) / np.float32(p["dim"] ** 0.5)} if p["table"] else {})
    if op == "gate":
        return {"a": rows(p["m"], p["dim"]) * 2, "inputs": rows(p["m"], p["layers"], p["dim"])}
    y = rows(p["m"], p["h"])
    y[rng.random(p["m"]) < 0.05] = 0
    return {"x": rows(p["m"], p["h"]), "y": y, "norm": gains(p["h"])}


def shape(spread=1.0, peak=1.0):
    return {"spread": spread, "peak": peak}


def inputs(m, layers=35, dim=256, hidden=1536, eps=1e-6, table=1, **kind):
    return "inputs", {"m": m, "layers": layers, "dim": dim, "hidden": hidden, "eps": eps, "table": table, **shape(**kind)}


def gate(m, layers=35, dim=256, layer=None, **kind):
    return "gate", {"m": m, "layers": layers, "dim": dim, "layer": layers // 2 if layer is None else layer, **shape(**kind)}


def add(m, h=1536, eps=1e-6, scale=1.0, **kind):
    return "add", {"m": m, "h": h, "eps": eps, "scale": scale, **shape(**kind)}


KINDS = ({"spread": 4.0}, {"peak": 1000.0}, {"spread": 0.1, "peak": 1e5}, {"spread": 8.0})
TESTS = (
    [inputs(m, table=t) for m in (1, 2, 9, 64) for t in (0, 1)]
    + [inputs(3, 5, dim, table=t) for dim in (1, 2, 4, 15, 16, 17, 60, 100, 128, 252, 255, 257, 260, 512, 1000, 1024, 2048, 4100, 8200, 20000) for t in (0, 1)]
    + [inputs(700, 2, 24), inputs(1, 1, 256), inputs(5, 48, 64, hidden=2560, eps=1e-2)] + [inputs(6, 7, 128, table=t, **k) for k in KINDS for t in (0, 1)]
    + [gate(m, layer=l) for m in (1, 2, 9, 64, 300) for l in (0, 34)] + [gate(3, 5, dim) for dim in (1, 3, 4, 15, 16, 17, 100, 255, 260, 1024, 4100)]
    + [gate(4000, 2, 24), gate(2, 1, 256)] + [gate(6, 7, 128, **k) for k in KINDS]
    + [add(m, scale=s) for m in (1, 2, 9, 64, 300) for s in (1.0, 0.7)]
    + [add(3, h) for h in (1, 3, 4, 15, 16, 17, 33, 64, 100, 127, 1000, 1024, 1025, 2048, 2560, 3000, 4096, 4097, 4100, 5120, 8192, 8200, 12000, 16384, 20000)]
    + [add(2000, 20)] + [add(6, 1001, **k) for k in KINDS] + [add(6, 1536, eps=1e-2, **k) for k in KINDS]
)  # fmt: skip
BENCH = [f(m) for f in (inputs, gate, add) for m in (1, 16, 256, 1024) if f is not inputs or m < 1024]
