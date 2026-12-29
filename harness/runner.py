# SPDX-License-Identifier: MIT
"""Runs an implementation's shared library on a primitive's cases."""
import ctypes as C
import pathlib
import platform
import subprocess
import time
import zlib

import numpy as np

from . import manifest

DTYPES = [np.dtype(t) for t in ("float32", "int32", "uint8", "int8", "uint16", "int64")]  # as in plugin.h
ABI, OK, UNSUPPORTED, UNAVAILABLE = 2, 0, 1, 3


class Param(C.Structure):
    _fields_ = [("name", C.c_char_p), ("value", C.c_double)]


class Tensor(C.Structure):
    _fields_ = [("name", C.c_char_p), ("count", C.c_int64), ("dtype", C.c_int), ("data", C.c_void_p)]


class Case(C.Structure):
    _fields_ = [
        ("op", C.c_char_p),
        ("n_params", C.c_int),
        ("n_inputs", C.c_int),
        ("n_outputs", C.c_int),
        ("params", C.POINTER(Param)),
        ("inputs", C.POINTER(Tensor)),
        ("outputs", C.POINTER(Tensor)),
    ]


class Unsupported(Exception):
    pass


class Unavailable(Exception):
    """The machine lacks what the implementation needs."""


def blank(like):
    """An output array no correct result looks like. Reference floats of any width come back as float32."""
    if like.dtype.kind == "f":
        return np.full(like.shape, np.nan, np.float32)
    return np.full(like.shape, np.iinfo(like.dtype).max, like.dtype)


class Session:
    """One case opened in one implementation."""

    def __init__(self, library, op, params, inputs, outputs, device=0):
        """`outputs`: name -> array of the shape and type wanted, such as the reference's result.
        `device`: a GPU's number, or a tuple of them for an implementation that runs on several."""
        self.lib = C.CDLL(str(library))
        if self.lib.lbb_abi() != ABI:
            raise RuntimeError(f"{library.name} was built for another harness: build again")
        self.lib.lbb_close.argtypes = [C.c_void_p]
        self.outputs = {k: blank(v) for k, v in outputs.items()}

        def tensors(ts):
            return (Tensor * len(ts))(
                *[Tensor(k.encode(), v.size, DTYPES.index(v.dtype), v.ctypes.data) for k, v in ts.items()]
            )

        self.inputs = {k: np.ascontiguousarray(v) for k, v in inputs.items()}
        ps = (Param * len(params))(*[Param(k.encode(), v) for k, v in params.items()])
        self.case = Case(op.encode(), len(ps), len(inputs), len(self.outputs), ps, tensors(self.inputs), tensors(self.outputs))
        self.state = C.c_void_p()
        if isinstance(device, tuple):
            if len(set(device)) != len(device):
                raise ValueError(f"the same GPU twice: {device}")
            if not hasattr(self.lib, "lbb_open_devices"):
                raise RuntimeError(f"{library.name} has no lbb_open_devices, although its manifest asks for {len(device)} devices")
            self._call("lbb_open_devices", C.byref(self.case), (C.c_int * len(device))(*device), len(device), C.byref(self.state))
        else:
            self._call("lbb_open", C.byref(self.case), device, C.byref(self.state))

    def _call(self, name, *args):
        err = C.create_string_buffer(1024)
        rc = getattr(self.lib, name)(*args, err, C.c_size_t(len(err)))
        if rc != OK:
            kind = {UNSUPPORTED: Unsupported, UNAVAILABLE: Unavailable}.get(rc, RuntimeError)
            raise kind(err.value.decode(errors="replace"))

    def run(self, reps=1):
        self._call("lbb_run", self.state, reps)

    def read(self):
        self._call("lbb_read", self.state, C.byref(self.case))
        return self.outputs

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.lbb_close(self.state)


def error(got, want):
    """Floats: relative L2 error of the worst token (first axis); NaN and infinity count as infinite.
    Integers: the fraction of elements that differ, in the worst token."""
    if np.asarray(want).dtype.kind != "f":
        return float((np.asarray(got) != want).reshape(len(want), -1).mean(axis=1).max())
    got = np.asarray(got, np.float64).reshape(len(want), -1)
    want = np.asarray(want, np.float64).reshape(len(want), -1)
    if not np.isfinite(got).all():
        return float("inf")
    size = np.linalg.norm(want, axis=1)
    return float((np.linalg.norm(got - want, axis=1) / np.maximum(size, np.finfo(np.float32).tiny)).max())


def token_errors(got, want):
    """The relative L2 error of every token, of all float outputs."""
    each = [[error(g[None], w[None]) for g, w in zip(got[k], want[k])] for k in want if np.asarray(want[k]).dtype.kind == "f"]
    return np.array(each).reshape(-1)


def judge(cases, op, params, inputs, got, want):
    """Output -> error. A primitive with more than one right answer (top-k with ties) defines errors() in cases.py."""
    if hasattr(cases, "errors"):
        return cases.errors(op, params, inputs, got, want)
    return {k: error(got[k], want[k]) for k in want}


def make(cases, op, params):
    """The inputs of a case: the same on every machine and in every order of cases."""
    seed = zlib.crc32(repr((op, sorted(params.items()))).encode())
    return cases.tensors(op, params, np.random.default_rng(seed))


def reference(ref, op, params, inputs):
    return ref.OPS[op](params, {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()})


def devices_for(impl, chosen=None):
    """The `device` to open an implementation with. `chosen`: None or a tuple of one or two GPU numbers.
    One that needs a single GPU gets the first; one that needs two gets both, 0 and 1 if none was chosen."""
    if impl.devices == 1:
        return chosen[0] if chosen else 0
    if chosen and len(chosen) != 2:
        raise Unavailable("--device names one GPU")  # the others may be in use
    return chosen or (0, 1)


def test(impl, device=0):
    """Raises Unavailable if this machine cannot run the implementation.

    An operation that its manifest calls lossy is not held to the primitive's bound and never passes: its errors are
    measured, and it fails only beyond the manifest's own limits for the worst and the median token of a case. Those are
    there to catch faults, and catch only gross ones. Cases with a parameter that is among its "except" are measured and shown,
    but held to no limit other than that nothing becomes NaN or infinite."""
    cases, ref, ops = impl.module("cases"), impl.module("reference"), impl.manifest["ops"]
    lossy = impl.manifest.get("lossy", {})
    r = {"ran": 0, "refused": 0, "failures": [], "lines": [], "worst": {}, "lossy": {}, "excepted": {}}

    def note(line, failed=False):
        r["lines"].append(line)
        if failed:
            r["failures"].append(line)

    for op, params in cases.TESTS:
        if op not in ops:
            continue
        label = f"{op} " + " ".join(f"{k}={v}" for k, v in params.items())
        why = manifest.outside(ops[op], params)
        inputs = make(cases, op, params)
        want = reference(ref, op, params, inputs)
        try:
            with Session(impl.library, op, params, inputs, want, device) as s:
                if why:
                    note(f"{label}: accepted, although its manifest rules out {why}", failed=True)
                    continue
                s.run()
                got = s.read()
        except Unsupported as e:
            if why:
                r["refused"] += 1
                note(f"{label}: refused ({e})")
            else:
                note(f"{label}: refused ({e}), although its manifest allows it", failed=True)
            continue
        except RuntimeError as e:
            note(f"{label}: {e}", failed=True)
            continue
        r["ran"] += 1
        errors = judge(cases, op, params, inputs, got, want)
        bounds = cases.BOUNDS[op]
        left = [k for k in lossy.get(op, {}).get("except", {}) if params.get(k)]
        if left:
            note(f"{label}: lossy, held to no limit for {', '.join(left)}: " + ", ".join(f"{k} {e:.1e}" for k, e in errors.items()), failed=not np.isfinite(list(errors.values())).all())
            r["excepted"][op] = max(r["excepted"].get(op, 0.0), *errors.values())
            continue
        limits = lossy[op]["limit"] if op in lossy else bounds
        over = [f"{k} {e:.1e} > {limits[k]:.0e}" for k, e in errors.items() if not e <= limits[k]]
        fine = "ok"
        if op in lossy:
            median = float(np.median(token_errors(got, want)))
            if not median <= lossy[op]["median_limit"]:
                over.append(f"median token {median:.1e} > {lossy[op]['median_limit']:.0e}")
            fine = "lossy, " + ", ".join(f"{k} {e:.1e}" for k, e in errors.items()) + f", median token {median:.1e}"
        note(f"{label}: " + (", ".join(over) or fine), failed=bool(over))
        if op in lossy:
            m = r["lossy"].setdefault(op, {"bound": bounds, "cases": 0, "cases_over_bound": 0, "largest_median": 0.0})
            m["cases"] += 1
            m["largest_median"] = max(m["largest_median"], median)
            m["cases_over_bound"] += any(not e <= bounds[k] for k, e in errors.items())
        worst = r["worst"].setdefault(op, {})
        for k, e in errors.items():
            worst[k] = max(worst.get(k, 0.0), e)
    for op, m in r["lossy"].items():
        if not m["cases_over_bound"]:
            note(f"{op}: called lossy, but every case is within the bound", failed=True)
    if not r["ran"]:
        note("no case was run", failed=True)
    return r


def bench(impl, device=0, batches=21, batch_seconds=0.02):
    """Time per call of a run of back-to-back calls, inputs already in place: median over batches."""
    cases, ref, ops = impl.module("cases"), impl.module("reference"), impl.manifest["ops"]
    rows = []
    shown = getattr(cases, "BENCH_PARAMS", ("m", "hc", "h"))  # the parameters that tell benchmark cases apart
    for op, params in cases.BENCH:
        if op not in ops or manifest.outside(ops[op], params):
            continue
        inputs = make(cases, op, params)
        want = reference(ref, op, params, inputs)
        with Session(impl.library, op, params, inputs, want, device) as s:

            def timed(reps):
                t = time.perf_counter()
                s.run(reps)
                return time.perf_counter() - t

            if impl.manifest["backend"] != "cpu":  # an idle GPU runs at a low clock, and some take 0.3 s to raise it
                end = time.perf_counter() + 0.5
                while time.perf_counter() < end:
                    s.run(1)
            reps = 1
            while timed(reps) < batch_seconds:
                reps *= 2
            us = sorted(timed(reps) / reps * 1e6 for _ in range(batches))
            lost = {}
            if op in impl.manifest.get("lossy", {}):  # a time without its error would mislead
                got = s.read()
                lost = {"error": judge(cases, op, params, inputs, got, want), "median_token_error": float(np.median(token_errors(got, want)))}
        rows.append(
            {
                "op": op,
                "params": {k: params[k] for k in shown if k in params},
                "calls_per_batch": reps,
                "median_us": round(us[len(us) // 2], 3),
                "min_us": round(us[0], 3),
                "max_us": round(us[-1], 3),
                **lost,
            }
        )
    return rows


ARM_PARTS = {"0xd4f": "Arm Neoverse V2", "0xd83": "Arm Neoverse V3AE", "0xd84": "Arm Neoverse V3"}  # Linux gives only the number


def cpu_name():
    if platform.system() == "Darwin":
        q = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip()
    info = pathlib.Path("/proc/cpuinfo")
    fields = [[v.strip() for v in l.split(":", 1)] for l in info.read_text().splitlines() if ":" in l] if info.exists() else []
    first = dict(reversed(fields))  # of several cores, the first one's
    part = first.get("CPU part")
    return first.get("model name") or (part and ARM_PARTS.get(part, f"Arm part {part}")) or platform.processor()


def pcie(devices):
    """How NVIDIA GPUs are linked: each one's PCIe link and the path between them, in nvidia-smi's words. An idle card lowers
    its generation, so that is the highest one the card and the slot can do; the width is the one in use."""
    q = ["nvidia-smi", "--id=" + ",".join(map(str, devices)), "--query-gpu=pcie.link.gen.max,pcie.link.width.current", "--format=csv,noheader"]
    links = subprocess.run(q, capture_output=True, text=True, check=True).stdout.split("\n")
    q = ["nvidia-smi", "topo", "-p", "-i", ",".join(map(str, devices))]
    path = subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip()
    return {
        "links": ["PCIe {} x{}".format(*l.split(", ")) for l in links if l],
        "path": path.partition(" by way of ")[2].rstrip(".") or path,
    }


def hardware(library, backend, device=0):
    """What was measured. No host name: results are published."""
    if isinstance(device, tuple):
        each = [hardware(library, backend, d) for d in device]
        return {"gpus": [h["gpu"] for h in each], "driver": each[0]["driver"], **(pcie(device) if backend == "cuda" else {})}
    if backend == "cuda":
        q = ["nvidia-smi", f"--id={device}", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        name, driver = subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip().split(", ")
        return {"gpu": name, "driver": driver}
    if backend == "cpu":
        return {"cpu": cpu_name()}
    text = C.create_string_buffer(256)
    if C.CDLL(str(library)).lbb_hardware(device, text, C.c_size_t(len(text))) != OK:
        raise RuntimeError(f"{library.name} does not say what it runs on")
    gpu, _, driver = text.value.decode().partition("\t")
    return {"gpu": gpu, "driver": driver}
