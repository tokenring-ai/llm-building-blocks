# SPDX-License-Identifier: MIT
"""Implementation manifests (impl.json): finding them, checking them, and reading their limits."""
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import re

BACKENDS = ("cpu", "cuda", "rocm", "vulkan", "metal")
FIELDS = ("name", "summary", "backend", "requires", "authors", "license", "license_file", "origin", "ops")
# Words that must be in the text for the licence to be the one the manifest names. Others are for a reader.
LICENCE_WORDS = {
    "MIT": "permission is hereby granted free of charge",
    "Apache-2.0": "apache license version 2.0",
    "BSD-2-Clause": "redistribution and use in source and binary forms",
    "BSD-3-Clause": "neither the name of",
    "MPL-2.0": "mozilla public license version 2.0",
    "GPL-3.0-only": "gnu general public license version 3",
    "GPL-3.0-or-later": "gnu general public license version 3",
}
LIMITS = ("min", "max", "multiple_of", "values")
LOSSY = ("why", "limit", "median_limit")  # of an operation that knowingly misses its accuracy bound; "except" may be there too


@dataclasses.dataclass
class Implementation:
    dir: pathlib.Path
    library: pathlib.Path

    @property
    def name(self):
        return self.dir.name

    @property
    def primitive(self):
        return self.dir.parents[1].name

    @property
    def manifest(self):
        return json.loads((self.dir / "impl.json").read_text())

    @property
    def devices(self):
        """How many GPUs one case runs on."""
        return self.manifest.get("devices", 1)

    def module(self, name):
        """reference.py or cases.py of the primitive."""
        spec = importlib.util.spec_from_file_location(f"{self.primitive}_{name}", self.dir.parents[1] / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def digest(self):
        """Of the implementation's files, so a result can be tied to the code it measured."""
        h = hashlib.sha256()
        for f in sorted(self.dir.iterdir()):
            h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
        return h.hexdigest()


def implementations(root):
    return [
        Implementation(d, root / "build" / "lib" / d.parents[1].name / f"{d.name}.so")
        for d in sorted((root / "primitives").glob("*/impl/*"))
        if d.is_dir()
    ]


def problems(impl):
    """What is missing or wrong in an implementation's manifest."""
    try:
        m = impl.manifest
    except (OSError, ValueError) as e:
        return [f"impl.json: {e}"]
    out = [f"no {f!r}" for f in FIELDS if not m.get(f)]
    if out:
        return out
    if m["name"] != impl.name:
        out.append(f"name {m['name']!r} is not the directory's")
    if m["backend"] not in BACKENDS:
        out.append(f"backend {m['backend']!r} is not one of {', '.join(BACKENDS)}")
    devices = m.get("devices", 1)
    if type(devices) is not int or devices not in (1, 2):
        out.append(f"devices {devices!r} is not 1 or 2")
    elif devices == 2 and m["backend"] == "cpu":
        out.append("devices: a cpu implementation has no GPUs")
    licence = impl.dir / m["license_file"]
    if licence.parent != impl.dir or not licence.is_file() or not licence.read_text().strip():
        out.append(f"licence text {m['license_file']!r} is not in the directory")
    else:
        words = LICENCE_WORDS.get(m["license"], "")
        if words not in re.sub(r"[\s,]+", " ", licence.read_text().lower()):
            out.append(f"{m['license_file']} does not read like {m['license']}")
    known = impl.module("reference").OPS
    for op, limits in m["ops"].items():
        if op not in known:
            out.append(f"the primitive has no operation {op!r}")
        for name, limit in limits.items():
            out += [f"{op}.{name}: unknown limit {k!r}" for k in limit if k not in LIMITS]
    for op, lossy in m.get("lossy", {}).items():
        bounds = impl.module("cases").BOUNDS.get(op, {})
        if op not in m["ops"]:
            out.append(f"lossy: {op!r} is not among its operations")
        elif set(lossy) - {"except"} != set(LOSSY) or not lossy["why"] or set(lossy["limit"]) != set(bounds):
            out.append(f"lossy.{op}: needs 'why', a 'limit' for each of {', '.join(bounds)}, and a 'median_limit'")
        elif min(lossy["limit"].values()) < lossy["median_limit"]:
            out.append(f"lossy.{op}: the median token's limit is above the worst token's")
        elif any(lossy["limit"][k] <= bounds[k] for k in bounds):
            out.append(f"lossy.{op}: a limit within the accuracy bound is not lossy")
        elif not all(lossy.get("except", {}).values()):
            out.append(f"lossy.{op}.except: needs a reason for each parameter")
    if not any((impl.dir / f).is_file() for f in ("binding.cpp", "binding.mm")):
        out.append("no binding.cpp or binding.mm")
    if not (impl.dir / "CMakeLists.txt").is_file():
        out.append("no CMakeLists.txt")
    return out


def outside(limits, params):
    """Why a case is outside an operation's limits, or None."""
    for name, limit in limits.items():
        if name not in params:
            continue
        v = params[name]
        if (
            v < limit.get("min", v)
            or v > limit.get("max", v)
            or v % limit.get("multiple_of", 1)
            or v not in limit.get("values", [v])
        ):
            return f"{name}={v}"
    return None


def describe(limits):
    words = {"min": "at least {}", "max": "at most {}", "multiple_of": "a multiple of {}", "values": "one of {}"}
    return "; ".join(f"{n} " + ", ".join(words[k].format(v) for k, v in l.items()) for n, l in limits.items()) or "no limits"
