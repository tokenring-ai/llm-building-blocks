# SPDX-License-Identifier: MIT
"""Implementations that run on two GPUs, with a fake plugin instead of GPUs. Run: python3 -m unittest discover tests"""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import manifest, runner  # noqa: E402

COMPILER = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
REFERENCE = "import numpy as np\nOPS = {'sum': lambda p, t: {'y': np.stack([t['x'][0] + t['x'][1]] * 2)}}\n"
CASES = """import numpy as np
BOUNDS = {'sum': {'y': 1e-6}}
TESTS = BENCH = [('sum', {'n': 8})]
def tensors(op, p, rng):
    return {'x': rng.uniform(1, 2, (2, p['n'])).astype(np.float32)}
"""


def command():
    loader = importlib.machinery.SourceFileLoader("lbb_command", str(ROOT / "lbb"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("lbb_command", loader))
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no cache file beside a script without .py
    try:
        loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = writes
    return module


@unittest.skipUnless(COMPILER, "needs a C++ compiler")
class TwoCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = pathlib.Path(cls.tmp.name)
        cls.lbb = command()
        top = cls.root / "primitives" / "fake"
        lib = cls.root / "build" / "lib" / "fake"
        lib.mkdir(parents=True)
        for name, flags in (("pair", []), ("old", ["-DNO_OPEN_DEVICES"])):
            d = top / "impl" / name
            d.mkdir(parents=True)
            (d / "impl.json").write_text(json.dumps({"name": name, "summary": "-", "backend": "vulkan", "devices": 2, "ops": {"sum": {}}}))
            subprocess.run([COMPILER, "-std=c++17", "-shared", "-fPIC", *flags, "-I", str(ROOT / "harness"), "-o", str(lib / f"{name}.so"),
                            str(ROOT / "tests" / "two_cards.cpp")], check=True)
        (top / "reference.py").write_text(REFERENCE)
        (top / "cases.py").write_text(CASES)

    def lbb_says(self, *args, cards=2, **env):
        """What ./lbb prints and its exit status, on a machine with that many fake cards."""
        out = io.StringIO()
        with mock.patch.object(self.lbb, "ROOT", self.root), mock.patch.object(sys, "argv", ["lbb", *args]), \
             mock.patch.dict(os.environ, {"LBB_FAKE_CARDS": str(cards), **env}), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as end:
            self.lbb.main()
        return out.getvalue(), end.exception.code

    def test_two_cards_pass(self):
        for args in ((), ("--device", "0,1"), ("--device", "1,0")):
            text, status = self.lbb_says("test", "fake/pair", *args)
            self.assertIn("fake/pair: passed, 1 cases run", text)
            self.assertNotIn("NOT RUN", text)
            self.assertEqual(status, 0)

    def test_a_fault_on_the_second_card_alone_fails(self):
        text, status = self.lbb_says("test", "fake/pair", LBB_FAKE_WRONG="1")
        self.assertIn("FAILED", text)
        self.assertEqual(status, 1)

    def test_with_one_card_it_is_not_run_and_not_passed(self):
        for command in ("test", "bench"):
            text, status = self.lbb_says(command, "fake/pair", cards=1)
            self.assertIn("fake/pair: NOT RUN: needs two GPUs that reach each other: no device 1", text)
            self.assertEqual(text.splitlines()[-1], "NOT RUN, so not tested: fake/pair")
            self.assertNotIn("passed", text)
            self.assertNotIn("us/call", text)
            self.assertEqual(status, 2)

    def test_naming_one_card_does_not_touch_another(self):
        text, status = self.lbb_says("test", "fake/pair", "--device", "1")
        self.assertIn("NOT RUN", text)
        self.assertEqual(status, 2)

    def test_the_same_card_twice_is_refused(self):
        for bad in ("0,0", "0,1,2", "a", "-1,0", ""):
            text, status = self.lbb_says("test", "fake/pair", f"--device={bad}")
            self.assertIn("argument --device", text)
            self.assertNotIn("passed", text)
            self.assertEqual(status, 2)
        with self.assertRaises(ValueError):
            runner.Session(self.root / "build/lib/fake/pair.so", "sum", {}, {}, {}, (1, 1))

    def test_a_plugin_without_the_function_fails(self):
        text, status = self.lbb_says("test", "fake/old")
        self.assertIn("old.so has no lbb_open_devices", text)
        self.assertEqual(status, 1)

    def test_the_record_names_both_cards(self):
        text, status = self.lbb_says("bench", "fake/pair", "--save", "fake")
        self.assertEqual(status, 0, text)
        record = json.loads((self.root / "primitives/fake/results/fake--pair.json").read_text())
        self.assertEqual(record["hardware"], {"gpus": ["Fake 0", "Fake 1"], "driver": "1.0"})


class Devices(unittest.TestCase):
    def test_which_cards_an_implementation_gets(self):
        one, two = mock.Mock(devices=1), mock.Mock(devices=2)
        self.assertEqual([runner.devices_for(one, c) for c in (None, (3,), (2, 1))], [0, 3, 2])
        self.assertEqual([runner.devices_for(two, c) for c in (None, (2, 1))], [(0, 1), (2, 1)])
        with self.assertRaises(runner.Unavailable):
            runner.devices_for(two, (3,))

    def test_the_manifest_field(self):
        good = next(i for i in manifest.implementations(ROOT) if i.manifest["backend"] == "cuda")
        for devices, count in ((1, 0), (2, 0), (0, 1), (3, 1), (True, 1), ("2", 1)):
            impl = mock.Mock(wraps=good, dir=good.dir, manifest={**good.manifest, "devices": devices})
            impl.name = good.name
            self.assertEqual(len(manifest.problems(impl)), count, devices)

    def test_the_link_of_two_nvidia_cards(self):
        says = ["5, 16\n5, 8\n", "Device 0 is connected to device 1 by way of a PCIe host bridge.\n"]
        with mock.patch.object(runner.subprocess, "run", side_effect=[mock.Mock(stdout=s) for s in says]):
            self.assertEqual(runner.pcie((0, 1)), {"links": ["PCIe 5 x16", "PCIe 5 x8"], "path": "a PCIe host bridge"})


if __name__ == "__main__":
    unittest.main()
