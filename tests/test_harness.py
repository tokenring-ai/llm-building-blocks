# SPDX-License-Identifier: MIT
"""The harness itself. Run: python3 -m unittest discover tests"""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import manifest, runner  # noqa: E402


class Reference(unittest.TestCase):
    def test_references_still_give_the_stored_vectors(self):
        for file in ROOT.glob("primitives/*/vectors.json"):
            impl = manifest.Implementation(file.parent / "impl" / "-", None)
            ref = impl.module("reference")
            for v in json.loads(file.read_text()):
                load = lambda d: {k: np.array(t["values"], t.get("dtype")).reshape(t["shape"]) for k, t in d.items()}
                got, want = ref.OPS[v["op"]](v["params"], load(v["inputs"])), load(v["outputs"])
                self.assertEqual(got.keys(), want.keys())
                for k in want:
                    np.testing.assert_allclose(got[k], want[k], rtol=1e-12, err_msg=f"{file.parent.name} {v['op']} {k}")


class Errors(unittest.TestCase):
    def test_one_wrong_token_is_not_averaged_away(self):
        want = np.ones((1000, 8))
        got = want.copy()
        got[500] *= 1.5
        self.assertAlmostEqual(runner.error(got, want), 0.5)

    def test_an_unwritten_output_fails(self):
        self.assertEqual(runner.error(np.full((2, 2), np.nan), np.ones((2, 2))), float("inf"))


    def test_integers_are_compared_exactly(self):
        want = np.arange(8, dtype=np.int32).reshape(2, 4)
        got = want.copy()
        got[1, 0] = 9
        self.assertEqual(runner.error(want, want), 0.0)
        self.assertEqual(runner.error(got, want), 0.25)


class Limits(unittest.TestCase):
    def test_outside(self):
        limits = {"hc": {"min": 1, "max": 8}, "h": {"multiple_of": 4}, "src_minor": {"values": [0]}}
        self.assertIsNone(manifest.outside(limits, {"hc": 8, "h": 8, "src_minor": 0, "m": 5}))
        for bad in ({"hc": 9}, {"hc": 0}, {"h": 6}, {"src_minor": 1}):
            self.assertIsNotNone(manifest.outside(limits, bad), bad)


class Manifests(unittest.TestCase):
    def test_every_manifest_is_complete(self):
        for impl in manifest.implementations(ROOT):
            self.assertEqual(manifest.problems(impl), [], impl.name)

    def problems_after(self, change):
        """The manifest problems of a good implementation's copy after change(directory)."""
        good = manifest.implementations(ROOT)[0]
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp) / "sinkhorn" / "impl" / good.name
            d.mkdir(parents=True)
            for f in good.dir.parents[1].glob("*.py"):  # a reference may read tables from a file beside it
                (d.parents[1] / f.name).write_text(f.read_text())
            for f in good.dir.iterdir():
                (d / f.name).write_bytes(f.read_bytes())
            change(d)
            return manifest.problems(manifest.Implementation(d, None))

    def test_a_missing_licence_text_is_reported(self):
        found = self.problems_after(lambda d: (d / "LICENSE").unlink())
        self.assertEqual(len(found), 1)
        self.assertIn("licence text", found[0])

    def test_a_licence_text_of_another_licence_is_reported(self):
        found = self.problems_after(lambda d: (d / "LICENSE").write_text("Apache License\n  Version 2.0, January 2004\n"))
        self.assertEqual(len(found), 1)
        self.assertIn("does not read like MIT", found[0])


if __name__ == "__main__":
    unittest.main()
