# SPDX-License-Identifier: MIT
"""The harness itself. Run: python3 -m unittest discover tests"""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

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


def alone():
    """A good implementation whose reference reads no other primitive's, so that a copy of its directory is enough."""
    return next(i for i in manifest.implementations(ROOT) if i.primitive == "sinkhorn")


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
        good = alone()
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


class FakeSession:
    """An implementation whose `y` is the right one times `factor`, whatever the operation."""
    factor = 1.0

    def __init__(self, lib, op, params, inputs, like, device=0):
        self.y = like

    def run(self, reps=1):
        pass

    def read(self):
        return {"y": (self.y["y"] * self.factor).astype(np.float32)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class Lossy(unittest.TestCase):
    LOSSY = {"why": "rounded", "limit": {"y": 0.1}, "median_limit": 0.05}

    def judged(self, factor, lossy=True, **more):
        """runner.test of an implementation of moe-experts that is wrong by `factor`, on its first case."""
        good = next(i for i in manifest.implementations(ROOT) if i.primitive == "moe-experts" and i.name == "cuda-grouped")
        cases, ref = good.module("cases"), good.module("reference")
        case = next(c for c in cases.TESTS if c[0] == "experts")
        impl = mock.Mock(lib="", manifest={"ops": {"experts": {}}, "lossy": {"experts": {**self.LOSSY, **more}} if lossy else {}})
        impl.module = lambda name: mock.Mock(wraps=cases, TESTS=[case], BOUNDS=cases.BOUNDS) if name == "cases" else ref
        with mock.patch.object(runner, "Session", FakeSession), mock.patch.object(FakeSession, "factor", factor):
            return runner.test(impl)

    def test_a_lossy_error_is_reported_and_is_no_pass(self):
        r = self.judged(1.02)
        self.assertEqual(r["failures"], [])
        self.assertEqual(r["lossy"]["experts"]["cases_over_bound"], 1)
        self.assertAlmostEqual(r["worst"]["experts"]["y"], 0.02, places=5)

    def test_the_same_error_without_the_mark_fails(self):
        self.assertEqual(len(self.judged(1.02, lossy=False)["failures"]), 1)

    def test_beyond_its_own_limits_or_not_finite_it_fails(self):
        for factor in (1.07, 0.0, float("nan")):  # 1.07 is only beyond the median token's limit
            self.assertTrue(self.judged(factor)["failures"], factor)

    def test_an_exception_is_measured_and_held_to_no_limit_but_must_be_finite(self):
        always = {"except": {"m": "each case has tokens"}}
        r = self.judged(3.0, **always)
        self.assertEqual((r["failures"], r["worst"], r["lossy"]), ([], {}, {}))
        self.assertAlmostEqual(r["excepted"]["experts"], 2.0, places=4)
        self.assertTrue(self.judged(float("nan"), **always)["failures"])

    def test_an_exact_implementation_may_not_be_called_lossy(self):
        self.assertIn("within the bound", self.judged(1.0)["failures"][0])


class LossyManifests(unittest.TestCase):
    problems_after = Manifests.problems_after

    def test_an_incomplete_mark_is_reported(self):
        good = alone()
        op = next(iter(good.manifest["ops"]))
        bounds = good.module("cases").BOUNDS[op]
        whole = {"why": "x", "limit": {k: 0.1 for k in bounds}, "median_limit": 0.05}
        for lossy, count in ((whole, 0), ({**whole, "why": ""}, 1), ({**whole, "limit": {}}, 1), ({**whole, "median_limit": 0.2}, 1),
                             ({**whole, "except": {"m": "x"}}, 0), ({**whole, "except": {"m": ""}}, 1),
                             ({**whole, "limit": bounds, "median_limit": 0}, 1)):
            def change(d):
                m = json.loads((d / "impl.json").read_text())
                (d / "impl.json").write_text(json.dumps({**m, "lossy": {op: lossy}}))
            self.assertEqual(len(self.problems_after(change)), count, lossy)


if __name__ == "__main__":
    unittest.main()
