"""CPU-only fixtures. No checkpoints, native services or scheduler calls."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .cohort import METHODS, config, prepare, selection, summarize
from .cohort_step import update


def fixture(index=1):
    settings = config()
    start = {
        "valid": True,
        "smiles": "CC",
        "reason": None,
        "soft": 0.0,
        "hard": 0.0,
        "step": 0,
    }
    arms = {}
    for j, method in enumerate(METHODS):
        rows = []
        for i in range(1, 31):
            valid = method != "plain" or i < 30 or index != 1
            rows.append(
                {
                    "step": i,
                    "soft": -0.01 * i * index / (j + 1),
                    "hard": -0.04 * index if i == 8 else -0.001 * i,
                    "valid": valid,
                    "smiles": ("CCO" if i == 8 else "CO") if valid else None,
                    "reason": None if valid else "valence",
                    "accepted": True,
                    "gradient_clipped": False,
                    "step_clipped": False,
                    "trials": int(j < 2),
                }
            )
        arms[method] = rows
    return {
        "index": index,
        "seed": 10000 + 256 * (index - 1),
        "founder": start,
        "config": settings,
        "arms": arms,
        "manifest": "fixture",
        "finished": True,
        "errors": {},
        "seconds": 30.0,
    }


class TestCohort(unittest.TestCase):
    def test_directions(self):
        z = np.ones(20, dtype=np.float32)

        def center(x):
            return x, float(x @ x) / 2

        def batch(points):
            self.assertEqual(len(points), 4)
            return [center(p) for p in points]

        for m in METHODS:
            x, radius, info = update(
                m, z, 0.5, config(), center, batch, lambda p: center(p)[1]
            )
            self.assertTrue(info["accepted"])
            self.assertEqual(info["probes"], 32 if m == "newton" else 0)
            if m == "plain":
                self.assertFalse(
                    info["gradient_clipped"] or info["step_clipped"] or info["trials"]
                )
                np.testing.assert_array_equal(x, -59 * z)
            else:
                self.assertTrue(info["gradient_clipped"] and info["step_clipped"])
                self.assertAlmostEqual(float(np.linalg.norm(x - z)), 0.5, places=5)
        x, radius, info = update(
            "guarded", z, 0.5, config(), center, batch, lambda _: 100.0
        )
        np.testing.assert_array_equal(z, x)
        self.assertEqual((info["trials"], radius, info["accepted"]), (9, 0.125, False))

    def test_selection_and_coverage(self):
        r = fixture()
        arm = [r["founder"], *r["arms"]["plain"]]
        self.assertFalse(selection(arm)["end"]["valid"])
        self.assertEqual(selection(arm)["soft"]["step"], 29)
        self.assertEqual(selection(arm)["hard"]["step"], 8)
        self.assertEqual(
            selection([dict(arm[0], hard=-0.04), *arm[1:]])["hard"]["step"], 0
        )
        failed = fixture(2)
        failed["errors"] = {"plain": "numerical failure"}
        stats = summarize([r, failed], config(), "fixture")
        self.assertEqual(len(stats["results"]), 1)
        self.assertEqual(stats["pending"][0]["index"], 2)
        with self.assertRaises(ValueError):
            summarize([r, r], config(), "fixture")
        broken = copy.deepcopy(r)
        broken["arms"]["newton"].pop()
        with self.assertRaises(ValueError):
            summarize([broken], config(), "fixture")

    def test_preparation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "trial"
            prepare(root, config(50, 100), 4)
            self.assertIn("[1-50]%4", (root / "submission.txt").read_text())
            launch = (root / "run_cohort.sh").read_text()
            self.assertEqual(launch.count("--plan-sha256"), 1)
            self.assertIn("--plan-sha256 89108dfe8806c738b542efca1cf8ae29b0bb64d8e63bec58bdca77e53465639b", launch)
            self.assertIn('add_argument("--plan-sha256", required=True)',
                          (root / "cohort_worker.py").read_text())
            self.assertTrue((root / "index.html").exists())
            self.assertFalse(list(root.glob("slot-*")))
