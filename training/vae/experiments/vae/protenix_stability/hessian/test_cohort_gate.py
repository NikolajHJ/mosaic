import base64
import copy
import struct
import unittest

from .cohort import config
from .cohort_gate import validate


class TestPilotGate(unittest.TestCase):
    def test_release_requires_all_three_verified_arms(self):
        cfg = config(100, 60)

        def point(x):
            return base64.b64encode(struct.pack("<256f", x, *([0.0] * 255))).decode()

        start = {"valid": True, "soft": 0.0, "latent": point(0)}
        pilot = {
            "config": cfg,
            "manifest": "abc",
            "job": "42",
            "index": 1,
            "seed": 10000,
            "finished": True,
            "hardware": "Tesla V100, 32768 MiB, Exclusive_Process",
            "slots": list(range(25)),
            "errors": {},
            "shutdown": "graceful",
            "founder": start,
            "arms": {},
        }
        for m in ("newton", "guarded", "plain"):
            plain = m == "plain"
            pilot["arms"][m] = [
                {
                    "step": i,
                    "hard": -i,
                    "soft": -i,
                    "gradient_norm": 0.25 / 60,
                    "trial_loss": -i,
                    "center": 1 - i,
                    "valid": True,
                    "smiles": "CO",
                    "latent": point(i * 0.25),
                    "step_norm": 0.25,
                    "accepted": True,
                    "probes": 32 if m == "newton" else 0,
                    "gradient_clipped": False,
                    "step_clipped": False,
                    "trials": 0 if plain else 1,
                    "scale": 1,
                    "radius": None if plain else 0.5,
                }
                for i in range(1, 61)
            ]
        self.assertEqual(len(validate(pilot, cfg, "abc", "42")), 3)
        for m, k, v in (
            ("plain", "gradient_clipped", True),
            ("guarded", "trials", 10),
            ("newton", "probes", 0),
            ("plain", "soft", float("nan")),
        ):
            bad = copy.deepcopy(pilot)
            bad["arms"][m][59][k] = v
            with self.assertRaises(ValueError):
                validate(bad, cfg, "abc", "42")
        base = copy.deepcopy(pilot)
        base.update(config=dict(cfg, scorer="base", seeds=10), gpu_batch=1,
                    native={"model": {"model_alias": "protenix_base_default_v1.0.0"}},
                    arms={"newton": pilot["arms"]["newton"]})
        self.assertEqual(list(validate(base, base["config"], "abc", "42")), ["newton"])
        base["native"]["model"]["model_alias"] = "protenix_tiny_default_v0.5.0"
        with self.assertRaises(ValueError):
            validate(base, base["config"], "abc", "42")
        pilot["arms"]["plain"].pop()
        with self.assertRaises(ValueError):
            validate(pilot, cfg, "abc", "42")
