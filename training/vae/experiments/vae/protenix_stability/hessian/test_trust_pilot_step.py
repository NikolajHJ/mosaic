import unittest
import numpy as np
from .trust_pilot_step import assess, propose


class TrustPilotChecks(unittest.TestCase):
    def test_model(self):
        q = np.eye(4)[:, :2]
        h = np.diag([-3.0, 2.0])
        g = np.array([0.05, -0.1, 0.0, 0.0])
        point, predicted, _ = propose(np.zeros(4, np.float32), g, q, h, 0.25)
        self.assertAlmostEqual(np.linalg.norm(point), 0.25)
        actual = -g @ point - 0.5 * point @ q @ h @ q.T @ point
        self.assertAlmostEqual(predicted, actual)
        decision = assess(predicted, actual, 0.25, 0.25)
        self.assertTrue(decision["accepted"])
        self.assertEqual(decision["next_radius"], 0.5)

    def test_reject(self):
        for reduction in [0.05, 0.0, -0.1]:
            result = assess(1.0, reduction, 0.5, 0.5)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["next_radius"], 0.125)
        self.assertFalse(assess(-1.0, 0.3, 0.5, 0.5)["accepted"])
