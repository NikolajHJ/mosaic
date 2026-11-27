import unittest

import numpy as np

from experiments.vae.protenix_stability.hessian.paired_search import matched_search


class MatchedSearchTests(unittest.TestCase):
    def setUp(self):
        self.center = {"hessian": np.array([1., 2.], np.float32), "gradient": np.array([4., -1.], np.float32)}
        self.directions = {"hessian": np.array([.5, 0.]), "gradient": np.array([0., -.25])}

    def test_one_sided_success_backtracks_both(self):
        def assess(arm, point):
            length = np.linalg.norm(point - self.center[arm])
            return point, {"individually_acceptable": arm == "hessian" or length < .2}

        trials, selected = matched_search(self.center, self.directions, assess, (1., .5))
        self.assertFalse(trials[0]["accepted"])
        self.assertTrue(trials[0]["arms"]["hessian"]["individually_acceptable"])
        self.assertTrue(trials[1]["accepted"])
        for arm in self.center:
            self.assertAlmostEqual(np.linalg.norm(selected[arm][0] - self.center[arm]), .125)

    def test_joint_stall_and_float_resolution(self):
        def reject(arm, point):
            return None, {"individually_acceptable": arm == "hessian"}

        trials, selected = matched_search(self.center, self.directions, reject, (1., .5))
        self.assertIsNone(selected)
        self.assertTrue(all(not t["accepted"] for t in trials))
        large = {**self.center, "gradient":np.full(2, 1e10, dtype=np.float32)}
        trials, selected = matched_search(large, self.directions, lambda *_: self.fail("Unresolved pair scored"), (1.,))
        self.assertIsNone(selected)
        self.assertFalse(trials[0]["resolved"])

    def test_zero_direction_keeps_both_centers(self):
        self.directions["gradient"][:] = 0
        trials, selected = matched_search(self.center, self.directions, None, (1.,))
        self.assertEqual(trials, [])
        self.assertIsNone(selected)
