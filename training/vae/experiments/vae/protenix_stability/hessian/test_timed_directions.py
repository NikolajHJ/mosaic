"""Check probe budgets and safeguarded directions without a native scorer."""

import unittest

import numpy as np

from experiments.vae.protenix_stability.hessian.timed_directions import LimitedMemoryBFGS, ReusedKrylov


class TimedDirectionsTests(unittest.TestCase):
    def test_lbfgs_uses_positive_pairs_and_ignores_repeated_centers(self):
        optimizer = LimitedMemoryBFGS(60.)
        point = np.zeros(2, dtype=np.float32)
        first, _, record = optimizer(point, np.array([2., 1.]), None)
        np.testing.assert_array_equal(first, [-120., -60.])
        self.assertEqual(record["lbfgs_pairs"], 0)
        point[0] = -0.5
        gradient = np.array([1., 1.])
        step, _, record = optimizer(point, gradient, None)
        np.testing.assert_allclose(step, [-0.5, -0.5])
        self.assertEqual(record["lbfgs_pairs"], 1)
        step, _, record = optimizer(point, gradient, None)
        np.testing.assert_allclose(step, [-0.5, -0.5])
        self.assertEqual(record["lbfgs_pairs"], 1)
        _, _, record = optimizer(point + np.array([.1, 0.]), np.array([.9, 1.]), None)
        self.assertEqual(record["lbfgs_pairs"], 1)

    def test_reused_krylov_rebuild_budget_and_off_basis_descent(self):
        optimizer = ReusedKrylov(.2, .02)
        point = np.zeros(32, dtype=np.float32)
        gradient = np.linspace(1., 2., len(point))
        probe_count = 0

        def probes(points):
            nonlocal probe_count
            probe_count += len(points)
            for value in points:
                yield (2 * value + gradient).astype(np.float32), float(value @ (value + gradient))

        _, _, record = optimizer(point, gradient, probes)
        self.assertTrue(record["curvature_rebuilt"])
        self.assertEqual(probe_count, 32)
        basis, _ = optimizer.cache
        outside = np.linalg.svd(basis.T, full_matrices=True)[2][-1]
        for age in range(1, 5):
            step, _, record = optimizer(point, outside, probes)
            np.testing.assert_allclose(step, -.2 * outside)
            self.assertEqual(record["curvature_age"], age)
            self.assertFalse(record["curvature_rebuilt"])
        self.assertEqual(probe_count, 32)
        _, _, record = optimizer(point, gradient, probes)
        self.assertTrue(record["curvature_rebuilt"])
        self.assertEqual(probe_count, 64)
        optimizer.invalidate()
        _, _, record = optimizer(point, gradient, probes)
        self.assertTrue(record["curvature_rebuilt"])
        self.assertEqual(probe_count, 96)
