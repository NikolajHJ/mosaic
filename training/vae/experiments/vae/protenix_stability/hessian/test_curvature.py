import unittest

import numpy as np

from experiments.vae.protenix_stability.hessian.curvature import alternative_direction, dense_hessian, newton_direction
from experiments.vae.protenix_stability.hessian.approximate import block_krylov16


class FullHessianTests(unittest.TestCase):
    def test_block_krylov_matches_quadratic_and_uses_eight_distinct_width_four_batches(self):
        rng = np.random.default_rng(3)
        z = np.zeros(16, dtype=np.float32)
        gradient = rng.normal(size=16)
        exact = rng.normal(size=(16, 16))
        exact += exact.T.copy()
        batches = []

        def evaluate(points):
            batches.append(points.copy())
            return [(gradient + exact @ x, gradient @ x + .5 * x @ exact @ x) for x in points]

        basis, raw, probes = block_krylov16(z, gradient, evaluate, .0025)
        self.assertEqual([len(b) for b in batches], [4] * 8)
        self.assertEqual(len(np.unique(np.concatenate(batches), axis=0)), 32)
        for negative, positive in zip(batches[::2], batches[1::2]):
            np.testing.assert_array_equal(-negative, positive)
        np.testing.assert_allclose(basis.T @ basis, np.eye(16), atol=1e-12)
        np.testing.assert_allclose(basis @ raw @ basis.T, exact, atol=5e-5)
        self.assertEqual(probes["probe_gradients"].shape, (16, 2, 16))
        empty, _, _ = block_krylov16(z, np.zeros(16), evaluate, .0025)
        self.assertEqual(empty.shape, (16, 0))
        self.assertEqual(len(batches), 8)

    def test_saddle_free_uses_magnitude_and_floors_flat_curvature(self):
        hessian = np.diag([-3., .1, 4.])
        gradient = np.array([3., .5, -8.])
        step, _, _, _ = alternative_direction(hessian, gradient, .5, "saddle-free")
        np.testing.assert_allclose(step, [-1., -1., 2.])

    def test_trust_region_optimality_and_near_hard_boundary(self):
        hessian = np.diag([-2., -2., 4.])
        for component in (.25, 0., 1e-20):
            gradient = np.array([component, 0., 1.])
            step, _, spectrum, info = alternative_direction(hessian, gradient, .5, "trust-region")
            shift = info["trust_region_multiplier"]
            self.assertGreaterEqual(spectrum[0] + shift, 0.)
            self.assertAlmostEqual(np.linalg.norm(step), .5)
            np.testing.assert_allclose((hessian + shift * np.eye(3)) @ step, -gradient, atol=1e-12)
            self.assertLess(gradient @ step + .5 * step @ hessian @ step, 0.)
            if component:
                self.assertLess(step[0], 0.)

    def test_trust_region_keeps_an_interior_newton_step(self):
        step, _, _, info = alternative_direction(np.diag([2., 4.]), np.array([.1, -.2]), .5, "trust-region")
        self.assertEqual(info["trust_region_multiplier"], 0.)
        np.testing.assert_allclose(step, [-.05, .05])

    def test_unbounded_damped_direction_scales_with_gradient(self):
        raw = np.diag([-1.5, 3.])
        g = np.array([2., -5.])
        d, _, _, info = newton_direction(raw, g, None, minimum_eigenvalue=.5)
        np.testing.assert_allclose(d, [-4., 1.])
        self.assertAlmostEqual(info["diagonal_shift"], 2.)
        for factor in (0., 0.1, 4.):
            scaled, _, _, _ = newton_direction(raw, factor*g, None, minimum_eigenvalue=.5)
            np.testing.assert_allclose(scaled, factor*d)

    def test_mixed_partials_and_indefinite_step(self):
        exact = np.array([[1., 2.], [2., -1.]])
        z = np.array([.1, -.5], dtype=np.float32)
        points = []

        def evaluate(probe):
            points.append(probe.copy())
            return (exact @ probe).astype(np.float32), .5 * probe @ exact @ probe

        raw, probes = dense_hessian(z, evaluate, .0025)
        self.assertEqual(len(points), 2 * len(z))
        for i in range(len(z)):
            for j, sign in enumerate((-1, 1)):
                delta = points[2 * i + j].astype(float) - z
                self.assertEqual(np.count_nonzero(delta), 1)
                self.assertEqual(delta[i], probes["offsets"][i, j])
                self.assertGreater(sign * delta[i], 0.)
        np.testing.assert_allclose(raw, exact, atol=3e-5)
        gradient = exact @ z
        d, symmetric, _, info = newton_direction(raw, gradient, .5)
        self.assertEqual(info["negative_eigenvalues"], 1)
        self.assertAlmostEqual(np.linalg.norm(d), .5)
        self.assertLess(gradient @ d, 0.)
        np.testing.assert_allclose((symmetric + info["diagonal_shift"] * np.eye(2)) @ d, -gradient)

    def test_unconstrained_positive_curvature(self):
        hessian = np.diag([2., 4.])
        d, _, _, info = newton_direction(hessian, np.array([.1, -.2]), 1.)
        self.assertEqual(info["diagonal_shift"], 0.)
        np.testing.assert_allclose(d, [-.05, .05])
