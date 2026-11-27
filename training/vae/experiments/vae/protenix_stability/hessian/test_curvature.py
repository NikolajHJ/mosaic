import unittest

import numpy as np

from experiments.vae.protenix_stability.hessian.curvature import dense_hessian, newton_direction


class FullHessianTests(unittest.TestCase):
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
