"""Regression tests for latent-gradient calibration on the fixed-path replay."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .balance import fixed_weights, local_weights, norms_report
from .records import MODELS, key


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.names = list(MODELS)
        self.ncal = 3
        self.reference = 0.35
        # Four Protenix variants, two Boltz heads and one Nesso head have very
        # different native units but the same set of six test latents.
        native_units = np.array([1, 0.03, 2, 11, 0.05, 4, 1000.0])
        self.grad = np.zeros((7, 6, 256))
        for i, scale in enumerate(native_units):
            self.grad[i, :, i] = scale * np.array([1, 2, 3, 2, 2, 2])

    def fixed(self, gradient):
        return fixed_weights(self.names, gradient, self.ncal, self.reference)

    def local(self, gradient):
        norms = np.linalg.norm(gradient, axis=-1)
        medians = np.median(norms[:, :self.ncal], axis=1)
        return local_weights(norms, medians, self.fixed(gradient))

    def test_seven_equal_individual_contributions_and_reference_scale(self):
        weights = self.fixed(self.grad)
        terms = weights[:, None, None] * self.grad[:, :self.ncal]
        medians = np.median(np.linalg.norm(terms, axis=-1), axis=1)
        np.testing.assert_allclose(medians, np.full(7, medians[0]), rtol=1e-12)
        ensemble_norm = np.linalg.norm(terms.sum(axis=0), axis=-1)
        self.assertAlmostEqual(float(np.median(ensemble_norm)), self.reference)

    def test_change_of_one_scorers_units_preserves_scores_and_directions(self):
        scores = np.arange(42, dtype=float).reshape(7, 6) - 10
        units = np.ones(7)
        units[-1] = 1000
        grad2 = self.grad * units[:, None, None]
        w1, w2 = self.fixed(self.grad), self.fixed(grad2)
        np.testing.assert_allclose(w1 @ scores, w2 @ (scores * units[:, None]))
        np.testing.assert_allclose(np.einsum("i,isd->sd", w1, self.grad),
                                   np.einsum("i,isd->sd", w2, grad2))
        local1, ok1 = self.local(self.grad)
        local2, ok2 = self.local(grad2)
        np.testing.assert_array_equal(ok1, ok2)
        np.testing.assert_allclose(local1[:, :, None] * self.grad, local2[:, :, None] * grad2)

    def test_held_out_spike_is_detected_without_recalibration(self):
        altered = self.grad.copy()
        altered[-1, self.ncal] *= 100
        w = self.fixed(altered)
        np.testing.assert_array_equal(w, self.fixed(self.grad))
        held = np.linalg.norm(altered[:, self.ncal:], axis=2)
        report = norms_report(w[:, None] * held)
        self.assertEqual(report["n_states"], 3)
        self.assertEqual(report["within_factor_two"], 2)
        self.assertEqual(report["with_zero_term"], 0)
        local, ok = self.local(altered)
        self.assertTrue(ok.all())
        terms = local[:, self.ncal:] * held
        np.testing.assert_allclose(terms, np.broadcast_to(terms[0], terms.shape), rtol=1e-12)

    def test_zero_gradient_is_flagged_and_cannot_get_an_infinite_weight(self):
        grad = self.grad.copy()
        grad[-1, -1] = 0
        local, resolved = self.local(grad)
        self.assertTrue(np.isfinite(local).all())
        self.assertEqual(local[-1, -1], 0)
        self.assertFalse(resolved[-1, -1])
        self.assertTrue(resolved[:-1, -1].all())
        norms = np.linalg.norm(grad, axis=-1)
        report = norms_report(self.fixed(grad)[:, None] * norms)
        self.assertEqual(report["with_zero_term"], 1)
        self.assertEqual(report["within_factor_two"], norms.shape[1] - 1)

    def test_invalid_reference_unresolved_calibration_and_cancellation(self):
        with self.assertRaises(ValueError):
            fixed_weights(self.names, self.grad, self.ncal, reference=0.0)
        unresolved = self.grad.copy()
        unresolved[0, :self.ncal] = 0
        with self.assertRaises(ValueError):
            self.fixed(unresolved)
        for residual in (0.0, 1e-9):
            opposite = self.grad[:2].copy()
            opposite[1] = -opposite[0]
            opposite[1, :, 1] = residual * opposite[0, :, 0]
            with self.subTest(residual=residual), self.assertRaises(ValueError):
                fixed_weights(self.names[:2], opposite, self.ncal, self.reference)

    def test_local_relative_floor_and_amplification_bound(self):
        # Direct values exercise the inclusive floor and one state with no
        # resolved direction. The two models use different raw units.
        medians = np.array([2.0, 16.0])
        fixed = 1 / medians
        ratios = np.array([[0, .001, .0011, 1000], [0, .0009, 2, .5]])
        norms = ratios * medians[:, None]
        w, ok = local_weights(norms, medians, fixed)
        np.testing.assert_array_equal(ok, [[False, False, True, True], [False, False, True, True]])
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_array_equal(w[:, :2], 0.0)
        self.assertTrue(np.all(w / fixed[:, None] <= np.sum(ok, axis=0)))
        np.testing.assert_allclose((w * norms)[0, 2:], (w * norms)[1, 2:])

    def test_report_uses_left_weights_for_the_entire_trial_step(self):
        from . import compare as replay

        # Along this path the seven scorers have different slopes and
        # curvatures. Using right-end weights changes the measured trial delta.
        t = np.arange(6, dtype=float)
        points = np.zeros((6, 256))
        points[:, 0] = t
        ids = list(map(key, points))
        slopes = np.arange(1, 8, dtype=float)[:, None]
        curvature = np.square(slopes)
        scores = 100 * slopes + slopes * t + 0.5 * curvature * t**2
        grad = np.zeros((7, 6, 256))
        grad[:, :, 0] = slopes + curvature * t
        medians = slopes[:, 0] + curvature[:, 0]  # median over t = 0, 1, 2
        ref = medians[0]
        fixed = fixed_weights(self.names, grad, self.ncal, ref)
        norms = grad[:, 3:5, 0]
        # Independent oracle for the two edges (3 -> 4; 4 -> 5).
        harmonic = 7 / np.sum(1 / (fixed[:, None] * norms), axis=0)
        left_w = harmonic / norms
        expected_deltas = np.sum(left_w * np.diff(scores[:, 3:], axis=1), axis=0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(cases=root / "cases.json", hard=root / "hard.json", paired=root,
                                   fresh=root, runs=root, output=root / "out.json", checkpoint_sha="fixture")
            cases = dict(calibration=[dict(z=p.tolist()) for p in points[:3]],
                         intervals=[dict(id=f"test-{i}", left=points[i].tolist(), right=points[i+1].tolist(),
                                         group="uniform", lr=1.) for i in (3, 4)])
            args.cases.write_text(json.dumps(cases))
            args.hard.write_text(json.dumps(dict(states={i: dict(valid=False, smiles=None) for i in ids},
                                                 candidates=[])))
            (root / "fresh-nesso.json").write_text("{}")
            (root / "summary.json").write_text(json.dumps(dict(status="completed", candidates=[])))
            with patch.object(replay, "read_outputs", return_value=(ids, scores, grad)):
                replay.compare(args)
            report = json.loads(args.output.read_bytes())
        all_seven = next(r for r in report["combinations"] if r["models"] == self.names)
        group = all_seven["local_equal_norm"]["groups"]["uniform"]
        self.assertEqual(group["n_evaluable"], 2)
        self.assertAlmostEqual(group["balanced"]["p95_abs"], np.quantile(abs(expected_deltas), .95))
        self.assertAlmostEqual(group["balanced"]["max_uphill"], max(expected_deltas))


if __name__ == "__main__":
    unittest.main()
