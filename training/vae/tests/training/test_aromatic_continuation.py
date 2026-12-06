import json
from unittest.mock import Mock

import pytest

from experiments.vae.aromatic_continuation import AromaticContinuation, compare_panel


def panel(valid=11427, argmax=15194, exact=1942, aromatic=354, amide=1079):
    return dict(
        seed=101, categorical_seed=102, validation_rows=[0, 1], prior_points=16384, validation_points=2048,
        prior_valid=argmax, reconstruction_exact=exact,
        prior_categorical_motifs=dict(valid=valid, distinct_valid_aromatic=aromatic,
                                      distinct_valid_amide=amide, distinct_nonempty_scaffolds=11065),
    )


tolerances = dict(sampled_validity=0.02, argmax_validity=0.02, reconstruction=0.005)


def test_observed_tradeoff_is_allowed_and_larger_validity_drop_fails():
    baseline = panel()
    observed = compare_panel(baseline, panel(11192, 14960, 1941, 495, 1210), tolerances)
    assert observed["both_motifs_improved"] and all(observed["quality"].values())
    result = compare_panel(baseline, panel(valid=11099, argmax=14866, exact=1931), tolerances)
    assert not any(result["quality"].values())
    with pytest.raises(ValueError, match="Evaluation membership changed"):
        compare_panel(baseline, dict(panel(), validation_rows=[1, 0]), tolerances)


def test_guard_checks_quality_early_and_requires_both_motif_gains_at_endpoint(tmp_path):
    recipe = dict(updates=2000, tolerances=tolerances)
    guard = AromaticContinuation(recipe)
    guard.directory = tmp_path
    guard.initial_update = 10
    guard.monitor = Mock()
    guard.monitor.record.side_effect = [panel(), panel(), None, panel(aromatic=400)]
    assert guard.record(None, {"updates": 10})
    assert guard.record(None, {"updates": 522})
    assert guard.record(None, {"updates": 523})
    assert not guard.record(None, {"updates": 2010})
    result = json.loads((tmp_path / "decision-2000.json").read_bytes())
    assert result["final"] and not result["passed"]
    assert all(result["quality"].values())
