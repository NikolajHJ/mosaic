import numpy as np
from .research_readout import compare_paths, compressed, correlation, portfolio, stereo_free


def test_correlation_preserves_pairs_and_ties():
    r = correlation([1, 2, 2, 4, None], [3, 2, 2, 1, 6])
    assert r["n"] == 4
    np.testing.assert_allclose(r["interval"], [-1, -1])
    assert correlation([1] * 4, [1, 2, 3, 4])["rho"] is None


def test_hard_gain_ignores_invalid_argmax_and_unchanged_steps():
    r = dict(valid=True, smiles="CC", contact=-0.3, hard_contact=-0.2, latent=[1.0])
    s = dict(
        valid=False,
        smiles=None,
        contact=-0.4,
        hard_contact=-0.7,
        latent=[2.0],
        accepted=True,
        calls={"trial": 2},
        elapsed_seconds=2.0,
    )
    sample = compressed([r, s])
    assert sample["best"] == -0.2 and sample["hard"] == [-0.2, None]
    assert sample["distinct"] == 1 and not sample["end_valid"]
    replay = compare_paths([r, s], [r, s])
    assert replay["same"] == [True, False] and replay["similarity"] is None


def test_small_portfolios_and_stereochemistry():
    assert portfolio({})["diverse"]["n"] == 0
    assert portfolio({"CC": (-0.1, 1)})["diverse"]["n"] == 1
    assert stereo_free("C[C@H](O)C=O") == stereo_free("C[C@@H](O)C=O")
