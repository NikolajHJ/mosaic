import numpy as np
from .cheap_directions import Secant, inverse_metric


def test_decoder_inverse_matches_direct_solve():
    g = np.array([2.0, 3.0, 4.0])
    j = np.array([[2.0, -1.0, 0.0], [0.0, 2.0, 0.5]])
    d, _, info = inverse_metric(g, j)
    expected = -np.linalg.solve(j.T @ j + info["ridge"] * np.eye(3), g)
    np.testing.assert_allclose(d, expected * np.linalg.norm(g) / np.linalg.norm(expected))
    assert g @ d < 0


def test_secant_skips_bad_pairs_and_preserves_norm():
    step = Secant()
    for x, a, count in [(0, 1, 0), (1, 0, 0), (1, 0, 0), (2, 2, 1)]:
        g = np.array([float(a), 1.0])
        d, _, info = step(np.array([x, 0]), g, None)
        assert info["pairs"] == count and g @ d < 0
        np.testing.assert_allclose(np.linalg.norm(d), np.linalg.norm(g))
