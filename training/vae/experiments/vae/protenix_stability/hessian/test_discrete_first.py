"""Regression tests for discrete selection and the straight-through surrogate."""

from types import SimpleNamespace
import numpy as np
import torch

from . import discrete_first as d


def test_hard_winner_precedes_soft_win_and_invalid_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(d, "decode", lambda model, mask, z: float(z[0]))

    def key(x):
        return "A" if x < 0.12 else "B" if x < 0.21 else "C"

    monkeypatch.setattr(d, "graph_id", key)
    monkeypatch.setattr(d, "_observe", lambda x, *args: dict(valid=x < 0.4, smiles=key(x)))
    monkeypatch.setattr(d, "gradient", lambda m, s, a, z, **k: (float(z[0]), np.array([-1.0])))
    monkeypatch.setattr(
        d, "hard_from_graph", lambda x: SimpleNamespace(to_relaxed=lambda spec: key(x))
    )
    score = SimpleNamespace(
        value=lambda x: dict(A=0.0, B=-0.3, C=-0.1)[x] if isinstance(x, str) else x
    )
    start = dict(step=0, latent=[0.0], smiles="A", valid=True, contact=0.0, hard_contact=0.0)
    rows = d.walk(SimpleNamespace(spec=None), score, None, start, False, tmp_path / "steps.json")
    assert rows[1]["smiles"] == "B" and rows[1]["contact"] > start["contact"]
    assert rows[1]["calls"]["hard"] == 2
    assert all(r["valid"] and r["hard_contact"] == -0.3 for r in rows[1:])
    assert all(not r["accepted"] for r in rows[2:])


def test_straight_through_uses_hard_value_and_soft_jacobian(monkeypatch):
    monkeypatch.setattr(
        d, "graph_from_decoder", lambda x, *args, **kw: d.RelaxedGraph(x.sigmoid(), x, x)
    )
    monkeypatch.setattr(
        d,
        "hard_from_graph",
        lambda g: SimpleNamespace(
            to_relaxed=lambda spec: d.RelaxedGraph(torch.ones_like(g.atoms), g.charges, g.bonds)
        ),
    )
    model = SimpleNamespace(decode=lambda x: x, spec=None)
    score = lambda g: (g.atoms.square().sum(), None)
    value, g = d.gradient(model, score, None, [0.0], straight=True)
    assert value == 1.0 and g[0] == 0.5
    value, g = d.gradient(model, score, None, [0.0], straight=False)
    assert value == 0.25 and g[0] == 0.25

    value, g = d.gradient(model, score, None, [0.0], alpha=0.5)
    assert value == 0.75**2 and g[0] == 2 * 0.75 * 0.25


def test_adaptive_chooses_first_acceptable_weight(monkeypatch):
    from collections import Counter

    monkeypatch.setattr(d, "decode", lambda *args: 0)
    monkeypatch.setattr(
        d, "hard_from_graph", lambda *args: SimpleNamespace(to_relaxed=lambda spec: 1)
    )
    monkeypatch.setattr(d, "blend", lambda soft, hard, alpha: alpha)
    model = SimpleNamespace(spec=None)
    # A deliberately non-monotonic response. Do not continue searching after 0.8.
    scorer = SimpleNamespace(value=lambda a: {0.5: -0.15, 0.8: -0.098}[a])
    c = Counter()
    weight, value = d.choose_blend(
        model, scorer, None, dict(contact=-0.2, hard_contact=-0.1, latent=[]), c
    )
    assert c["calibration"] == 2 and weight == 0.8 and abs(value + 0.1) < 0.005


def test_temperature_budget_includes_every_categorical_site():
    from .confidence_temperature import choose

    x = torch.tensor([[2.0, 1.0], [3.0, 1.0]])
    t = choose([x, x], 0.05)
    mass = lambda k: float(2 * torch.softmax(x.double() / k, dim=-1)[:, 1].sum())
    assert mass(t) <= 0.050000001 and mass(1.001 * t) > 0.05
    assert choose([torch.zeros((1, 2))], 0.005) is None
    assert choose([100 * x], 0.005) == 1.0


def test_frozen_anchor_uses_actual_derivative_of_mixed_input(monkeypatch):
    monkeypatch.setattr(
        d, "graph_from_decoder", lambda x, *args, **kw: d.RelaxedGraph(x.sigmoid(), x, x)
    )
    model = SimpleNamespace(decode=lambda x: x, spec=None)
    score = lambda g: (g.atoms.square().sum(), None)

    anchor = d.RelaxedGraph(torch.ones(1, 1), torch.zeros(1, 1), torch.zeros(1, 1))
    mix = d.fixed_anchor_transform(anchor, 0.5)

    # The anchor continues to be 1 even as the latent moves across the
    # decoder argmax boundary at zero.
    for point in (-0.05, 0.05):
        loss, grad = d.gradient(model, score, None, [point], transform=mix)
        p = 1.0 / (1.0 + np.exp(-point))
        np.testing.assert_allclose(loss, (0.5 * (1.0 + p)) ** 2, rtol=2e-6)
        np.testing.assert_allclose(grad[0], 0.5 * (1.0 + p) * p * (1.0 - p), rtol=2e-6)
