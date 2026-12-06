"""Matched evaluation and differentiable correction invariants."""

import gzip
import json

import numpy as np
import pytest
import torch
from experiments.vae.research_panel import score, summarize
from experiments.vae.research_residual import preserve_labels
from latentmol.models.bridge_attention import BridgeAttention
from latentmol.models.competing_bond_head import CompetingBondHead
from latentmol.models.path_bond_head import PathBondHead, resistance
from latentmol.models.recurrent_bond_gate import BondRiskGate
from latentmol.representation import DecoderOutput, GraphSpec


def test_paired_graph_identity(tmp_path):
    sp = GraphSpec(max_nodes=3)
    a = np.array([1, 3, 0])
    c = np.array([2, 2, 2])
    b = np.zeros((3, 3), dtype=int)
    broken = score((a, c, b), sp)
    b[0, 1] = b[1, 0] = 1
    ok = score((a, c, b), sp)
    order = [2, 1, 0]
    assert score((a[order], c[order], b[np.ix_(order, order)]), sp) == ok
    assert ok["smiles"] == "CO"
    path = tmp_path / "data.gz"
    with gzip.open(path, "wt") as stream:
        for x, y in [(broken, ok), (ok, ok), (ok, broken), (broken, ok)]:
            print(
                json.dumps({"target": "CO", "outputs": {"base": x, "new": y}}),
                file=stream,
            )
    result = summarize(path)
    assert result["results"]["new"]["unique_valid"] == 1
    pair = result["pairs"]["new vs base"]["exact"]
    assert (pair["gained"], pair["lost"], pair["pp"]) == (2, 1, 25.0)


def test_edge_marginal():
    # On a uniformly weighted triangle each edge belongs to two of three trees.
    w = 1 - torch.eye(3)[None]
    assert (resistance(w, 1e-7) * w)[0, 0, 2] == pytest.approx(2 / 3, abs=1e-6)


def test_capacity_labels_and_gradient():
    from experiments.vae.research_bridge import labels

    spec = GraphSpec(max_nodes=3)
    a = np.array([1, 1, 0])
    c = np.array([2, 2, 2])
    b = np.zeros((3, 3), dtype=int)
    target = b.copy()
    target[0, 1] = target[1, 0] = 1
    h, added = labels(spec, a, c, b, target)
    assert h.tolist() == [1, 1, -1] and np.array_equal(added, target)
    layer = BridgeAttention(spec)
    raw = DecoderOutput(
        *(
            torch.nn.functional.one_hot(torch.tensor(x, dtype=torch.long), d)
            .float()[None]
            .requires_grad_()
            for x, d in zip((a, c, b), (10, 5, 5))
        )
    )
    loss = layer.objective(raw, torch.tensor(added)[None], torch.tensor(h)[None], 1.0)
    loss.backward()
    assert (
        torch.isfinite(raw.bonds.grad).all() and layer.edge[-1].weight.grad.norm() > 0
    )
    x = layer(raw)
    assert torch.equal(x.bonds, x.bonds.transpose(1, 2))


@pytest.mark.parametrize("kind", [PathBondHead, CompetingBondHead])
def test_path_head_invariants(kind):
    torch.manual_seed(123)
    s = GraphSpec(max_nodes=5)
    layer = kind(s)
    a = torch.randn(2, 5, 10, requires_grad=True)
    c = torch.randn(2, 5, 5, requires_grad=True)
    b = torch.randn(2, 5, 5, 5, requires_grad=True)
    raw = DecoderOutput(a, c, b)
    if kind is PathBondHead:
        assert torch.equal(layer(raw).bonds, raw.symmetric_bond_logits)
    else:
        # Null action and real edits share a normalized budget.
        logp = layer.attention(raw, 1.0)[-1]
        torch.testing.assert_close(logp.exp().sum(-1), torch.ones(2))
        assert layer.supervision(raw, raw.harden(s).bonds.long()).isfinite()
    with torch.no_grad():
        layer.pred[-1].weight.normal_(std=0.05)
    y = layer(raw)
    gate = BondRiskGate(s)
    torch.testing.assert_close(gate.step(raw, raw).bonds, raw.symmetric_bond_logits)
    assert torch.isfinite(gate.step(raw, y).bonds).all()
    assert torch.equal(y.bonds, y.bonds.transpose(1, 2))
    perm = [3, 0, 4, 1, 2]
    r = layer(DecoderOutput(a[:, perm], c[:, perm], b[:, perm][:, :, perm]))
    torch.testing.assert_close(r.bonds, y.bonds[:, perm][:, :, perm])
    y.bonds[0, 0, 1, 1].backward()
    for t in (a, b, c):
        assert torch.isfinite(t.grad).all() and t.grad.norm() > 0


def test_safe_label_move():
    x = torch.tensor([[[1.0, 0.0], [2.0, 0.0]]])
    mask = torch.tensor([[True, False]])
    assert preserve_labels(x, x, mask) == 0
    y = x.flip(-1).requires_grad_()
    preserve_labels(x, y, mask).backward()
    assert y.grad[0, 0, 0] < 0 and not y.grad[0, 1].any()


def test_confirmation_threshold():
    from experiments.vae.research_report import interval

    assert interval(49544, 50000)[0] > 0.99
    assert interval(49543, 50000)[0] < 0.99
    assert interval(49544, 50000, 0.025)[0] < 0.99
    assert interval(49592, 50000, 0.025)[0] > 0.99


def test_recycling_is_one_differentiable_model():
    from latentmol.models.bond_attention_correction import BondCorrection
    from latentmol.models.recycled_bonds import RecycledBonds

    spec = GraphSpec(max_nodes=4)
    x = DecoderOutput(
        torch.randn(1, 4, 10),
        torch.randn(1, 4, 5),
        torch.randn(1, 4, 4, 5, requires_grad=True),
    )
    layers = {
        "g": BondCorrection(spec),
        "a": CompetingBondHead(spec),
        "b": BridgeAttention(spec),
    }
    gate = BondRiskGate(spec)
    for name in ("Bggggg", "AAA"):
        tail = RecycledBonds(layers, gate, name).eval().requires_grad_(False)
        common = dict(tail.matched(x, [name[:1], name]))
        y = tail(x)
        assert torch.equal(y.bonds, common[name].bonds)
        (grad,) = torch.autograd.grad(y.bonds.sum(), x.bonds)
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_frozen_tail_rejects_changed_weights(tmp_path):
    from latentmol.models.confirmed_tail import load_refinement

    (tmp_path / "graph-3000.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong frozen"):
        load_refinement(GraphSpec(), "graph", tmp_path)
    changed = GraphSpec(formal_charges=(2, 1, 0, -1, -2))
    with pytest.raises(ValueError, match="vocabulary"):
        load_refinement(changed, "graph", tmp_path)


def test_pinned_refinement_preserves_fp32_under_autocast():
    from latentmol.models.bond_attention_correction import BondCorrection
    from latentmol.models.confirmed_tail import FrozenRefinement

    s = GraphSpec(max_nodes=4)
    x = DecoderOutput(
        torch.randn(1, 4, 10).bfloat16(),
        torch.randn(1, 4, 5).bfloat16(),
        torch.randn(1, 4, 4, 5).bfloat16().requires_grad_(),
    )
    tail = FrozenRefinement(
        {"g": BondCorrection(s), "b": BridgeAttention(s)}, BondRiskGate(s), "Bg"
    ).requires_grad_(False)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = tail(x)
    assert y.bonds.dtype == torch.float32
    (grad,) = torch.autograd.grad(y.bonds.sum(), x.bonds)
    assert grad.isfinite().all() and grad.norm() > 0


def test_disjoint_confirmation_and_legacy_panels(monkeypatch):
    from experiments.vae import research_panel as panel

    class Corpus:
        def __init__(self, *args, **kwargs):
            self.manifest = {
                "provenance": {
                    "source_counts": {"test": 7},
                    "added_holdouts_per_split": 12,
                    "added_holdout_source": "pubchem",
                }
            }

        def split(self, key):
            assert key == "test"
            return self

        def __len__(self):
            return 19

    monkeypatch.setattr(panel, "BalancedSparseCorpus", Corpus)
    cfg = {"data": "none", "data_sha256": "none"}
    _, a = panel.validation(cfg, 42, 6, "test")
    _, b = panel.validation(cfg, 43, 6, "test", exclude=(42, 6))
    _, c = panel.validation(cfg, 44, 7, "test", legacy=True)
    assert sorted(a + b + c) == list(range(19))
    assert sorted(c) == list(range(7))


def test_single_slot_attention_only_has_no_change():
    spec = GraphSpec(max_nodes=1)
    raw = DecoderOutput(
        torch.zeros(1, 1, 10), torch.zeros(1, 1, 5), torch.zeros(1, 1, 1, 5)
    )
    net = CompetingBondHead(spec)
    assert torch.equal(raw.bonds, net(raw).bonds)
    assert net.supervision(raw, torch.zeros(1, 1, 1, dtype=torch.long)) == 0


def test_gallery_keeps_failure_reasons_and_gains():
    from experiments.vae.research_gallery import includes, molecule

    a = {"smiles": None, "reason": "<invalid>", "rings": 0, "amide": False}
    b = {"smiles": "c1ccccc1", "rings": 1, "amide": False}
    assert list(includes(a, b)) == ["First draws", "Validity fixes", "Aromatic gains"]
    assert "&lt;invalid&gt;" in molecule(a)
    assert "<svg" in molecule(b)
