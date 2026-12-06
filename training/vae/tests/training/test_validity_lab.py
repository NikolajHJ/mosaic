"""CPU integration and regression tests. No research checkpoint needed."""

from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import pytest

from experiments.vae.submit_validity_lab import plan
from experiments.vae.validity_lab import edit_probe, transition_probe
from experiments.vae.validity_lab_audit import audit, audit_failure, classify
from experiments.vae.validity_lab_heads import fit_head, HEADS
from experiments.vae.validity_lab_prior import standardize
from experiments.vae.validity_lab_report import report
from experiments.vae.submit_bridge_confirmation import read
from latentmol.chemistry import inspect_graph
from latentmol.experiments import write_json
from latentmol.guidance.validity_lab import safe_delta, whole_target_loss, SharedBondCorrection
from latentmol.models.bond_attention_correction import correction_loss
from latentmol.representation import DecoderOutput, GraphSpec


class Swap(nn.Module):
    """Two valid chains separated by an interval with an isolated atom."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, z):
        x = z[:, 0] + self.bias
        a = torch.zeros(len(z), 3, 10)
        c = torch.zeros(len(z), 3, 5)
        a[:, :, 1] = 5.0
        c[:, :, 2] = 5.0
        b = torch.full((len(z), 3, 3, 5), -9.0)
        b[:, :, :, 0] = 0.0
        b[:, 1, 2, 1] = b[:, 2, 1, 1] = 4.0
        b[:, 0, 1, 1] = b[:, 1, 0, 1] = -x - 0.04
        b[:, 0, 2, 1] = b[:, 2, 0, 1] = x - 0.04
        return DecoderOutput(a, c, b)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Swap()
        self.config = SimpleNamespace(latent=2)
        self.spec = GraphSpec(max_nodes=3)

    def decode(self, z):
        return self.decoder(z)


def test_audit_and_every_head(tmp_path):
    bank = tmp_path / "audit"
    bank.mkdir()
    audit(Toy(), bank, points=512, traces=48, keep=64)
    data = read(bank / "audit.json")
    assert data["transitions"]["attachment_swap"] > 0 and data["counts"]["usable_transitions"] > 0
    # Both single bridges and the simultaneous closure can be valid.
    assert sum(data["counts"].get("alternatives_" + str(n), 0) for n in (2, 3, 4)) > 0
    transition_probe(Toy(), bank)
    assert read(bank / "transition-probe.json")["groups"]["all"]["n"] > 0
    for arm in HEADS:
        out = tmp_path / arm
        out.mkdir()
        model = Toy()
        screens = []
        assert fit_head(model, out, arm, screens.append, steps=2)
        assert screens == ["step-2"] and model.decoder[0].bias.grad is None
        edit_probe(model.eval().requires_grad_(False), out, points=4, steps=2)
        transition_probe(model, out)
        assert read(out / "edit-probe.json")["steps"][0]["target_won"] == 0


def test_overlap_and_occupancy():
    spec = GraphSpec(max_nodes=7)
    a, c, b = np.ones(7, int), np.full(7, 2), np.zeros((7, 7), int)
    b[0, 1:6] = b[1:6, 0] = 1
    tags = audit_failure(a, c, b, spec, inspect_graph(a, c, b, spec))
    assert "disconnected" in tags and "AtomValenceException" in tags
    m = np.zeros((7, 7), int)
    for i in range(5):
        m[i, i + 1] = m[i + 1, i] = 1
    right = m.copy()
    right[5, 6] = right[6, 5] = 1
    left = a.copy()
    left[6] = 0
    tags, pair = classify((left, c, m), (a, c, m), (a, c, right), spec)
    assert "occupied_before_attachment" in tags and not pair


def test_projection():
    g = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([-1.0, 1.0, 0.0])]
    d = torch.tensor([2.0, 3.0, 1.0])
    result = safe_delta(d, g)
    torch.testing.assert_close(result, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.equal(safe_delta(-d, g), -d)


def test_whole_assignment_and_equivariance():
    model = Toy()
    raw = model.decode(torch.zeros(2, 2))
    head = SharedBondCorrection(model.spec)
    pred = head(raw)
    assert torch.equal(pred.bonds, raw.bonds)
    options = [model.decode(torch.full((2, 2), x)).harden(model.spec).bonds for x in (-1.0, 1.0)]
    target = torch.stack(options, 1)
    value = whole_target_loss(raw, pred, target)
    assert value > 0
    torch.testing.assert_close(value, correction_loss(raw, pred, options[0]))
    value.backward()
    torch.optim.SGD(head.parameters(), 0.01).step()
    p = [1, 2, 0]
    shuffled = head(DecoderOutput(raw.atoms[:, p], raw.charges[:, p], raw.bonds[:, p][:, :, p]))
    torch.testing.assert_close(shuffled.bonds, head(raw).bonds[:, p][:, :, p])


def test_common_support_and_plan():
    def sample(s, n):
        return dict(argmax=s, argmax_atom_counts=n)

    match = standardize(dict(a=sample(["CC", None, None], [2, 2, 3]), b=sample(["CC", "C"], [2, 1])))
    assert match["common_counts"] == {2: 1} and match["results"]["a"]["valid"] == 0.5
    assert plan(["transition", "flow"]) == ["audit", "prior", "flow", "head", "scratchpad", "transition"]


def test_report(tmp_path):
    for arm, smi in (("audit", [None, "CCC"]), ("head", ["c1ccccc1", None])):
        folder = tmp_path / arm / "fresh"
        folder.mkdir(parents=True)
        write_json(
            folder / "draws.json",
            dict(
                seed=26120642,
                validation_rows=[],
                targets=[],
                argmax=smi,
                argmax_failure_detail=["disconnected" if x is None else None for x in smi],
            ),
        )
        result = dict(
            points=2, valid=1, yields={"all": {"motifs": {"aromatic": {"count": int(arm == "head")}}}}
        )
        write_json(folder.parent / "summary.json", dict(identity={}, results=dict(fresh=result)))
    pair = report(tmp_path, points=2)["pairs"]["head vs audit"]
    assert pair["validity"]["fixes"] == pair["validity"]["regressions"] == pair["aromatic_gains"] == 1
    with pytest.raises(ValueError):
        report(tmp_path)


def test_prior_pipeline(tmp_path, monkeypatch):
    from experiments.vae import validity_lab_prior as prior

    monkeypatch.setattr(prior, "FIT_ROWS", 32)

    class Encoder(nn.Module):
        def forward(self, graph, **kwargs):
            x = graph.atoms[:, :2].float() * 0.4
            return x, torch.zeros_like(x)

    model = Toy()
    model.encoder = Encoder()
    rows = [
        dict(
            atoms=torch.ones(3, dtype=torch.long),
            charges=torch.zeros(3, dtype=torch.long),
            bonds=torch.zeros(3, 3, dtype=torch.long),
        )
    ] * 64
    for flow in (False, True):
        fitted = prior.fit_transport(model, rows, tmp_path, flow, steps=2)
        z, _ = fitted.encoder(prior.collate_graphs(rows[:4]))
        torch.testing.assert_close(fitted.decode(z).bonds, model.decode(torch.full((4, 2), 0.4)).bonds)
        edit_probe(fitted, tmp_path, points=4, steps=2)
