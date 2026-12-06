import torch
import pytest
from experiments.vae.line_bond_study import compare, fit
from latentmol.models.line_bond import LineBondHead
from latentmol.representation import DecoderOutput, GraphSpec


def test_save_native_labels_when_smiles_readback_fails(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from rdkit import Chem

    from experiments.vae.decoder_coordination_pilot import motif_yield
    from experiments.vae.line_bond_study import native_motif_reader

    class Decoder(torch.nn.Linear):
        def forward(self, z):
            # Exercise the final partial batch, including a padded slot.
            assert z.flatten().tolist() == [2.0]
            a, c, b = (
                torch.zeros(1, 3, 10),
                torch.zeros(1, 3, 5),
                torch.zeros(1, 3, 3, 5),
            )
            a[:, :2, 1] = c[:, :, 2] = b[:, :, :, 1] = 10
            return DecoderOutput(a, c, b)

    errors = {}
    monitor = SimpleNamespace(batch=2, prior=torch.arange(3.0).reshape(3, 1))
    recover = native_motif_reader(
        Decoder(1, 1), monitor, GraphSpec(max_nodes=3), errors
    )
    path = tmp_path / "draws.json"
    path.write_text(
        json.dumps(dict(argmax=[None, None, "CC"], argmax_atom_counts=[0, 1, 2]))
    )
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda _: None)
    result = motif_yield(path, recover=recover)
    assert result["all"]["motifs"]["valid"]["count"] == 1
    assert errors["2"]["atoms"] == [1, 1, 0]
    with pytest.raises(ValueError, match="did not reproduce"):
        recover(2, "CCC")


def test_sender_gate():
    torch.manual_seed(34)
    head = LineBondHead(GraphSpec())
    h = torch.randn(1, 3, 3, 48)
    mass = torch.zeros(1, 3, 3)
    assert not head.messages(h, mass).any()
    mass[0, 0, 2] = 1.0
    msg = head.messages(h, mass)
    assert msg[0, 0, 1].norm() > 0 and not msg[0, 0, 2].any()
    assert head.messages(h, mass * 0.01)[0, 0, 1].norm() < msg[0, 0, 1].norm()


@pytest.mark.parametrize("passes", [1, 2])
def test_identity_equivariance_and_gradient(passes):
    torch.manual_seed(3)
    head = LineBondHead(GraphSpec(), passes)
    a = torch.randn(2, 5, 10, requires_grad=True)
    c = torch.randn(2, 5, 5, requires_grad=True)
    b = torch.randn(2, 5, 5, 5, requires_grad=True)
    raw = DecoderOutput(a, c, b)
    assert torch.equal(head(raw).bonds, raw.symmetric_bond_logits)
    torch.nn.init.normal_(head.out[-1].weight, std=0.1)
    y = head(raw)
    assert y.atoms is a and y.charges is c
    assert torch.equal(y.bonds, y.bonds.transpose(1, 2))
    assert (y.bonds - raw.symmetric_bond_logits).abs().max() <= 4
    p = [1, 4, 0, 3, 2]
    reordered = head(DecoderOutput(a[:, p], c[:, p], b[:, p][:, :, p]))
    torch.testing.assert_close(reordered.bonds, y.bonds[:, p][:, :, p])
    y.bonds[0, 0, 1, 1].backward()
    for g in (a.grad[0, 0], c.grad[0, 0], b.grad[0, 0, 2]):
        assert torch.isfinite(g).all() and g.norm() > 0


def test_training_and_compare(tmp_path):
    spec = GraphSpec(max_nodes=2)
    a = torch.zeros(2, 10)
    c = torch.zeros(2, 5)
    a[:, 1] = c[:, 2] = 5
    b = torch.zeros(2, 2, 5)
    target = torch.tensor([[0, 1], [1, 0]])
    valid = b.clone()
    valid[:, :, 1] = 3
    screens = []
    heads = fit(
        spec,
        ([(a, c, b, target)], [(a, c, valid, target)]),
        "cpu",
        tmp_path,
        lambda n, h, s: screens.append((n, s)),
        steps=2,
    )
    assert screens == [("one", 2), ("two", 2)]
    assert list(heads["one"].state_dict()) == list(heads["two"].state_dict())
    assert (
        heads["one"].out[-1].weight.norm() > 0
        and heads["two"].out[-1].weight.norm() > 0
    )
    x = dict(
        seed=1,
        targets=[],
        validation_rows=[],
        argmax=[None, "CCCCCC"],
        argmax_failure_detail=["disconnected", None],
        argmax_atom_counts=[6, 6],
    )
    y = dict(x, argmax=["c1ccccc1", None], argmax_failure_detail=[None, "valence"])
    pair = compare(dict(control=x, one=x, two=y))["two vs one"]
    assert (
        pair["validity"]["fixes"]
        == pair["validity"]["regressions"]
        == pair["aromatic_gains"]
        == 1
    )
