from collections import Counter

import numpy as np
import pytest
import torch
from experiments.vae.compact_aromatic_competition import competitive_output
from experiments.vae.compact_aromatic_prior import conditional_gaussian, score_shift
from experiments.vae.compact_aromatic_structured import proposals, shared_ring_output
from experiments.vae.compact_aromatic_targets import aromatic_targets
from latentmol.chemistry import encode_canonical_smiles, inspect_graph
from latentmol.models.line_bond import LineBondHead
from latentmol.representation import DecoderOutput, GraphSpec
from rdkit import Chem, rdBase


@pytest.mark.parametrize(
    "smiles, order, close",
    [("C1CCCCC1", True, False), ("CCCCCC", False, True), ("c1ccccc1", False, False)],
)
def test_verified_ring_and_closure_teachers(smiles, order, close):
    spec = GraphSpec(max_nodes=8)
    labels = encode_canonical_smiles(smiles, spec)
    a, q, b = (np.asarray(labels[k]) for k in ("atom_types", "charges", "bond_types"))
    with rdBase.BlockLogs():
        target = aromatic_targets(a, q, b, spec)
    assert (target.order is not None, target.closure is not None) == (order, close)
    for changed in (target.order, target.closure):
        if changed is None:
            continue
        result = inspect_graph(a, q, changed, spec)
        mol = Chem.MolFromSmiles(result.smiles)
        assert any(edge.GetIsAromatic() for edge in mol.GetBonds())
        assert ((b == 0) & (changed != 0)).sum() == 2 * close


@pytest.mark.parametrize("depth", [0, 3, 5])
def test_deeper_shared_head_retains_identity_and_gradient(depth):
    torch.manual_seed(463)
    head = LineBondHead(GraphSpec(max_nodes=6), depth)
    a, c, b = (
        torch.randn(shape, requires_grad=True)
        for shape in ((2, 6, 10), (2, 6, 5), (2, 6, 6, 5))
    )
    raw = DecoderOutput(a, c, b)
    assert torch.equal(head(raw).bonds, raw.symmetric_bond_logits)
    torch.nn.init.normal_(head.out[-1].weight, std=0.1)
    out = head(raw).bonds
    assert torch.equal(out, out.transpose(1, 2))
    assert (out - raw.symmetric_bond_logits).abs().max() <= 4
    order = [4, 1, 3, 0, 5, 2]
    moved = head(DecoderOutput(a[:, order], c[:, order], b[:, order][:, :, order]))
    torch.testing.assert_close(moved.bonds, out[:, order][:, :, order])
    out[0, 0, 1, 4].backward()
    assert torch.isfinite(b.grad).all()


def test_prior_transforms_are_finite_and_preserve_repeatability():
    torch.manual_seed(100)
    z = torch.randn(256, 8)
    model = torch.nn.Linear(8, 2).requires_grad_(False)
    mean, root = conditional_gaussian(z, z[:, 1] > 0)
    assert root.shape == (8, 8) and mean[1] > 0
    with torch.no_grad():
        moved = score_shift(model, z, 2.5, 0.5)
        repeated = score_shift(model, z, 2.5, 0.5)
    torch.testing.assert_close(moved.norm(dim=-1), z.norm(dim=-1))
    assert torch.equal(moved, repeated)
    assert (model(moved)[:, 0] > model(z)[:, 0]).float().mean() > 0.9


def test_shared_aromatic_ring_crosses_argmax_together():
    spec = GraphSpec(max_nodes=8)
    graph = encode_canonical_smiles("CCCCCC", spec)
    fields = ("atom_types", "charges", "bond_types")
    labels = [torch.as_tensor(graph[k])[None].long() for k in fields]
    vectors = [
        torch.nn.functional.one_hot(y, len(v)).float() * 5
        for y, v in zip(
            labels,
            (spec.atomic_numbers, spec.formal_charges, spec.bond_names),
            strict=True,
        )
    ]
    raw = DecoderOutput(*vectors)
    _, indices, closed, verified = proposals(raw, spec, 3, "carbon", labels=Counter())
    assert not closed.any() and verified == [True]
    score = torch.tensor([2.0], requires_grad=True)
    on = shared_ring_output(raw, spec, indices, score, 1, torch.ones(1))
    off = shared_ring_output(raw, spec, indices, score, 3, torch.ones(1))
    back = shared_ring_output(raw, spec, indices, score, 1, torch.zeros(1))
    assert torch.equal(raw.bonds.argmax(-1), off.bonds.argmax(-1))
    assert torch.equal(raw.bonds, back.bonds)
    assert (on.bonds.argmax(-1) == 4).sum() == 12
    for route in torch.linspace(0, 1, 21):
        middle = shared_ring_output(raw, spec, indices, score, 1, route[None])
        assert int((middle.bonds.argmax(-1) == 4).sum()) in (0, 12)
    graph = on.harden(spec)
    assert (
        inspect_graph(graph.atoms[0], graph.charges[0], graph.bonds[0], spec).smiles
        == "c1ccccc1"
    )
    on.bonds[..., 4].sum().backward()
    assert score.grad.item() == 12

    tied = tuple(torch.cat((field, field), dim=0) for field in indices)
    tied_score = torch.tensor([2.0, 2.0])
    blocked = competitive_output(raw, spec, tied, tied_score, 1, torch.ones(1), 0.02)
    assert torch.equal(blocked.bonds.argmax(-1), raw.bonds.argmax(-1))
    strongest = torch.tensor([2.002, 2.0], requires_grad=True)
    confident = competitive_output(raw, spec, tied, strongest, 1, torch.ones(1), 0.02)
    assert (confident.bonds.argmax(-1) == 4).sum() == 12
    confident.bonds[..., 4].sum().backward()
    assert strongest.grad[0] > 0 and strongest.grad[1] < 0
