from collections import Counter

import pytest
import torch
from torch.nn import functional as F

from experiments.vae.aromatic_replay import build_ring_bank, build_valid_anchors, ring_replay_loss, score_ring_bank
from latentmol.chemistry import encode_smiles
from latentmol.datasets.data import collate_graphs
from latentmol.guidance.direct_motif import _verified_sites, direct_motif_loss, scheduled_direct_motif
from latentmol.representation import DecoderOutput, GraphSpec


def decoded_molecules(smiles):
    spec = GraphSpec(max_nodes=12)
    rows = []
    for value in smiles:
        encoded = encode_smiles(value, spec)
        rows.append({dst: torch.tensor(encoded[src], dtype=torch.long) for dst, src in (
            ("atoms", "atom_types"), ("charges", "charges"), ("bonds", "bond_types"))})
    graph = collate_graphs(rows)
    logits = tuple((F.one_hot(x, classes).float() * 5).requires_grad_()
                   for x, classes in zip((graph.atoms, graph.charges, graph.bonds),
                                         (len(spec.atomic_numbers), len(spec.formal_charges), len(spec.bond_names))))
    return DecoderOutput(*logits), spec


@pytest.mark.parametrize(("motif", "skeletons", "target", "count"), [
    ("amide", ["CC(N)O", "COC"], "DOUBLE", 1),
    ("aromatic", ["C1=CC=CCC1", "C1CCCCC1"], "AROMATIC", 6),
])
def test_verified_edits_are_sparse_symmetric_and_exclude_negative_graphs(motif, skeletons, target, count):
    out, spec = decoded_molecules(skeletons)
    sites, guards = _verified_sites(out, spec, motif)
    assert len(sites) == 1 and len(sites[0]) == count
    assert Counter(klass for _, _, _, klass in sites[0]) == {spec.bond_names.index(target): count}
    loss, stats = direct_motif_loss(out, spec, motif=motif, draws=2)
    loss.backward()
    assert loss.isfinite() and stats["sites"] == 1 and stats["guard_edges"] <= 8
    assert out.atoms.grad is None and out.charges.grad is None
    torch.testing.assert_close(out.bonds.grad, out.bonds.grad.transpose(1, 2))
    assert not torch.count_nonzero(out.bonds.grad[1])
    allowed = {tuple(sorted((i, j))) for _, i, j, _ in [*sites[0], *guards]}
    active = {(i, j) for i, j in out.bonds.grad[0].abs().sum(-1).triu(1).nonzero().tolist()}
    assert active <= allowed
    assert all(out.bonds.grad[r, i, j, label] < 0 for r, i, j, label in sites[0])


def test_weakest_ring_edge_and_candidate_cap():
    out, spec = decoded_molecules(["C1=CC=CCC1", "C1=CC=CCC1"])
    [[weak, strong, *_]], _ = _verified_sites(
        DecoderOutput(out.atoms[:1], out.charges[:1], out.bonds[:1]), spec, "aromatic")
    with torch.no_grad():
        for edge, value in ((weak, -4.), (strong, 4.)):
            row, i, j, label = edge
            out.bonds[row, i, j, label] = out.bonds[row, j, i, label] = value
    loss, stats = direct_motif_loss(out, spec, motif="aromatic", draws=1)
    loss.backward()
    assert stats["inspected"] == stats["sites"] == 1
    assert out.bonds.grad[weak].abs() > out.bonds.grad[strong].abs()
    assert not torch.count_nonzero(out.bonds.grad[1])


def test_direct_motif_cadence_uses_the_parent_counter():
    policy = {"motif": "amide", "weight": 0.1, "draws": 16, "every_updates": 4}
    config = {"parent_updates": 100, "direct_motif": policy}
    assert scheduled_direct_motif(config, 102, 48) is None
    assert scheduled_direct_motif(config, 103, 48) == policy
    with pytest.raises(ValueError, match="Invalid direct motif"):
        scheduled_direct_motif(config, 103, 8)


def test_capped_existing_rings_support_mixed_lengths_and_limit_edits():
    out, spec = decoded_molecules(["C1CCOC1", "C1CCCCC1", "CCO", "C1CCCCC1", "C1CCCCC1", "C1CCCCC1"])
    sites, guard = _verified_sites(out, spec, "aromatic", "capped_existing_rings")
    assert len(sites) == 4 and {len(site) for site in sites} == {5, 6}
    assert all(row != 2 for site in sites for row, _, _, _ in site)
    loss, stats = direct_motif_loss(out, spec, motif="aromatic", draws=6, proposal="capped_existing_rings")
    loss.backward()
    assert loss.isfinite() and stats["sites"] == 4 and len(guard) <= 32
    assert out.bonds.grad.isfinite().all()
    assert not torch.count_nonzero(out.bonds.grad[2])


def test_ring_replay_rechecks_mapping_and_measures_completed_chemistry():
    from types import SimpleNamespace

    output, spec = decoded_molecules(["C1=CC=CCC1"])

    class FixedDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bonds = torch.nn.Parameter(output.bonds)

        def forward(self, z):
            return DecoderOutput(output.atoms.expand(len(z), -1, -1), output.charges.expand(len(z), -1, -1),
                                 self.bonds.expand(len(z), -1, -1, -1))

    class Model(torch.nn.Module):
        spec = None
        config = SimpleNamespace(latent=4)

        def __init__(self):
            super().__init__()
            self.decoder = FixedDecoder()

        def decode(self, z):
            return self.decoder(z)

    model = Model().eval()
    model.spec = spec
    bank, counts = build_ring_bank(model, draws=2, seed=4)
    anchors = build_valid_anchors(model, draws=2, seed=5)
    assert counts["verified"] == 2 and score_ring_bank(model, bank)["completed"] == 0
    model.train()
    loss, detail = ring_replay_loss(model, bank, anchors=anchors, anchor_weight=2.)
    loss.backward()
    assert model.decoder.training and detail["sites"] == 2
    assert detail["anchors"] == 2 and detail["anchor_loss"] < 1e-6
    assert model.decoder.bonds.grad.norm() > 0
    with torch.no_grad():
        for left, right, label in bank[0].perimeter:
            model.decoder.bonds[0, left, right, label] = model.decoder.bonds[0, right, left, label] = 8
    assert score_ring_bank(model.eval(), bank)["same_site_completed"] == 2
    with torch.no_grad():
        left, right, _ = bank[0].perimeter[0]
        model.decoder.bonds[0, left, right, 0] = model.decoder.bonds[0, right, left, 0] = 10
    _, detail = ring_replay_loss(model, bank, anchors=anchors, anchor_weight=2.)
    assert detail["sites"] == 0 and detail["anchor_loss"] > 0
