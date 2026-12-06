import numpy as np
import pytest
import torch

from experiments.vae.whole_ring import assignments, molecule, whole_ring_nll
from experiments.vae.whole_ring_protocol import paired_changes
from experiments.vae.aromatic_replay import ReplayAnchor, _anchor_loss
from latentmol.chemistry import encode_smiles
from latentmol.guidance.aromatic_sites import aromatic_candidates
from latentmol.representation import DecoderOutput, GraphSpec


@pytest.mark.parametrize("smiles, expected", [("CC1=CC=CCC1", 3), ("C1COC=C1", 2)])
def test_equivalent_whole_assignments_and_gradients(smiles, expected):
    spec = GraphSpec(max_nodes=12)
    graph = encode_smiles(smiles, spec)
    a, c, b = (np.asarray(graph[k]) for k in ("atom_types", "charges", "bond_types"))
    mol = molecule(a, c, b, spec)
    logits = np.zeros((len(a), len(a), len(spec.bond_names)))
    ((_, perimeter),) = aromatic_candidates(mol, np.flatnonzero(a), logits, spec.bond_names.index("AROMATIC"),
                                           require_unsaturation=True)
    allowed = assignments(a, c, b, spec, perimeter, mol)
    assert len(set(allowed)) == len(allowed) == expected
    edge_logits = torch.randn(len(perimeter), 5, generator=torch.Generator().manual_seed(42), requires_grad=True)
    probabilities = edge_logits.softmax(-1)
    union = sum(probabilities[torch.arange(len(perimeter)), labels].prod() for labels in allowed)
    loss = whole_ring_nll(edge_logits, allowed)
    torch.testing.assert_close(loss, -union.log() / len(perimeter))
    grad, = torch.autograd.grad(loss, edge_logits)
    assert grad.isfinite().all() and (grad.abs().sum(-1) > 0).all()
    assert (grad[:, 0] > 0).all()


def test_paired_changes_preserve_loss_and_gain_even_with_no_net_change():
    def row(ok, ring=False):
        return dict(valid=ok, aromatic=ring, failure=None if ok else "sanitization")
    old = dict(categorical=[row(True), row(False)])
    new = dict(categorical=[row(False), row(True, True)])
    summary = paired_changes(old, new)["categorical"]
    assert summary["valid_gained"] == summary["valid_lost"] == summary["lost_to_sanitization"] == 1
    assert summary["aromatic_gained"] == 1


def test_protection_leaves_selected_edges_free_and_pushes_back_on_external_changes():
    source = DecoderOutput(torch.zeros(3, 2), torch.zeros(3, 3), torch.zeros(3, 3, 5))
    anchor = ReplayAnchor(torch.zeros(4), source, torch.ones(3, dtype=torch.bool))
    logits = source.bonds.clone()
    logits[0, 1, 4] = logits[1, 0, 4] = 3
    logits[0, 2, 1] = logits[2, 0, 1] = 3
    logits.requires_grad_()
    decoded = DecoderOutput(source.atoms[None], source.charges[None], logits[None])
    excluded = torch.zeros(1, 3, 3, dtype=torch.bool)
    excluded[0, 0, 1] = excluded[0, 1, 0] = True
    loss = _anchor_loss(decoded, [anchor], exclude_pairs=excluded)
    gradient, = torch.autograd.grad(loss, logits)
    assert loss > 0 and gradient[0, 2, 1] > 0
    assert not gradient[0, 1].count_nonzero()
