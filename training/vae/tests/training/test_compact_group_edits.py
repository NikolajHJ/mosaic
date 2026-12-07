import torch
from experiments.vae.compact_group_edits import apply_edit, proposals, valence_feasible
from latentmol.representation import DecoderOutput, GraphSpec, HardGraphBatch


def test_paired_edit_updates_both_edges_and_retains_gradient():
    bonds = torch.zeros(2, 4, 4, 4, requires_grad=True)
    graph = DecoderOutput(torch.zeros(2, 4, 3), torch.zeros(2, 4, 3), bonds)
    edits = torch.tensor([[[0, 1, 2], [1, 2, 3]], [[0, 1, 2], [0, 1, 2]]])
    margins = torch.tensor([0.5, 0.5], requires_grad=True)
    raw = apply_edit(graph, edits, margins, torch.ones(2))
    torch.testing.assert_close(raw.bonds, raw.bonds.transpose(1, 2))
    assert raw.bonds[0, 0, 1, 2] == raw.bonds[0, 1, 2, 3] == raw.bonds[1, 1, 0, 2]
    assert raw.bonds.count_nonzero() == 6
    raw.bonds.square().sum().backward()
    assert torch.isfinite(bonds.grad).all()
    assert torch.isfinite(margins.grad).all()
    assert (margins.grad > 0).all()


def test_joint_valence_budget_counts_both_changes_at_shared_atom():
    spec = GraphSpec(max_nodes=4)
    bonds = torch.zeros(1, 4, 4, dtype=torch.long)
    bonds[0, 0, 1:] = bonds[0, 1:, 0] = 1
    graph = HardGraphBatch(
        torch.full((1, 4), spec.atomic_numbers.index(6)),
        torch.full((1, 4), spec.formal_charges.index(0)),
        bonds,
    )
    edits = torch.tensor([[[[0, 1, 2], [0, 1, 2]], [[0, 1, 2], [0, 2, 2]]]])
    assert valence_feasible(graph, edits, spec).tolist() == [[True, False]]


def test_fixed_topology_can_change_bond_orders_without_adding_edges():
    spec = GraphSpec(max_nodes=4)
    bonds = torch.zeros(1, 4, 4, dtype=torch.long)
    bonds[0, 0, 1:] = bonds[0, 1:, 0] = 1
    labels = HardGraphBatch(
        torch.full((1, 4), spec.atomic_numbers.index(6)),
        torch.full((1, 4), spec.formal_charges.index(0)),
        bonds,
    )
    soft = labels.to_relaxed(spec)
    raw = DecoderOutput(soft.atoms * 3, soft.charges * 3, soft.bonds * 3)
    _, edits, keep, _ = proposals(
        raw, spec, 12, 2, structural_guard=True, preserve_topology=True
    )
    assert keep.any()
    first, second, target = edits[keep].unbind(-1)
    assert labels.bonds[0, first, second].ne(0).all()
    assert target.ne(0).all()
