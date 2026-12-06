from itertools import combinations

import numpy as np
import torch
from rdkit import rdBase

from experiments.vae.aromatic_margin import margin, minimal_edit
from experiments.vae.whole_ring import molecule
from latentmol.chemistry import encode_smiles, inspect_graph
from latentmol.guidance.aromatic_sites import aromatic_candidates, verify_aromatic_assignment
from latentmol.representation import GraphSpec


def test_minimal_edit_is_valid_and_every_shorter_subset_fails():
    spec = GraphSpec(max_nodes=10)
    graph = encode_smiles("CC1=CC=CCC1", spec)
    a, c, b = (np.asarray(graph[k]) for k in ("atom_types", "charges", "bond_types"))
    mol = molecule(a, c, b, spec)
    arom = spec.bond_names.index("AROMATIC")
    logits = np.zeros((len(a), len(a), len(spec.bond_names)))
    ((_, edges),) = aromatic_candidates(mol, np.flatnonzero(a), logits, arom, require_unsaturation=True)
    # The input graph is a diene. Only accept a subset if the whole graph
    # normalizes to the exact same aromatic product as the complete edit.
    local_logits = np.stack([logits[i, j] for i, j, _ in edges])

    def target(indices):
        result = b.copy()
        for k in indices:
            i, j, label = edges[k]
            result[i, j] = result[j, i] = label
        return result

    with rdBase.BlockLogs():
        chosen = minimal_edit(a, c, b, edges, local_logits, spec)
        assert chosen
        full = inspect_graph(a, c, target(range(len(edges))), spec).smiles
        assert inspect_graph(a, c, target(chosen), spec).smiles == full
        assert verify_aromatic_assignment(a, c, target(chosen), spec, edges, preserve=mol)
        for size in range(len(chosen)):
            for subset in combinations(range(len(edges)), size):
                assert inspect_graph(a, c, target(subset), spec).smiles != full
        assert minimal_edit(a, c, target(chosen), edges, local_logits, spec) == []


def test_margin_only_updates_uncertain_labels():
    logits = torch.tensor([[0.0, 5.0, 0.0], [3.0, 1.0, 0.0]], requires_grad=True)
    (gradient,) = torch.autograd.grad(margin(logits, [1, 1]), logits)
    assert gradient[0].count_nonzero() == 0
    assert gradient[1, 1] < 0 and gradient[1, 0] > 0


def test_prior_moments_include_conditional_variances():
    from experiments.vae.aromatic_prior_audit import moments

    mus = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    variances = torch.tensor([[1.0, 0.5], [3.0, 1.5]], dtype=torch.float64)
    center, root, _ = moments(mus, variances)
    torch.testing.assert_close(center, torch.ones(2))
    torch.testing.assert_close(root @ root.T, torch.tensor([[2.0, -0.5], [-0.5, 1.5]]))
