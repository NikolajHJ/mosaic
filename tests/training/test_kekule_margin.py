import numpy as np
import torch

from experiments.vae.aromatic_margin import kekule_target, margin
from experiments.vae.whole_ring import molecule
from latentmol.chemistry import encode_smiles, inspect_graph
from latentmol.guidance.aromatic_sites import aromatic_candidates, verify_aromatic_assignment
from latentmol.representation import GraphSpec


def test_complete_kekule_target_preserves_substituent_and_gives_bond_gradients():
    spec = GraphSpec(max_nodes=10)
    g = encode_smiles("CC1=CC=CCC1", spec)
    a, c, b = (np.asarray(g[k]) for k in ("atom_types", "charges", "bond_types"))
    ar = spec.bond_names.index("AROMATIC")
    mol = molecule(a, c, b, spec)
    scores = np.zeros((len(a), len(a), len(spec.bond_names)))
    (_, edges), = aromatic_candidates(mol, np.flatnonzero(a), scores, ar, require_unsaturation=True)
    logits = torch.zeros((len(edges), len(spec.bond_names)), requires_grad=True)
    labels = kekule_target(a, c, b, edges, logits.detach().numpy(), spec)
    assert labels and ar not in labels
    edited = b.copy()
    for (i,j,_), k in zip(edges, labels, strict=True):
        edited[i,j] = edited[j,i] = k
    assert verify_aromatic_assignment(a,c,edited,spec,edges,preserve=mol)
    assert inspect_graph(a,c,edited,spec).smiles == "Cc1ccccc1"
    assert kekule_target(a,c,edited,edges,logits.detach().numpy(),spec) is None
    grad, = torch.autograd.grad(margin(logits,labels), logits)
    assert (grad[range(len(labels)),labels] < 0).all() and (grad[:,ar] > 0).all()
