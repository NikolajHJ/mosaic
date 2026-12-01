import numpy as np
import torch
from torch.nn import functional as F

from experiments.vae.amide_retention import Amide, amide_backward, amide_edges
from experiments.vae.amide_teacher_conflicts import conditional_without_amide_conflicts
from experiments.vae.motif_fade_audit import AMIDE, transitions
from experiments.vae.whole_ring import molecule
from latentmol.chemistry import encode_smiles
from latentmol.representation import DecoderOutput, GraphSpec, HardGraphBatch
from latentmol.training.prior_repair import conditional_parent_loss


def test_amide_edges_and_gradient_survive_a_reversible_loss_of_carbonyl():
    spec = GraphSpec(max_nodes=10)
    graph = encode_smiles("CC(=O)NC", spec)
    a, c, b = (np.asarray(graph[k]) for k in ("atom_types", "charges", "bond_types"))
    slots = tuple(np.flatnonzero(a)[list(molecule(a, c, b, spec).GetSubstructMatch(AMIDE))])
    site = Amide(torch.zeros(4), slots, tuple(a[list(slots)]), tuple(c[list(slots)]))
    carbon, oxygen, nitrogen = slots
    assert amide_edges(site, a, c, b, spec)[1] == "retained"
    b[carbon, oxygen] = b[oxygen, carbon] = spec.bond_names.index("SINGLE")
    assert amide_edges(site, a, c, b, spec)[1] == "restorable"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.spec = spec
            self.decoder = torch.nn.Linear(1, 1)
            self.b = torch.nn.Parameter(F.one_hot(torch.from_numpy(b).long(), len(spec.bond_names)).float() * 4)

        def decode(self, z):
            def logits(x, n):
                return F.one_hot(torch.from_numpy(x).long(), n).float()[None] * 4
            return DecoderOutput(logits(a, len(spec.atomic_numbers)), logits(c, len(spec.formal_charges)), self.b[None])

    model = Model()
    value, stats = amide_backward(model, [site], 0.03)
    assert value > 0 and stats == {"restorable": 1} and model.decoder.training
    assert model.b.grad[carbon, oxygen, spec.bond_names.index("DOUBLE")] < 0
    assert model.b.grad[carbon, nitrogen, spec.bond_names.index("SINGLE")] < 0
    assert model.b.grad[oxygen, nitrogen].count_nonzero() == 0
    b[carbon, nitrogen] = b[nitrogen, carbon] = 0
    assert amide_edges(site, a, c, b, spec) == ([], "edge_missing")


def test_transitions_separate_invalid_and_valid_replacements():
    def panel(rows):
        return dict(seed=3, validation_rows=[], targets=[], argmax=rows, categorical=rows)
    result = transitions(panel(["CC(=O)N", "CC(=O)N", None]), panel(["CC", None, "CC(=O)N"]))
    assert result["categorical"]["amide"] == dict(lost_to_valid_without_motif=1, lost_to_invalid=1,
                                                   gained_from_invalid=1)


def test_teacher_mask_removes_only_the_conflicting_edge_gradient():
    spec = GraphSpec(max_nodes=10)
    g = encode_smiles("CC(=O)NC", spec)
    a, c, b = (torch.as_tensor(g[k]).long() for k in ("atom_types", "charges", "bond_types"))
    carbon, oxygen, _ = molecule(a.numpy(), c.numpy(), b.numpy(), spec).GetSubstructMatch(AMIDE)
    i, j = a.nonzero().flatten()[[carbon, oxygen]].tolist()
    bond = (F.one_hot(b, len(spec.bond_names)).float()[None] * 3).requires_grad_()
    out = DecoderOutput(F.one_hot(a, len(spec.atomic_numbers)).float()[None],
                        F.one_hot(c, len(spec.formal_charges)).float()[None], bond)
    t = b.clone()
    t[i, j] = t[j, i] = spec.bond_names.index("SINGLE")
    hard = HardGraphBatch(a[None], c[None], t[None])
    valid = torch.tensor([True])
    baseline = conditional_parent_loss(out, hard, valid)
    modified, stats = conditional_without_amide_conflicts(out, hard, valid, spec)
    original, = torch.autograd.grad(baseline, bond, retain_graph=True)
    actual, = torch.autograd.grad(modified, bond)
    assert stats["removed_edges"] == 1 and original[0, i, j].abs().max() > 0
    original[0, i, j] = original[0, j, i] = 0
    torch.testing.assert_close(actual, original, atol=1e-7, rtol=1e-6)
