import numpy as np
import torch

from latentmol.chemistry import inspect_graph
from latentmol.guidance.joint_bond_repair import joint_repair
from latentmol.guidance.prior_validity import budget_loss, over_budget, repair_prior_backward, retained_bridge, row_weights
from latentmol.guidance.verified_validity import verified_margin
from latentmol.representation import DecoderOutput, GraphSpec


def graph(elements, edges):
    spec = GraphSpec(max_nodes=len(elements))
    atoms = np.array([spec.atomic_numbers.index(e) for e in elements])
    charges = np.full(len(atoms), spec.formal_charges.index(0))
    bonds = np.zeros((len(atoms), len(atoms)), dtype=int)
    for i, j, name in edges:
        bonds[i, j] = bonds[j, i] = spec.bond_names.index(name)
    return atoms, charges, bonds, np.eye(len(spec.bond_names))[bonds] * 2, spec


def verify(example, expected_family):
    atoms, charges, bonds, logits, spec = example
    before = inspect_graph(atoms, charges, bonds, spec)
    assert before.smiles is None
    reason, edits, family = joint_repair(atoms, charges, bonds, logits, spec, rings=True)
    assert reason == before.failure_reason
    assert family == expected_family
    after = bonds.copy()
    for i, j, label in edits:
        after[i, j] = after[j, i] = label
    assert inspect_graph(atoms, charges, after, spec).smiles
    return edits


def test_excess_edge_deletion_and_gradient():
    example = graph([6, 9, 6], [(0, 1, "SINGLE"), (1, 2, "SINGLE"), (0, 2, "SINGLE")])
    edits = verify(example, "deleted_edge")
    assert len(edits) == 1 and edits[0][2] == 0
    atoms, charges, _, logits, spec = example
    a = torch.nn.functional.one_hot(torch.tensor(atoms), len(spec.atomic_numbers))[None].float()
    c = torch.nn.functional.one_hot(torch.tensor(charges), len(spec.formal_charges))[None].float()
    b = torch.tensor(logits[None], requires_grad=True)
    loss, stats = verified_margin(DecoderOutput(a, c, b), spec, "joint")
    loss.backward()
    i, j, _ = edits[0]
    assert b.grad[0, i, j, 0] < 0 and b.grad[0, j, i, 0] < 0
    assert stats["target_deleted_edge"] == 1


def test_bridge_atom_reroute_keeps_all_three_atoms_connected():
    example = graph([6, 9, 6], [(0, 1, "SINGLE"), (1, 2, "SINGLE")])
    edits = verify(example, "rerouted_edge")
    assert len(edits) == 2 and (0, 2, 1) in edits


def test_off_cycle_aromatic_and_component_are_repaired_together():
    example = graph([6, 6, 9], [(0, 1, "AROMATIC")])
    atoms, charges, bonds, logits, spec = example
    reason, edits, family = joint_repair(atoms, charges, bonds, logits, spec, rings=True)
    assert reason == "sanitization" and len(edits) == 2
    assert "component_bridge" in family and "aromatic_off_cycle" in family
    edited = bonds.copy()
    for i, j, label in edits:
        edited[i, j] = edited[j, i] = label
    assert inspect_graph(atoms, charges, edited, spec).smiles


def test_kekulization_can_repair_a_complete_ring_assignment():
    atoms, charges, bonds, logits, spec = graph(
        [6] * 5, [(i, (i + 1) % 5, "AROMATIC") for i in range(5)])
    edits = verify((atoms, charges, bonds, logits, spec), "aromatic_ring")
    assert len(edits) == 5


def test_retention_uses_a_verified_previous_bridge():
    a, c, b, scores, spec = graph([6, 6, 6, 6], [(0, 1, "SINGLE"), (2, 3, "SINGLE")])
    old = b.copy()
    old[1, 2] = old[2, 1] = 1
    assert retained_bridge(a, c, b, scores, (a, c, old), spec) == ((1, 2, 1),)
    changed = a.copy()
    changed[1] = spec.atomic_numbers.index(9)
    assert retained_bridge(changed, c, b, scores, (a, c, old), spec) == ()


def test_degree_and_order_pressure_only_hits_over_budget_incident_edges():
    a, c, b, scores, spec = graph([6, 8, 6], [(0, 1, "DOUBLE"), (1, 2, "SINGLE")])
    assert len(over_budget(a, c, b, spec, order_weighted=False)[0]) == 0
    excess = over_budget(a, c, b, spec, order_weighted=True)
    assert excess[0].tolist() == [1]
    logits = torch.tensor(scores, requires_grad=True)
    budget_loss(logits, excess).backward()
    assert logits.grad[1, 0, 2] > 0
    assert logits.grad[1, 0, 0] < 0
    assert not logits.grad[0].any()


def test_balancing_limits_loss_of_bridge_supervision():
    counts = {"valence": 20, "disconnected": 1, "aromatic": 5}
    weighted = row_weights(counts, balanced=True)
    assert sum(counts[family] * weight for family, weight in weighted.items()) == 1
    assert weighted["disconnected"] == .30
    assert row_weights(counts, balanced=False)["disconnected"] == 1 / 26


def test_prior_replay_keeps_decoder_mode_and_supervises_every_chunk():
    a, c, _, scores, spec = graph([6, 9, 6], [(0, 1, "SINGLE"), (1, 2, "SINGLE"), (0, 2, "SINGLE")])

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bonds = torch.nn.Parameter(torch.tensor(scores))

        def forward(self, z):
            assert not self.training
            atoms = torch.nn.functional.one_hot(torch.tensor(a), len(spec.atomic_numbers)).float()
            charges = torch.nn.functional.one_hot(torch.tensor(c), len(spec.formal_charges)).float()
            return DecoderOutput(atoms.expand(len(z), -1, -1), charges.expand(len(z), -1, -1),
                                 self.bonds.expand(len(z), -1, -1, -1))

    class Model:
        def __init__(self):
            self.spec, self.decoder = spec, Decoder()

        def decode(self, z):
            return self.decoder(z)

    model = Model()
    loss, stats = repair_prior_backward(model, torch.zeros(3, 5), batch=2, balanced=True, budget="degree")
    assert loss > 0 and stats["seen_valence"] == stats["repaired_valence"] == stats["budget_rows"] == 3
    assert model.decoder.training and model.decoder.bonds.grad.isfinite().all()
    assert model.decoder.bonds.grad[..., 0].sum() < 0


def test_only_verified_bridge_receives_extra_gradient():
    from latentmol.guidance.bridge_supervision import bridge_target, bridge_backward
    a, c, b, scores, spec = graph([6, 6, 9], [(0, 2, "SINGLE")])
    assert bridge_target(a, c, b, scores, spec) == ("bridged", ((0, 1, 1),))
    assert bridge_target(a, c, b * 0, scores, spec) == ("unresolved", ())
    b[0, 1] = b[1, 0] = 1
    assert bridge_target(a, c, b, scores, spec) == ("valid", ())
    b[2, 1] = b[1, 2] = 1
    assert bridge_target(a, c, b, scores, spec) == ("sanitization", ())

    class Model:
        def __init__(self):
            self.spec, self.decoder = spec, torch.nn.Module()
            self.decoder.bonds = torch.nn.Parameter(torch.tensor(scores))

        def decode(self, z):
            assert not self.decoder.training
            return DecoderOutput(torch.eye(len(spec.atomic_numbers))[a].expand(len(z), -1, -1),
                                 torch.eye(len(spec.formal_charges))[c].expand(len(z), -1, -1),
                                 self.decoder.bonds.expand(len(z), -1, -1, -1))

    model = Model()
    loss, stats = bridge_backward(model, torch.zeros(3, 4), weight=.03, batch=2)
    grad = model.decoder.bonds.grad
    assert model.decoder.training and loss > 0 and stats["bridged"] == 3
    assert grad[0, 1, 1] < 0 and grad[0, 1, 0] > 0 and not grad[2].any()


def test_fallback_preserves_whole_graph_and_failed_draws():
    from experiments.vae.bridge_confirmation import fallback, wilson
    bad = (None, 4, "disconnected", "control")
    good = ("CC", 2, None, "control")
    other = ("COC", 3, None, "wide64")
    assert list(fallback([[bad, good, bad], [other, other, bad]])) == [other, good, bad]
    assert wilson(49500, 50000)[0] < .99 < wilson(49600, 50000)[0]


def test_context_starts_as_identity_and_keeps_a_differentiable_symmetric_readout():
    from collections import Counter
    from experiments.vae.single_decoder import context_loss
    from latentmol.models.bond_context import BondContext
    a, c, _, scores, spec = graph([6, 6, 9], [(0, 2, "SINGLE")])
    raw = DecoderOutput(torch.eye(len(spec.atomic_numbers))[a][None],
                        torch.eye(len(spec.formal_charges))[c][None],
                        torch.tensor(scores[None], dtype=torch.float32))
    head = BondContext(spec)
    assert torch.equal(head(raw).bonds, raw.bonds)
    optimizer = torch.optim.AdamW(head.parameters())
    context_loss(raw, head(raw), spec, Counter()).backward()
    optimizer.step()
    raw.bonds.requires_grad_()
    predicted = head(raw)
    assert predicted.atoms is raw.atoms and predicted.charges is raw.charges
    assert torch.allclose(predicted.bonds, predicted.bonds.transpose(1,2))
    predicted.bonds[...,1].sum().backward()
    assert torch.isfinite(raw.bonds.grad).all() and raw.bonds.grad.abs().sum() > 0


def test_protection_preserves_a_bridge_but_allows_a_valid_ring_closure():
    from latentmol.guidance.repair_replay import protection, protection_loss
    a,c,b,scores,spec = graph([6,6,6], [(0,1,"SINGLE"),(1,2,"SINGLE")])
    scores[0,1,0] = scores[0,2,1] = 1.9
    protected = protection(a,c,b,scores,spec,())
    assert protected == [(0,1,1,0)]
    logits = torch.tensor(scores, requires_grad=True)
    protection_loss(logits,protected).backward()
    assert logits.grad[0,1,1] < 0 and not logits.grad[0,2].any()


def test_replay_checks_recovery_and_detects_relapse():
    from latentmol.guidance.repair_replay import RepairReplay
    a,c,b,scores,spec = graph([6,6,9], [(0,2,"SINGLE")])
    class Model:
        def __init__(self):
            self.spec, self.decoder = spec, torch.nn.Module()
            self.decoder.bonds = torch.nn.Parameter(torch.tensor(scores))

        def decode(self, z):
            return DecoderOutput(torch.eye(len(spec.atomic_numbers))[a].expand(len(z),-1,-1),
                                 torch.eye(len(spec.formal_charges))[c].expand(len(z),-1,-1),
                                 self.decoder.bonds.expand(len(z),-1,-1,-1))
    model, replay, z = Model(), RepairReplay(), torch.zeros(1,4)
    loss, stats = replay(model,z)
    assert loss > 0 and stats["supervised"] == 1 and model.decoder.training
    with torch.no_grad():
        model.decoder.bonds[0,1,1] = model.decoder.bonds[1,0,1] = 2.1
    _, stats = replay(model,z)
    assert stats["recovered"] == 1 and stats["protected_pairs"] > 0
    with torch.no_grad():
        model.decoder.bonds[0,1,1] = model.decoder.bonds[1,0,1] = 0.
    _, stats = replay(model,z)
    assert stats["relapse"] == 1
