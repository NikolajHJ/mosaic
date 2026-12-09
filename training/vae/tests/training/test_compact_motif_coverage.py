import numpy as np
import torch
from experiments.vae.compact_group_repeat import FOCUS, comparison_checks
from experiments.vae.compact_motif_combined import decisions, predict
from experiments.vae.compact_motif_fragments import (
    Fragment,
    apply_replacements,
    pendant_branches,
    rewrite,
)
from experiments.vae.compact_motif_growth import apply_action, candidates
from experiments.vae.compact_motif_stack import RankedEdits, margins
from latentmol.representation import DecoderOutput, GraphSpec, HardGraphBatch


def graph():
    spec = GraphSpec(max_nodes=5)
    bond = torch.zeros(1, 5, 5, dtype=torch.long)
    bond[0, 0, 1:3] = bond[0, 1:3, 0] = 1
    labels = HardGraphBatch(
        torch.tensor([[1, 3, 1, 0, 0]]), torch.full((1, 5), 2), bond
    )
    soft = labels.to_relaxed(spec)
    logits = DecoderOutput(
        *((x * 3).requires_grad_() for x in (soft.atoms, soft.charges, soft.bonds))
    )
    return spec, labels, logits


def test_growth_can_attach_leaf_and_raise_order_with_valid_combined_budget():
    spec, _, raw = graph()
    _, plan, keep, _ = candidates(raw, spec, 20, ["grow"], True)
    expected = torch.tensor([0, 3, 3, 1, 1, 2, 0])
    assert (plan[keep] == expected).all(-1).any()
    # A formerly inactive slot can contain a winning latent edge. Show
    # that the growth action still inserts exactly the one declared edge.
    with torch.no_grad():
        raw.bonds[0, 3, 2, 1] = raw.bonds[0, 2, 3, 1] = 9
    margin = torch.tensor([1.0], requires_grad=True)
    result = apply_action(raw, spec, expected[None], margin, torch.ones(1))
    hard = result.harden(spec)
    assert hard.atoms[0, 3] == 3 and hard.charges[0, 3] == 2
    assert hard.bonds[0, 0, 3] == 1 and hard.bonds[0, 0, 1] == 2
    assert hard.bonds[0, 3].ne(0).sum() == 1
    result.bonds.square().sum().backward()
    assert margin.grad.isfinite().all() and (margin.grad > 0).all()


def test_fragment_preserves_the_cut_bond_and_occupied_slots():
    spec, graph_labels, raw = graph()
    a, q, b = [
        v.numpy()[0]
        for v in (graph_labels.atoms, graph_labels.charges, graph_labels.bonds)
    ]
    assert (0, (1,)) in set(pendant_branches(b, 2, 1))
    fragment = Fragment((2,), (2,), ((0,),))
    aa, qq, bb = rewrite(a, q, b, (1,), fragment)
    torch.manual_seed(0)
    out = apply_replacements(
        raw, torch.tensor([0]), [fragment], [(1,)], torch.tensor([1.0]), torch.ones(1)
    ).harden(spec)
    np.testing.assert_array_equal(out.atoms.numpy()[0], aa)
    np.testing.assert_array_equal(out.charges.numpy()[0], qq)
    np.testing.assert_array_equal(out.bonds.numpy()[0], bb)


def test_two_terminal_additions_use_the_same_joint_budget():
    spec, _, raw = graph()
    _, plan, keep, _ = candidates(
        raw, spec, 20, ["grow"], True, torch.tensor([[3, 1, 3, 2]])
    )
    two = plan[keep][plan[keep][:, -1].ne(0)]
    assert len(two)
    assert not two[:, 0].eq(0).any()
    result = apply_action(raw, spec, two[:1], torch.ones(1), torch.ones(1)).harden(spec)
    branch = two[0, [1, 4]].tolist()
    assert result.atoms[0, branch].eq(3).all()
    assert result.bonds[0, branch].ne(0).sum(dim=-1).tolist() == [1, 1]
    assert result.bonds[0, two[0, 0], branch].tolist() == [1, 2]


def test_class_thresholds_compare_the_requested_columns_only():
    scores = torch.tensor([[10.0, 2.0, 3.0], [8.0, 4.0, 1.0]])
    focus = ("amide", "nitro", "carboxyl")
    threshold = {"carboxyl": 2.0, "nitro": 3.0}
    expected = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    torch.testing.assert_close(margins(scores, focus, threshold), expected)


def test_confirmation_rejects_reconstruction_and_non_target_motif_losses():
    parent = {"valid": 995, "aromatic": 650, "shape_totals": {"triangle": 0}}
    base = dict.fromkeys(FOCUS, 100)
    edited = dict(base, nitro=200, sulfonamide=97)
    result = comparison_checks(parent, parent, 1000, 1, base, edited)
    assert result == {
        "validity": True,
        "aromatic": True,
        "triangles": True,
        "reconstruction": False,
        "motif_retention": False,
    }


def test_composition_ranks_each_stage_on_its_actual_prefix():
    calls = []

    def stage(name):
        def rank(prefix, focus):
            calls.append((name, prefix, focus))
            return RankedEdits(torch.empty(1), lambda limits, gate: (*prefix, name))

        return rank

    stages = {name: (stage(name), {name: 0.0}) for name in "abc"}
    decoder = predict(
        lambda z, prepared: (), stages, {"abc": tuple("abc"), "acb": tuple("acb")}
    )
    assert decoder(None, (None, None, None, None)) == {
        "fixed": (),
        "abc": ("a", "b", "c"),
        "acb": ("a", "c", "b"),
    }
    assert calls == [
        ("a", (), ("a",)),
        ("b", ("a",), ("b",)),
        ("c", ("a", "b"), ("c",)),
        ("c", ("a",), ("c",)),
        ("b", ("a", "c"), ("b",)),
    ]


def test_combined_gate_requires_each_gain_not_their_average():
    metrics = {
        "points": 1000,
        "valid": 995,
        "aromatic": 650,
        "shape_totals": {"triangle": 0},
    }
    panel = {"results": dict.fromkeys(("fixed", "joint"), metrics)}
    base = dict.fromkeys(FOCUS, 100)
    edited = dict(base, nitro=300, nitrile=126)
    checks, _ = decisions(
        panel,
        {"fixed": base, "joint": edited},
        "joint",
        {"nitro": 0.04, "nitrile": 0.03},
        0,
        retain=0.90,
    )
    assert checks["gain_nitro"]
    assert not checks["gain_nitrile"]
    assert all(v for k, v in checks.items() if k != "gain_nitrile")
