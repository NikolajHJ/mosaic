import random

import numpy as np
import torch
from experiments.vae.compact_learned_ring import verified_edits
from experiments.vae.learned_group_denoise import masked_example
from latentmol.chemistry import encode_canonical_smiles
from latentmol.models.learned_group import (
    GroupScorer,
    empirical_support,
    graph_context,
    group_features,
    learned_walks,
    supported,
)
from latentmol.representation import DecoderOutput, GraphSpec
from rdkit import rdBase


def test_learned_walk_head_generates_connected_groups_and_gradients():
    spec = GraphSpec(max_nodes=8)
    graph = encode_canonical_smiles("CCCCCC", spec)
    labels = [
        torch.as_tensor(graph[k])[None].long()
        for k in ("atom_types", "charges", "bond_types")
    ]
    raw = DecoderOutput(
        *[
            (torch.nn.functional.one_hot(y, len(v)).float() * 6).requires_grad_(True)
            for y, v in zip(
                labels,
                (spec.atomic_numbers, spec.formal_charges, spec.bond_names),
                strict=True,
            )
        ]
    )
    context = graph_context(raw, spec)
    scorer = GroupScorer(spec, rounds=2, enriched=True)
    owner, paths = learned_walks(context[0], scorer.node_scores(context), 32, 8)
    assert paths.ne(-1).sum(-1).max() == 6
    data, keep, signature, plan = group_features(
        context, owner, paths, spec, enriched=True
    )
    _, i, j, valid = plan
    assert torch.equal(keep, valid)
    assert (labels[2][owner[:, None], i, j].eq(0) & valid).sum(-1).max() == 1
    score = scorer(data, keep)
    score.sum().backward()
    assert raw.bonds.grad.isfinite().all() and raw.bonds.grad.norm() > 0
    same = empirical_support(signature, torch.ones_like(signature, dtype=torch.bool))
    assert supported(signature, same, 1).all()


def test_training_oracle_checks_the_full_native_edit():
    spec = GraphSpec(max_nodes=8)
    graph = encode_canonical_smiles("CCCCCC", spec)
    a, q, b = (np.asarray(graph[k]) for k in ("atom_types", "charges", "bond_types"))
    assert np.all(b[np.arange(5), np.arange(1, 6)] > 0)
    with rdBase.BlockLogs():
        result = verified_edits(a, q, b, spec, [(0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5)])
    assert result == [(False, False), (True, True)]


def test_observed_ring_denoising_target_is_verified():
    spec = GraphSpec(max_nodes=8)
    with rdBase.BlockLogs():
        atoms, charges, prior, path = masked_example(
            {"smiles": "c1ccncc1"}, spec, random.Random(29), 8
        )
        assert verified_edits(atoms, charges, prior, spec, [path]) == [(True, True)]
