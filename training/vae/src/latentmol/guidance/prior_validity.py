"""Sparse supervision for raw argmax failures on fresh Gaussian latents."""

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from latentmol.chemistry import inspect_graph
from latentmol.guidance.joint_bond_repair import _apply, _components
from latentmol.guidance.regularization import ALLOWED_VALENCES
from latentmol.guidance.verified_validity import edit_margin, repair_target


FAMILY_WEIGHTS = {"valence": .50, "disconnected": .30, "aromatic": .20, "other": .10}


def failure_family(result):
    if result.failure_reason == "disconnected":
        return "disconnected"
    if result.detail == "AtomValenceException":
        return "valence"
    if result.detail and ("Kekulize" in result.detail or "Aromatic" in result.detail):
        return "aromatic"
    return "other" if result.failure_reason else "valid"


def retained_bridge(atoms, charges, bonds, scores, previous, spec):
    """Try a single verified edge from a frozen valid graph on the same latent."""
    old_atoms, old_charges, old_bonds = previous
    active = np.flatnonzero(atoms)
    if not np.array_equal(atoms != 0, old_atoms != 0):
        return ()
    if not inspect_graph(old_atoms, old_charges, old_bonds, spec).smiles:
        return ()
    components = _components(bonds, active)
    same = (atoms == old_atoms) & (charges == old_charges)
    candidates = [
        (int(i), int(j), int(old_bonds[i, j]))
        for i, j in zip(*np.nonzero(np.triu(old_bonds, 1)))
        if same[i] and same[j] and components[i] != components[j]
    ]
    for edit in sorted(candidates, key=lambda e: float(scores[e[0], e[1], 0] - scores[e])):
        if inspect_graph(atoms, charges, _apply(bonds, (edit,)), spec).smiles:
            return (edit,)
    return ()


def row_weights(counts, balanced):
    if not balanced:
        return {family: 1 / sum(counts.values()) for family in counts}
    budget = sum(FAMILY_WEIGHTS[family] for family in counts)
    return {family: FAMILY_WEIGHTS[family] / (budget * n) for family, n in counts.items()}


def over_budget(atoms, charges, bonds, spec, order_weighted):
    caps = np.full(len(atoms), np.inf)
    for i in np.flatnonzero(atoms):
        allowed = ALLOWED_VALENCES.get(spec.atomic_numbers[atoms[i]], {}).get(spec.formal_charges[charges[i]])
        if allowed:
            caps[i] = max(allowed)
    order = {"NONE": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "AROMATIC": 1}
    costs = [order[name] if order_weighted else int(name != "NONE") for name in spec.bond_names]
    excess = np.flatnonzero(np.asarray(costs)[bonds].sum(-1) > caps)
    return excess, caps[excess], costs, bonds[excess] != 0


def budget_loss(logits, budget):
    centers, caps, costs, present = budget
    # Apply pressure only to existing incident edges in known invalid rows.
    # The detached capacity and mask prevent evasion by deleting atom slots
    # or raising their possible valence via element or charge probabilities.
    probs = logits[centers].float().softmax(-1)
    expected_order = probs @ probs.new_tensor(costs)
    total = (expected_order * torch.as_tensor(present, device=logits.device)).sum(-1)
    return F.softplus(total - total.new_tensor(caps) + .25, beta=4.).mean()


def hard_arrays(decoded, spec):
    labels = decoded.harden(spec).to("cpu")
    return zip(labels.atoms.numpy(), labels.charges.numpy(), labels.bonds.numpy(), strict=True)


def repair_prior_backward(model, prior, *, batch, balanced=False, budget=None, frozen=None):
    """Select fixed verified labels in eval mode and replay only affected chunks."""
    stats, counts, groups = Counter(), Counter(), []
    decoder = model.decoder
    training = decoder.training
    decoder.eval()
    try:
        with torch.no_grad():
            for z in prior.split(batch):
                decoded = model.decode(z)
                logits = decoded.symmetric_bond_logits.float().cpu().numpy()
                old_graphs = None
                targets = []
                for row, (a, c, b) in enumerate(hard_arrays(decoded, model.spec)):
                    result = inspect_graph(a, c, b, model.spec)
                    family = failure_family(result)
                    stats["seen_" + family] += 1
                    if family == "valid":
                        continue
                    edits = ()
                    if family == "disconnected" and frozen is not None:
                        if old_graphs is None:
                            old_graphs = list(hard_arrays(frozen(z), model.spec))
                        edits = retained_bridge(a, c, b, logits[row], old_graphs[row], model.spec)
                    if edits:
                        kind = "retained_bridge"
                    else:
                        _, edits, kind = repair_target(a, c, b, logits[row], model.spec, "joint",
                                                       observed=result)
                    if edits:
                        stats["repaired_" + family] += 1
                        stats["target_" + kind] += 1
                        counts[family] += 1
                    excess = None
                    if budget and family == "valence":
                        candidate = over_budget(a, c, b, model.spec, budget == "order")
                        if len(candidate[0]):
                            excess = candidate
                            stats["budget_rows"] += 1
                    if edits or excess is not None:
                        targets.append((row, family, edits, excess))
                if targets:
                    groups.append((z, targets))
        weights = row_weights(counts, balanced)
        total, margin_total, budget_total = 0., 0., 0.
        for z, targets in groups:
            logits = model.decode(z).symmetric_bond_logits
            margin = sum(weights[family] * edit_margin(logits[row], edits)
                         for row, family, edits, _ in targets if edits)
            excess = sum(budget_loss(logits[row], candidate) / stats["budget_rows"]
                         for row, _, _, candidate in targets if candidate is not None)
            objective = .1 * margin + .02 * excess
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite argmax repair objective")
            objective.backward()
            total += float(objective.detach())
            margin_total += float(margin.detach()) if torch.is_tensor(margin) else margin
            budget_total += float(excess.detach()) if torch.is_tensor(excess) else excess
        return total, dict(stats, points=len(prior), margin=margin_total, budget=budget_total)
    finally:
        decoder.train(training)
