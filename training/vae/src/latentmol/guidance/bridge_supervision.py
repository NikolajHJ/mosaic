"""Additional supervision limited to a single verified intercomponent edge."""

from collections import Counter

import torch

from latentmol.chemistry import inspect_graph
from latentmol.guidance.joint_bond_repair import BondRepair, _apply
from latentmol.guidance.prior_validity import hard_arrays
from latentmol.guidance.verified_validity import edit_margin


def bridge_target(atoms, charges, bonds, scores, spec):
    result = inspect_graph(atoms, charges, bonds, spec)
    if result.failure_reason != "disconnected":
        return result.failure_reason or "valid", ()
    proposal = BondRepair(atoms, charges, bonds, scores, spec)
    for edge in proposal.bridges(bonds):
        if inspect_graph(atoms, charges, _apply(bonds, (edge,)), spec).smiles:
            return "bridged", (edge,)
    return "unresolved", ()


def bridge_backward(model, prior, *, weight, batch):
    """Select without dropout, then replay affected chunks in the same mode."""
    mode = model.decoder.training
    model.decoder.eval()
    counts, chunks = Counter(), []
    try:
        with torch.no_grad():
            for z in prior.split(batch):
                decoded = model.decode(z)
                scores = decoded.symmetric_bond_logits.float().cpu().numpy()
                targets = []
                for row, graph in enumerate(hard_arrays(decoded, model.spec)):
                    status, edits = bridge_target(*graph, scores[row], model.spec)
                    counts[status] += 1
                    if edits:
                        targets.append((row, edits))
                if targets:
                    chunks.append((z, targets))
        total = 0.
        for z, targets in chunks:
            logits = model.decode(z).symmetric_bond_logits
            loss = weight * sum(edit_margin(logits[i], edits) for i, edits in targets) / counts["bridged"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite bridge objective")
            loss.backward()
            total += float(loss.detach())
        return total, dict(counts, weight=weight, weighted_loss=total)
    finally:
        model.decoder.train(mode)
