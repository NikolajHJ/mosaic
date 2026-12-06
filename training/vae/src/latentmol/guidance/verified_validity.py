"""Sparse bond-margin supervision from verified repairs of raw prior argmax graphs."""

from collections import Counter
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

from latentmol.chemistry import inspect_graph
from latentmol.guidance.joint_bond_repair import joint_repair


def repair(atoms, charges, bonds, logits, spec, mode, *, observed=None):
    observed = observed if observed is not None else inspect_graph(atoms, charges, bonds, spec)
    reason = observed.failure_reason
    if reason != "disconnected" and not (mode == "combined" and reason == "sanitization"):
        return reason, ()
    active = np.flatnonzero(atoms)
    ordinary = [spec.bond_names.index(label) for label in ("SINGLE", "DOUBLE", "TRIPLE")]
    components = {}
    for i in active:
        if i in components:
            continue
        todo = [i]
        components[i] = i
        while todo:
            j = todo.pop()
            for k in np.flatnonzero(bonds[j]):
                if k not in components:
                    components[k] = i
                    todo.append(k)
    changes = []
    for i, j in combinations(active, 2):
        old = bonds[i, j]
        if reason == "disconnected":
            if components[i] == components[j]:
                continue
            labels = ordinary[:1]
        elif old:
            labels = ordinary
        else:
            continue
        for label in labels:
            if label != old:
                changes.append((float(logits[i,j,old] - logits[i,j,label]), (i,j,label)))
    changes.sort()
    pool = changes[:12]
    candidates = [(cost, (edit,)) for cost, edit in pool]
    candidates.extend((a+b, (first,second)) for (a,first),(b,second) in combinations(pool, 2)
                      if first[:2] != second[:2])
    for _, edits in sorted(candidates)[:32]:
        trial = bonds.copy()
        for i,j,label in edits:
            trial[i,j] = trial[j,i] = label
        if inspect_graph(atoms, charges, trial, spec).smiles:
            return reason, edits
    return reason, ()


def repair_target(atoms, charges, bonds, logits, spec, mode, *, observed=None):
    if mode in ("valence", "joint"):
        observed = observed if observed is not None else inspect_graph(atoms, charges, bonds, spec)
        reason, edits, family = joint_repair(atoms, charges, bonds, logits, spec, rings=mode=="joint",
                                            observed=observed)
        # Preserve the old bond-order repair as a fallback for other chemistry
        # failures. Disconnected graphs use the valence-checked bridge path.
        if reason == "sanitization" and not edits:
            reason, edits = repair(atoms, charges, bonds, logits, spec, "combined", observed=observed)
            family = "legacy_bond_order" if edits else None
        return reason, edits, family
    reason, edits = repair(atoms, charges, bonds, logits, spec, mode, observed=observed)
    return reason, edits, "legacy" if edits else None


def edit_margin(logits, edits):
    i, j, label = torch.as_tensor(edits, device=logits.device).T
    selected = logits[i, j]
    competing = selected.masked_fill(F.one_hot(label, selected.shape[-1]).bool(), -torch.inf).amax(-1)
    return F.relu(0.5 + competing - selected.gather(1, label[:, None]).flatten()).mean()


def verified_margin(decoded, spec, mode):
    hard = decoded.harden(spec).to("cpu")
    logits = decoded.symmetric_bond_logits
    scores = logits.detach().float().cpu().numpy()
    counts = Counter()
    losses = []
    for row, (a,c,b,s) in enumerate(zip(hard.atoms.numpy(), hard.charges.numpy(), hard.bonds.numpy(), scores)):
        reason, edits, family = repair_target(a,c,b,s,spec,mode)
        counts[reason or "valid"] += 1
        if edits:
            counts["repaired_" + reason] += 1
            counts["target_" + family] += 1
            losses.append(edit_margin(logits[row], edits))
    return (torch.stack(losses).mean() if losses else logits.new_zeros(())), dict(counts)
