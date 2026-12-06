"""Training-only, failure-stratified replay with verified local bond protection."""
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
import torch

from latentmol.chemistry import inspect_graph
from latentmol.guidance.joint_bond_repair import _apply
from latentmol.guidance.prior_validity import failure_family, hard_arrays
from latentmol.guidance.verified_validity import edit_margin, repair_target


@dataclass
class Example:
    z: torch.Tensor
    family: str
    sites: tuple
    visits: int = 0
    successes: int = 0


def protection(a, c, target, scores, spec, sites):
    """Protect only close competitors whose isolated substitution fails validation."""
    active = a != 0
    pairs = np.triu(active[:, None] & active[None, :], 1)
    if sites:
        region = np.zeros(len(a), dtype=bool)
        for i, j, _ in sites:
            region[[i, j]] = True
        region |= (target[region] != 0).any(0)
        pairs &= region[:, None] | region[None, :]
    # Edited labels have a separate margin. Inspect unchanged winners only.
    left, right = np.where(pairs & (target == scores.argmax(-1)))
    ranked = scores[left, right].copy()
    winners = target[left, right]
    rows = np.arange(len(left))
    best = ranked[rows, winners].copy()
    ranked[rows, winners] = -np.inf
    other = ranked.argmax(-1)
    gaps = best - ranked[rows, other]
    protected = []
    for k in np.argsort(gaps, kind="stable")[:8]:
        if gaps[k] >= .5:
            break
        i, j, label = int(left[k]), int(right[k]), int(other[k])
        probe = _apply(target, ((i, j, label),))
        if not inspect_graph(a, c, probe, spec).smiles:
            protected.append((i, j, int(winners[k]), label))
    return protected


def protection_loss(logits, protected):
    i, j, keep, rival = torch.as_tensor(protected, device=logits.device).T
    return (.5 + logits[i, j, rival] - logits[i, j, keep]).relu().mean()


class RepairReplay:
    def __init__(self):
        self.queues = {k: deque(maxlen=64) for k in ("valence", "disconnected", "aromatic")}

    @torch.no_grad()
    def collect(self, model, prior, stats):
        valid = []
        for z in prior[:64].split(16):
            output = model.decode(z)
            scores = output.symmetric_bond_logits.float().cpu().numpy()
            for idx, (a, c, b) in enumerate(hard_arrays(output, model.spec)):
                verdict = inspect_graph(a, c, b, model.spec)
                family = failure_family(verdict)
                stats["seen_" + family] += 1
                if family == "valid" and len(valid) < 4:
                    valid.append(Example(z[idx].clone(), family, ()))
                if family not in self.queues:
                    continue
                _, edits, _ = repair_target(a, c, b, scores[idx], model.spec, "joint", observed=verdict)
                if edits:
                    self.queues[family].append(Example(z[idx].clone(), family, edits))
                    stats["admitted_" + family] += 1
        selected = []
        for queue in self.queues.values():
            selected.extend(queue.popleft() for _ in range(min(4, len(queue))))
        return selected + valid

    def __call__(self, model, prior):
        training = model.decoder.training
        model.decoder.eval()
        try:
            return self.backward(model, prior)
        finally:
            model.decoder.train(training)

    def backward(self, model, prior):
        stats = Counter()
        selected = self.collect(model, prior, stats)
        if not selected:
            return 0., dict(stats)
        live = model.decode(torch.stack([item.z for item in selected]))
        logits = live.symmetric_bond_logits
        scores = logits.detach().float().cpu().numpy()
        loss = logits.new_zeros(())
        for k, (a, c, b) in enumerate(hard_arrays(live, model.spec)):
            item = selected[k]
            stats["visited_" + item.family] += 1
            item.visits += 1
            verdict = inspect_graph(a, c, b, model.spec)
            target = b
            if verdict.smiles:
                # Accept any valid product, including an alternative repair.
                item.successes += 1
                stats["recovered"] += int(item.family != "valid")
            else:
                stats["relapse"] += int(item.successes > 0)
                item.successes = 0
                edits = tuple((i,j,t) for i,j,t in item.sites if a[i] and a[j] and b[i,j] != t)
                target = _apply(b, edits)
                if not edits or not inspect_graph(a,c,target,model.spec).smiles:
                    _, edits, _ = repair_target(a,c,b,scores[k],model.spec,"joint",observed=verdict)
                    if not edits:
                        stats["unresolved"] += 1
                        continue
                    item.sites = edits
                    target = _apply(b, edits)
                    stats["refreshed"] += 1
                loss = loss + (.1 / 12) * edit_margin(logits[k], edits)
                stats["supervised"] += 1
            protected = protection(a,c,target,scores[k],model.spec,item.sites)
            if protected:
                loss = loss + (.05 / 16) * protection_loss(logits[k], protected)
                stats["protected_pairs"] += len(protected)
            if item.family != "valid" and item.visits < 8 and item.successes < 3:
                self.queues[item.family].append(item)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite repair replay loss")
        if loss.requires_grad:
            loss.backward()
        return float(loss.detach()), dict(stats, weighted_loss=float(loss.detach()))
