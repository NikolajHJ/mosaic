"""Isolated pilot: complete minimal aromatic edits and retain rings in valid sampled graphs."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from rdkit import Chem, rdBase
import torch
from torch.nn import functional as F

from experiments.vae.aromatic_replay import ReplayAnchor, _anchor_loss, _same_sites, build_valid_anchors
from experiments.vae.whole_ring import assignments, build_sites, molecule
from latentmol.chemistry import inspect_graph
from latentmol.guidance.aromatic_sites import verify_aromatic_assignment
from latentmol.representation import DecoderOutput
from latentmol.sampling import sample_hard_graph


def minimal_edit(atoms, charges, bonds, edges, logits, spec):
    """Find the fewest changes to aromatic labels yielding the verified all-aromatic product.

    Search all subsets of an existing 5/6-ring perimeter. Among edits at the
    same distance, prefer the one with the most support under the current logits.
    """
    original = molecule(atoms, charges, bonds, spec)
    if original is None or verify_aromatic_assignment(atoms, charges, bonds, spec, edges):
        return []
    full = bonds.copy()
    changes = []
    for k, (i, j, aromatic) in enumerate(edges):
        full[i, j] = full[j, i] = aromatic
        if bonds[i, j] != aromatic:
            changes.append(k)
    if not verify_aromatic_assignment(atoms, charges, full, spec, edges, preserve=original):
        return []
    target = inspect_graph(atoms, charges, full, spec).smiles
    if target is None:
        return []
    costs = [float(logits[k, bonds[i, j]] - logits[k, label]) for k, (i, j, label) in enumerate(edges)]
    for size in range(1, len(changes) + 1):
        for subset in sorted(combinations(changes, size), key=lambda ids: sum(costs[k] for k in ids)):
            trial = bonds.copy()
            for k in subset:
                i, j, label = edges[k]
                trial[i, j] = trial[j, i] = label
            if inspect_graph(atoms, charges, trial, spec).smiles == target and verify_aromatic_assignment(
                atoms, charges, trial, spec, edges, preserve=original
            ):
                return list(subset)
    return []


@dataclass
class Positive:
    reference: ReplayAnchor
    edges: list


@torch.inference_mode()
def sampled_positives(model, draws, seed):
    """Find actual aromatic perimeters in fresh, unmodified categorical training samples."""
    device = next(model.parameters()).device
    z_bank = torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    bank = []
    with rdBase.BlockLogs():
        for z in z_bank.split(16):
            out = model.decode(z.to(device))
            hard = sample_hard_graph(out, model.spec, generator=rng).to("cpu")
            symmetric = out.symmetric_bond_logits
            for row, (a, c, b) in enumerate(zip(hard.atoms, hard.charges, hard.bonds)):
                mol = molecule(a.numpy(), c.numpy(), b.numpy(), model.spec)
                if mol is None:
                    continue
                slots = a.nonzero().flatten().tolist()
                for ring in mol.GetRingInfo().AtomRings():
                    if len(ring) not in (5, 6):
                        continue
                    perimeter = list(zip(ring, ring[1:] + ring[:1]))
                    if not all(mol.GetBondBetweenAtoms(i, j).GetIsAromatic() for i, j in perimeter):
                        continue
                    if Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False)) is None:
                        continue
                    edges = [(slots[i], slots[j], int(b[slots[i], slots[j]])) for i, j in perimeter]
                    reference = DecoderOutput(
                        *(x[row].to("cpu", torch.float16) for x in (out.atoms, out.charges, symmetric))
                    )
                    bank.append(Positive(ReplayAnchor(z[row].clone(), reference, a.ne(0)), edges))
                    break
    return bank


def margin(logits, labels, target_gap=1.0):
    """Penalize edges whose target log-odds against all other classes are below the margin."""
    labels = torch.as_tensor(labels, device=logits.device).long()
    logits = logits.float()
    other = logits.masked_fill(F.one_hot(labels, logits.shape[-1]).bool(), -torch.inf).logsumexp(-1)
    return (target_gap + other - logits.gather(-1, labels[:, None]).squeeze(-1)).clamp_min(0).mean()


def kekule_target(atoms, charges, bonds, edges, logits, spec):
    """Choose one intact verified alternating assignment, preserving off-ring chemistry."""
    original = molecule(atoms, charges, bonds, spec)
    if original is None or verify_aromatic_assignment(atoms, charges, bonds, spec, edges):
        return None
    choices = assignments(atoms, charges, bonds, spec, edges, original)
    aromatic = spec.bond_names.index("AROMATIC")
    # Require the existing verifier's canonical all-aromatic reference product.
    if not choices or choices[0] != (aromatic,) * len(edges):
        return None
    alternatives = [labels for labels in choices if aromatic not in labels]
    if not alternatives:
        return None
    # A whole-pattern target prevents selecting incompatible edges from opposite
    # Kekulé assignments. Ranking is detached before differentiating the margin.
    return max(alternatives, key=lambda labels: sum(logits[k, v] for k, v in enumerate(labels)))


class MarginProtocol:
    def __init__(self, model, *, seed=2026112671):
        self.seed = seed
        self.sites, counts = build_sites(model, 4096, seed)
        self.positives = sampled_positives(model, 2048, seed + 2)
        self.anchors = build_valid_anchors(model, draws=256, seed=seed + 5)
        if not self.positives or not self.anchors:
            raise RuntimeError("Empty confirmed-positive or reference set")
        for a in self.anchors:
            a.decoded.bonds = (a.decoded.bonds + a.decoded.bonds.transpose(0, 1)) * 0.5
        histogram, shares = Counter(), []
        with torch.inference_mode(), rdBase.BlockLogs():
            for site in self.sites:
                ref = site.reference.decoded
                a, c = site.atoms.numpy(), site.charges.numpy()
                b = ref.bonds.argmax(-1).masked_fill(~site.bond_presence, 0).numpy()
                logits = torch.stack([ref.bonds[i, j] for i, j, _ in site.perimeter]).float()
                edits = minimal_edit(a, c, b, site.perimeter, logits.numpy(), model.spec)
                histogram[len(edits)] += 1
                accepted = assignments(a, c, b, model.spec, site.perimeter, molecule(a, c, b, model.spec))
                if accepted and accepted[0] == tuple(k for _, _, k in site.perimeter):
                    weights = logits.log_softmax(-1)[torch.arange(len(logits)), torch.tensor(accepted)].sum(
                        -1
                    )
                    shares.append(float(weights.softmax(0)[0]))
        self.audit = dict(
            bank=counts,
            minimal_edits=dict(histogram),
            aromatic_label_posterior_median=float(np.median(shares)),
            audited_assignments=len(shares),
            sampled_positive_count=len(self.positives),
            independent_anchor_count=len(self.anchors),
        )

    def auxiliary(self, arm, model, step, *, weight=0.06, edit_scale=1.0, site_target=None):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("The aromatic margin weight must be finite and positive")
        if not 0 < edit_scale <= 1:
            raise ValueError("Expected a positive edit multiplier at most one")
        if (step + 1) % 4:
            return None
        if arm not in ("margin", "margin_head", "kekule"):
            raise ValueError(arm)
        rng = torch.Generator().manual_seed(self.seed + 10 + step)

        def choose(bank, n):
            return [bank[i] for i in torch.randint(len(bank), (n,), generator=rng).tolist()]

        sites, positive, anchors = choose(self.sites, 4), choose(self.positives, 4), choose(self.anchors, 4)
        references = [s.reference for s in sites] + [p.reference for p in positive] + anchors

        def backward():
            device = next(model.parameters()).device
            z = torch.stack([a.latent for a in references]).to(device)
            was_training = model.decoder.training
            model.decoder.eval()
            try:
                out = model.decode(z)
            finally:
                model.decoder.train(was_training)
            hard = out.harden(model.spec).to("cpu")
            bonds = out.symmetric_bond_logits
            exclude = torch.zeros_like(bonds[..., 0], dtype=torch.bool)
            zero = bonds[0, 0, 0, 0] * 0
            edit, retention = zero, zero
            n = changed = four_eligible = 0
            with rdBase.BlockLogs():
                for row in _same_sites(hard, sites):
                    edges = sites[row].perimeter
                    logits = torch.stack([bonds[row, i, j] for i, j, _ in edges])
                    fields = [x[row].numpy() for x in (hard.atoms, hard.charges, hard.bonds)]
                    scores = logits.detach().float().cpu().numpy()
                    if arm == "kekule":
                        labels = (kekule_target(*fields, edges, scores, model.spec) if site_target is None
                                  else site_target(sites[row], fields, model.spec))
                        if labels is None:
                            continue
                        if site_target is not None and sites[row].cost == 4:
                            four_eligible += 1
                        edit = edit + margin(logits, labels) / len(sites)
                        n += 1
                        for (i, j, _), label in zip(edges, labels, strict=True):
                            if fields[2][i, j] != label:
                                changed += 1
                                exclude[row, i, j] = exclude[row, j, i] = True
                        continue
                    indices = minimal_edit(*fields, edges, scores, model.spec)
                    if indices:
                        edit = edit + margin(logits[indices], [edges[k][2] for k in indices]) / len(sites)
                        n += 1
                        changed += len(indices)
                        for k in indices:
                            i, j, _ = edges[k]
                            exclude[row, i, j] = exclude[row, j, i] = True
            for row, item in enumerate(positive, start=len(sites)):
                logits = torch.stack([bonds[row, i, j] for i, j, _ in item.edges])
                retention = retention + margin(logits, [k for _, _, k in item.edges]) / len(positive)
            guard = _anchor_loss(
                DecoderOutput(out.atoms, out.charges, bonds), references, exclude_pairs=exclude
            )
            loss = weight * (edit_scale * edit + 0.5 * retention + 3.0 * guard)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite aromatic margin objective")
            if arm == "margin_head":
                loss.backward(inputs=tuple(model.decoder.bond_head.parameters()))
            else:
                loss.backward()
            return float(loss.detach()), dict(
                sites=n,
                inspected=len(sites),
                edited_edges=changed,
                edit_scale=edit_scale,
                retention_sites=len(positive),
                margin=float(edit.detach()),
                positive_margin=float(retention.detach()),
                anchor_kl=float(guard.detach()),
                **(dict(four_drawn=sum(s.cost == 4 for s in sites), four_eligible=four_eligible)
                   if site_target is not None else {}),
            )

        return backward
