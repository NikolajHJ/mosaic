"""Sparse bond supervision on verified, bounded motif edit proposals."""

import math

import numpy as np
from rdkit import rdBase
from rdkit.Chem import rdMolDescriptors
import torch
from torch.nn import functional as F

from latentmol.chemistry import _label_molecule
from latentmol.guidance.aromatic_sites import aromatic_candidates, verify_aromatic_assignment
from latentmol.guidance.motif_completion import _completion_targets, _valid
from latentmol.representation import DecoderOutput


def scheduled_direct_motif(config, update, available):
    policy = config.get("direct_motif")
    if policy is None:
        return None
    if set(policy) - {"proposal"} != {"motif", "draws", "every_updates", "weight"}:
        raise ValueError("Direct motif policy requires motif, draws, every_updates and weight")
    if (policy["motif"] not in {"amide", "aromatic"}
            or type(policy["draws"]) is not int or not 1 <= policy["draws"] <= available
            or type(policy["every_updates"]) is not int or policy["every_updates"] <= 0
            or type(policy["weight"]) not in (int, float)
            or not math.isfinite(policy["weight"]) or policy["weight"] < 0):
        raise ValueError("Invalid direct motif policy")
    if "proposal" in policy and (policy["proposal"] != "capped_existing_rings" or policy["motif"] != "aromatic"):
        raise ValueError("Unsupported direct motif proposal policy")
    return policy if policy["weight"] and (update - config["parent_updates"] + 1) % policy["every_updates"] == 0 else None


def _near_site_guard(atoms, bonds, edges):
    # Cap occupied nonedges and existing bonds separately. Keep nearby
    # off-site bond types modestly stable as well as guarding against shortcuts.
    site = {slot for left, right, _ in edges for slot in (left, right)}
    pairs = sorted({(min(left, right), max(left, right)) for left in site
                    for right in np.flatnonzero(atoms) if left != right})
    edited = {(min(left, right), max(left, right)) for left, right, _ in edges}
    present = [(left, right, int(bonds[left, right])) for left, right in pairs
               if (left, right) not in edited and bonds[left, right]]
    absent = [(left, right, 0) for left, right in pairs if not bonds[left, right]]
    return present[:4] + absent[:4]


def _verified_sites(decoded, spec, motif, proposal=None):
    with torch.no_grad(), rdBase.BlockLogs():
        hard = decoded.harden(spec).to("cpu")
        arrays = [field.numpy() for field in (hard.atoms, hard.charges, hard.bonds)]
        if proposal == "capped_existing_rings":
            return _capped_ring_sites(arrays, decoded.symmetric_bond_logits.float().cpu().numpy(), spec)
        sites, guard = [], []
        for row, (atoms, charges, bonds) in enumerate(zip(*arrays, strict=True)):
            rings, amides = _completion_targets(
                atoms, charges, bonds, spec, motif == "aromatic", motif == "amide",
                max_candidates=1, preserve_ring_environment=True)
            edges = rings if motif == "aromatic" else amides
            if edges:
                sites.append([(row, i, j, label) for i, j, label in edges])
                guard.extend((row, i, j, label) for i, j, label in _near_site_guard(atoms, bonds, edges))
    return sites, guard


def _capped_ring_sites(arrays, bond_logits, spec):
    # Try just the highest-support existing ring per graph and update the four
    # best verified sites. Never create an edge to make a site eligible.
    verified = []
    aromatic = spec.bond_names.index("AROMATIC")
    for row, (atoms, charges, bonds, logits) in enumerate(zip(*arrays, bond_logits, strict=True)):
        active = np.flatnonzero(atoms)
        if not len(active):
            continue
        original = _label_molecule(atoms, charges, bonds[np.ix_(active, active)], spec, active)
        if not _valid(original) or rdMolDescriptors.CalcNumAromaticRings(original):
            continue
        for score, edges in aromatic_candidates(original, active, logits, aromatic, limit=1):
            edited = bonds.copy()
            for i, j, label in edges:
                edited[i, j] = edited[j, i] = label
            if verify_aromatic_assignment(atoms, charges, edited, spec, edges, preserve=original):
                verified.append((score, row, edges))
    sites, guards = [], []
    for _, row, edges in sorted(verified, key=lambda item: item[0])[:4]:
        sites.append([(row, i, j, label) for i, j, label in edges])
        guards.extend((row, i, j, label) for i, j, label in _near_site_guard(arrays[0][row], arrays[2][row], edges))
    return sites, guards


def _gather_bond_logits(bonds, entries):
    row, left, right, labels = torch.as_tensor(entries, dtype=torch.long, device=bonds.device).unbind(-1)
    logits = (bonds[row, left, right] + bonds[row, right, left]) * 0.5
    return logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits, labels


def direct_motif_loss(decoded, spec, *, motif, draws, proposal=None):
    """Score one verified edit per inspected prior, without an extra model forward."""
    if motif not in {"amide", "aromatic"} or not 1 <= draws <= len(decoded.atoms):
        raise ValueError("Expected an available prior slice and a supported motif")
    if proposal is not None and (motif != "aromatic" or proposal != "capped_existing_rings"):
        raise ValueError("Unsupported direct motif proposal policy")
    subset = DecoderOutput(decoded.atoms[:draws], decoded.charges[:draws], decoded.bonds[:draws])
    sites, guards = _verified_sites(subset, spec, motif, proposal)
    return direct_motif_site_loss(decoded, sites, guards, motif=motif, draws=draws)


def direct_motif_site_loss(decoded, sites, guards, *, motif, draws):
    """Score preverified slots against live bond logits."""
    zero = decoded.bonds[0, 0, 0, 0] * 0
    if not sites:
        return zero, dict(inspected=draws, sites=0, guard_edges=0)
    by_length = {}
    for site in sites:
        by_length.setdefault(len(site), []).append(site)
    edit = zero
    for length, group in by_length.items():
        logits, labels = _gather_bond_logits(decoded.bonds, group)
        # Conditional types keep NO_BOND out of the desired bond-order competition.
        per_edge = -logits[..., 1:].log_softmax(-1).gather(-1, (labels - 1)[..., None]).squeeze(-1)
        per_site = per_edge.mean(-1)
        if motif == "aromatic":
            # A smooth worst-edge term boosts the bottleneck of a verified full ring.
            temperature = 0.5
            bottleneck = temperature * ((per_edge / temperature).logsumexp(-1) - math.log(length))
            per_site = 0.5 * (per_site + bottleneck)
        edit = edit + per_site.sum() / draws
    guard = zero
    if guards:
        keep_logits, keep_labels = _gather_bond_logits(decoded.bonds, guards)
        keep = keep_logits.gather(-1, keep_labels[:, None]).squeeze(-1)
        competing = keep_logits.masked_fill(F.one_hot(keep_labels, keep_logits.shape[-1]).bool(), -torch.inf)
        # Only penalize vulnerable local labels. Confident off-site edges get no update.
        guard = F.relu(competing.logsumexp(-1) - keep + 0.5).mean()
    loss = edit + 0.1 * (len(sites) / draws) * guard
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("Nonfinite direct motif objective")
    return loss, dict(inspected=draws, sites=len(sites), guard_edges=len(guards),
                      edit=float(edit.detach()), guard=float(guard.detach()))
