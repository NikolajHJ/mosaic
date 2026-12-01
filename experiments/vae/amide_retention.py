"""Retain verified parent amides by supervising only their two defining bonds."""

from dataclasses import dataclass

import numpy as np
from rdkit import rdBase
import torch
from torch.nn import functional as F

from experiments.vae.whole_ring import molecule
from latentmol.guidance.motif_completion import AMIDE, _roundtrips


@dataclass
class Amide:
    latent: torch.Tensor
    slots: tuple
    atoms: tuple
    charges: tuple


@torch.inference_mode()
def build_amides(model, draws, seed):
    if model.training:
        raise ValueError("Mine the parent in evaluation mode")
    device = next(model.parameters()).device
    points = torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed))
    sites = []
    with rdBase.BlockLogs():
        for chunk in points.split(16):
            hard = model.decode(chunk.to(device)).harden(model.spec).to("cpu")
            for row, (a, c, b) in enumerate(zip(hard.atoms, hard.charges, hard.bonds, strict=True)):
                mol = molecule(a.numpy(), c.numpy(), b.numpy(), model.spec)
                if mol is None or not _roundtrips(mol):
                    continue
                match = mol.GetSubstructMatch(AMIDE)
                if match:
                    slots = tuple(np.flatnonzero(a.numpy())[list(match)].tolist())
                    sites.append(Amide(chunk[row].clone(), slots, tuple(a[list(slots)].tolist()),
                                       tuple(c[list(slots)].tolist())))
    if not sites:
        raise RuntimeError("No verified parent amides")
    return sites


def amide_edges(site, atoms, charges, bonds, spec):
    """Retain an existing motif or restore its bond orders on an intact C/O/N skeleton."""
    slots = list(site.slots)
    if tuple(atoms[slots]) != site.atoms or tuple(charges[slots]) != site.charges:
        return [], "slot_changed"
    carbon, oxygen, nitrogen = slots
    edges = [(carbon, oxygen, spec.bond_names.index("DOUBLE")),
             (carbon, nitrogen, spec.bond_names.index("SINGLE"))]
    if any(not bonds[i, j] for i, j, _ in edges):
        return [], "edge_missing"
    present = np.flatnonzero(atoms).tolist()
    match = tuple(present.index(i) for i in slots)
    original = molecule(atoms, charges, bonds, spec)
    if original is None:
        return [], "invalid"
    trial = bonds.copy()
    for i, j, label in edges:
        trial[i, j] = trial[j, i] = label
    candidate = molecule(atoms, charges, trial, spec)
    if candidate is None or match not in candidate.GetSubstructMatches(AMIDE, uniquify=False) or not _roundtrips(candidate):
        return [], "incompatible"
    return edges, "retained" if all(bonds[i, j] == k for i, j, k in edges) else "restorable"


def amide_backward(model, sites, weight):
    device = next(model.parameters()).device
    mode = model.decoder.training
    model.decoder.eval()
    try:
        out = model.decode(torch.stack([s.latent for s in sites]).to(device))
    finally:
        model.decoder.train(mode)
    hard = out.harden(model.spec).to("cpu")
    bonds = out.symmetric_bond_logits
    losses, counts = [], {}
    with rdBase.BlockLogs():
        for row, site in enumerate(sites):
            fields = [f[row].numpy() for f in (hard.atoms, hard.charges, hard.bonds)]
            edges, reason = amide_edges(site, *fields, model.spec)
            counts[reason] = counts.get(reason, 0) + 1
            for i, j, target in edges:
                logits = bonds[row, i, j].float()
                others = torch.cat((logits[:target], logits[target + 1:]))
                losses.append(F.softplus(1.0 + others.logsumexp(0) - logits[target]))
    # Fixed denominator keeps rare eligible sites from receiving a larger per-edge weight.
    loss = sum(losses, bonds[0, 0, 0, 0] * 0) * (weight / (2 * len(sites)))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite amide retention loss")
    loss.backward()
    return float(loss.detach()), counts
