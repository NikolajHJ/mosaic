"""Verified ring-label alternatives and a local replay loss for the isolated pilot."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from experiments.vae.aromatic_replay import ReplayAnchor, _anchor_loss, _same_sites
from latentmol.chemistry import _label_molecule
from latentmol.guidance.aromatic_sites import aromatic_candidates
from latentmol.guidance.motif_completion import _valid
from latentmol.representation import DecoderOutput


@dataclass
class Ring:
    latent: torch.Tensor
    perimeter: tuple
    atoms: torch.Tensor
    charges: torch.Tensor
    bond_presence: torch.Tensor
    reference: ReplayAnchor


def molecule(atoms, charges, bonds, spec):
    slots = np.flatnonzero(atoms)
    if not len(slots):
        return None
    mol = _label_molecule(atoms, charges, bonds[np.ix_(slots, slots)], spec, slots)
    return mol if _valid(mol) else None


def assignments(atoms, charges, bonds, spec, edges, original):
    """Distinct raw assignments that sanitize to the same slot-mapped aromatic product."""
    if original is None:
        return []
    slots = np.flatnonzero(atoms)
    index = {int(slot): i for i, slot in enumerate(slots)}
    local = [(index[i], index[j]) for i, j, _ in edges]
    edge_set = {tuple(sorted(pair)) for pair in local}
    length = len(edges)
    aromatic, single, double = (spec.bond_names.index(name) for name in ("AROMATIC", "SINGLE", "DOUBLE"))
    # Perimeters from RDKit's AtomRings follow cyclic order. Generate each
    # alternating six-ring assignment, or each possible donor position on a five-ring.
    kekule = tuple(double if i % 2 == 0 and i < 2 * (length // 2) else single for i in range(length))
    candidates = [(aromatic,) * length, *sorted({kekule[i:] + kekule[:i] for i in range(length)})]
    protected = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in original.GetBonds()
                 if tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) not in edge_set]
    accepted = []
    for candidate in candidates:
        edited = bonds.copy()
        for (i, j, _), label in zip(edges, candidate, strict=True):
            edited[i, j] = edited[j, i] = label
        product = molecule(atoms, charges, edited, spec)
        if (product is None or not all(product.GetBondBetweenAtoms(i, j).GetIsAromatic() for i, j in local)
                or any(product.GetBondBetweenAtoms(i, j).GetBondType() != kind for i, j, kind in protected)):
            continue
        smiles = Chem.MolToSmiles(product, isomericSmiles=False)
        if not accepted:
            endpoint = smiles
            if Chem.MolFromSmiles(endpoint) is None:
                continue
        if smiles == endpoint:
            accepted.append(candidate)
    return accepted


@torch.inference_mode()
def build_sites(model, draws, seed, batch=16):
    if model.training:
        raise ValueError("Build banks from a frozen evaluation-mode checkpoint")
    sites = []
    counts = Counter(draws=draws)
    device = next(model.parameters()).device
    points = torch.randn(draws, model.config.latent, generator=torch.Generator().manual_seed(seed))
    aromatic = model.spec.bond_names.index("AROMATIC")
    with rdBase.BlockLogs():
        for z in points.split(batch):
            out = model.decode(z.to(device))
            hard = out.harden(model.spec).to("cpu")
            logits = out.symmetric_bond_logits.cpu()
            for row, (a, c, b) in enumerate(zip(hard.atoms, hard.charges, hard.bonds)):
                atoms, charges, bonds = a.numpy(), c.numpy(), b.numpy()
                mol = molecule(atoms, charges, bonds, model.spec)
                if mol is None or rdMolDescriptors.CalcNumAromaticRings(mol):
                    continue
                for _, edges in aromatic_candidates(mol, np.flatnonzero(atoms), logits[row].numpy(), aromatic,
                                                     require_unsaturation=True):
                    alternatives = assignments(atoms, charges, bonds, model.spec, edges, mol)
                    if len(alternatives) < 2:
                        continue
                    teacher = DecoderOutput(*(x[row].detach().to("cpu", torch.float16)
                                              for x in (out.atoms, out.charges, logits)))
                    anchor = ReplayAnchor(z[row].clone(), teacher, a.ne(0))
                    sites.append(Ring(anchor.latent, tuple(edges), a.clone(), c.clone(), b.ne(0), anchor))
                    counts[f"ring_{len(edges)}"] += 1
                    counts[f"assignments_{len(alternatives)}"] += 1
                    break
    if not sites:
        raise RuntimeError("No verified whole-ring targets in the fixed panel")
    counts["sites"] = len(sites)
    return sites, dict(counts)


def whole_ring_nll(logits, alternatives):
    """Per-edge negative log of the total probability of distinct complete assignments."""
    labels = torch.as_tensor(alternatives, dtype=torch.long, device=logits.device)
    edge_logp = logits.float().log_softmax(-1)
    selected = edge_logp[torch.arange(len(logits), device=logits.device), labels]
    return -selected.sum(-1).logsumexp(0) / len(logits)


def replay_objective(model, sites, anchors=(), protection_weight=0.):
    """Revalidate each proposed product on the current graph before using its gradient."""
    device = next(model.parameters()).device
    z = torch.stack([item.latent for item in (*sites, *anchors)]).to(device)
    was_training = model.decoder.training
    model.decoder.eval()
    try:
        out = model.decode(z)
    finally:
        model.decoder.train(was_training)
    bonds = out.symmetric_bond_logits
    hard = out.harden(model.spec).to("cpu")
    terms = []
    count = len(sites)
    kept = _same_sites(hard, sites)
    with rdBase.BlockLogs():
        for row in kept:
            edges = sites[row].perimeter
            a, c, b = (field[row].numpy() for field in (hard.atoms, hard.charges, hard.bonds))
            choices = assignments(a, c, b, model.spec, edges, molecule(a, c, b, model.spec))
            if choices:
                terms.append(whole_ring_nll(torch.stack([bonds[row, i, j] for i, j, _ in edges]), choices))
    raw = sum(terms, bonds[0, 0, 0, 0] * 0) / count
    loss = raw
    guard = torch.zeros_like(raw)
    if protection_weight:
        # Split the weight equally between preservation on the edited examples
        # and preservation on unrelated valid random molecules.
        if not anchors:
            raise ValueError("Protected replay needs independent anchors")
        excluded = torch.zeros_like(bonds[:count, :, :, 0], dtype=torch.bool)
        for row, site in enumerate(sites):
            for i, j, _ in site.perimeter:
                excluded[row, i, j] = excluded[row, j, i] = True
        local = DecoderOutput(out.atoms[:count], out.charges[:count], bonds[:count])
        remote = DecoderOutput(out.atoms[count:], out.charges[count:], bonds[count:])
        guard = 0.5 * (_anchor_loss(local, [s.reference for s in sites], exclude_pairs=excluded)
                       + _anchor_loss(remote, anchors))
        loss = loss + protection_weight * guard
    return loss, dict(sites=len(terms), inspected=count, anchors=len(anchors), ring_nll=float(raw.detach()),
                      retention=float(guard.detach()))
