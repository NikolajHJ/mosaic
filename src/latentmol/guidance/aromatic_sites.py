"""Bounded aromatic edit candidates on an existing discrete molecular graph."""

import numpy as np
from rdkit import Chem

from latentmol.chemistry import _label_molecule
from latentmol.guidance.motif_completion import _valid


def aromatic_candidates(mol, slots, logits, aromatic, *, closures=False, limit=3, require_unsaturation=False):
    """Rank ring-perimeter labels by live bond support, then cap sanitization work."""
    if closures:
        distances = Chem.GetDistanceMatrix(mol)
        pairs = np.transpose(np.triu(np.isin(distances, (4, 5)), 1).nonzero())
        if not len(pairs):
            return []
        left, right = slots[pairs[:, 0]], slots[pairs[:, 1]]
        scores = logits[left, right, aromatic] - logits[left, right, 0]
        rings = [Chem.GetShortestPath(mol, int(i), int(j)) for i, j in pairs[np.argsort(-scores)[:12]]]
    else:
        rings = [ring for ring in mol.GetRingInfo().AtomRings() if len(ring) in (5, 6)]
    candidates = []
    for ring in rings:
        if any(mol.GetAtomWithIdx(i).GetAtomicNum() not in (6, 7, 8, 16)
               or mol.GetAtomWithIdx(i).GetFormalCharge() for i in ring):
            continue
        pairs = list(zip(ring, ring[1:] + ring[:1]))
        if require_unsaturation and not any(mol.GetBondBetweenAtoms(i, j).GetBondType() == Chem.BondType.DOUBLE
                                            for i, j in pairs):
            continue
        perimeter = [(int(slots[i]), int(slots[j]), aromatic) for i, j in pairs]
        cost = np.mean([np.logaddexp.reduce(logits[i, j]) - logits[i, j, label]
                        for i, j, label in perimeter])
        candidates.append((float(cost), perimeter))
    return sorted(candidates, key=lambda item: item[0])[:limit]


def verify_aromatic_assignment(atoms, charges, bonds, spec, perimeter, *, preserve=None):
    """Return whether an entire graph is valid and the selected perimeter is aromatic."""
    slots = np.flatnonzero(atoms)
    positions = {int(slot): i for i, slot in enumerate(slots)}
    mol = _label_molecule(atoms, charges, bonds[np.ix_(slots, slots)], spec, slots)
    if not _valid(mol):
        return None
    on_ring = set()
    for i, j, _ in perimeter:
        if i not in positions or j not in positions:
            return False
        edge = mol.GetBondBetweenAtoms(positions[i], positions[j])
        if edge is None or not edge.GetIsAromatic():
            return False
        on_ring.add(tuple(sorted((positions[i], positions[j]))))
    if preserve is not None:
        for bond in preserve.GetBonds():
            endpoints = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            if endpoints not in on_ring:
                counterpart = mol.GetBondBetweenAtoms(*endpoints)
                if counterpart is None or counterpart.GetBondType() != bond.GetBondType():
                    return False
    return True
