"""Verify optional aromatic ring targets on existing atom slots for training."""

import itertools
from dataclasses import dataclass

import numpy as np
from latentmol.chemistry import _label_molecule
from latentmol.guidance.motif_completion import AMIDE
from rdkit import Chem


@dataclass(frozen=True)
class RingTargets:
    status: str
    order: np.ndarray | None = None
    closure: np.ndarray | None = None


def sanitized_molecule(atoms, charges, bonds, spec, active):
    """Use the same explicit slot labels and validity requirements as raw scoring."""
    mol = _label_molecule(atoms, charges, bonds[np.ix_(active, active)], spec, active)
    if Chem.SanitizeMol(mol, catchErrors=True) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return None
    return mol


def ring_candidates(mol, *, close, limit):
    """Return bounded eligible simple perimeters with zero or one absent edge."""
    bond_types = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
    neighbors = {}
    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() in (6, 7, 8, 16)
            and atom.GetFormalCharge() == 0
            and not atom.GetIsAromatic()
        ):
            neighbors[atom.GetIdx()] = {
                b.GetOtherAtomIdx(atom.GetIdx())
                for b in atom.GetBonds()
                if b.GetBondType() in bond_types
            }

    def eligible(path):
        types = [mol.GetAtomWithIdx(i).GetAtomicNum() for i in path]
        if len(path) == 6 and any(a not in (6, 7) for a in types):
            return False
        if len(path) == 5 and all(a == 6 for a in types):
            return False
        for i, number in zip(path, types, strict=True):
            atom = mol.GetAtomWithIdx(i)
            final_degree = atom.GetDegree() + int(close and i in (path[0], path[-1]))
            if final_degree > (3 if number == 6 else 2):
                return False
            if any(
                b.GetOtherAtomIdx(i) not in path
                and b.GetBondType() != Chem.BondType.SINGLE
                for b in atom.GetBonds()
            ):
                return False
        return True

    if not close:
        return [
            ring
            for ring in mol.GetRingInfo().AtomRings()
            if len(ring) in (5, 6)
            and all(i in neighbors for i in ring)
            and all(j in neighbors[i] for i, j in zip(ring, ring[1:] + ring[:1]))
            and eligible(ring)
        ][:limit]

    paths = []
    for start in neighbors:
        agenda = [(start,)]
        while agenda and len(paths) < limit * 4:
            path = agenda.pop()
            last = path[-1]
            # Choose a genuine closure of the path, with no shorter cycle.
            if (
                len(path) in (5, 6)
                and start < last
                and eligible(path)
                and len(Chem.GetShortestPath(mol, start, last)) == len(path)
            ):
                paths.append(path)
            if len(path) < 6:
                agenda.extend(
                    (*path, nxt)
                    for nxt in sorted(neighbors[last])
                    if nxt in neighbors
                    and nxt not in path
                    and not any(mol.GetBondBetweenAtoms(k, nxt) for k in path[:-1])
                )
        if len(paths) >= limit * 4:
            break
    return sorted(
        paths,
        key=lambda p: (
            -sum(
                mol.GetBondBetweenAtoms(i, j).GetBondType() == Chem.BondType.DOUBLE
                for i, j in itertools.pairwise(p)
            ),
            -len(p),
            p,
        ),
    )[:limit]


def aromatic_targets(atoms, charges, bonds, spec, *, allow_closure=True, limit=8):
    """Return at most one sanitized target of each kind with unchanged atoms and charges."""
    active = np.flatnonzero(atoms)
    if not len(active):
        return RingTargets("invalid")
    mol = sanitized_molecule(atoms, charges, bonds, spec, active)
    if mol is None:
        return RingTargets("invalid")
    if any(b.GetIsAromatic() for b in mol.GetBonds()):
        return RingTargets("aromatic")

    aromatic = spec.bond_names.index("AROMATIC")
    amides = len(mol.GetSubstructMatches(AMIDE))

    def attempt(close):
        for path in ring_candidates(mol, close=close, limit=limit):
            left = active[list(path)]
            right = np.roll(left, -1)
            proposal = bonds.copy()
            proposal[left, right] = proposal[right, left] = aromatic
            product = sanitized_molecule(atoms, charges, proposal, spec, active)
            if product is None or any(
                not product.GetBondBetweenAtoms(i, j).GetIsAromatic()
                for i, j in zip(path, path[1:] + path[:1])
            ):
                continue
            if len(product.GetSubstructMatches(AMIDE)) < amides:
                continue
            if any(
                atom.GetFormalCharge() != spec.formal_charges[charges[k]]
                for k, atom in zip(active, product.GetAtoms(), strict=True)
            ):
                continue
            return proposal
        return None

    order = attempt(False)
    closure = attempt(True) if allow_closure else None
    return RingTargets("nonaromatic", order, closure)
