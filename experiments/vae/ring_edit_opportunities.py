"""Enumerate aromatic products of an isolated ring and measure their minimum edit distance.

An edit changes one existing single/double perimeter bond. Each sanitized
product keeps its cheapest assignment, so a costly resonance form cannot
artificially create an opportunity. Atom identity, charge and topology stay
fixed; changing the degree of unsaturation can change implicit hydrogens.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


SINGLE = Chem.BondType.SINGLE
DOUBLE = Chem.BondType.DOUBLE


@dataclass(frozen=True)
class Opportunity:
    product: str
    ring: tuple
    doubles: tuple
    cost: int


def opportunities(molecule, *, sizes=(5, 6)):
    """Return the cheapest verified Kekulé assignment per distinct product."""
    if len(Chem.GetMolFrags(molecule)) != 1 or rdMolDescriptors.CalcNumAromaticRings(molecule):
        return []
    rings = molecule.GetRingInfo().AtomRings()
    memberships = Counter(index for ring in rings for index in ring)
    products = {}
    for ring in rings:
        if len(ring) not in sizes or any(memberships[index] != 1 for index in ring):
            continue
        atoms = [molecule.GetAtomWithIdx(index) for index in ring]
        allowed = ('C', 'N') if len(ring) == 6 else ('C', 'N', 'O', 'S')
        if any(atom.GetSymbol() not in allowed or atom.GetFormalCharge()
               or atom.GetNumRadicalElectrons() or atom.GetNumExplicitHs()
               or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in atoms):
            continue
        if len(ring) == 6 and any(a.GetDegree() > (3 if a.GetSymbol() == 'C' else 2) for a in atoms):
            continue
        if len(ring) == 5 and all(a.GetSymbol() == 'C' for a in atoms):
            continue
        if any(b.GetBondType() != SINGLE for a in atoms for b in a.GetBonds()
               if b.GetOtherAtomIdx(a.GetIdx()) not in ring):
            continue
        edges = [molecule.GetBondBetweenAtoms(i, j).GetIdx() for i, j in zip(ring, ring[1:] + ring[:1])]
        orders = [molecule.GetBondWithIdx(i).GetBondType() for i in edges]
        if any(order not in (SINGLE, DOUBLE) for order in orders):
            continue
        for offset in range(2 if len(ring) == 6 else 5):
            doubles = tuple((offset + 2*k) % len(ring) for k in range(len(ring)//2))
            labels = [DOUBLE if j in doubles else SINGLE for j in range(len(ring))]
            cost = sum(x != y for x, y in zip(labels, orders))
            if not 1 <= cost <= 4:
                continue
            candidate = Chem.RWMol(molecule)
            for idx, label in zip(edges, labels):
                candidate.GetBondWithIdx(idx).SetBondType(label)
            if Chem.SanitizeMol(candidate, catchErrors=True):
                continue
            if not all(candidate.GetBondWithIdx(i).GetIsAromatic() for i in edges):
                continue
            if any(a.GetNumRadicalElectrons() for a in candidate.GetAtoms()):
                continue
            if any(b.GetBondType() != candidate.GetBondWithIdx(b.GetIdx()).GetBondType()
                   for b in molecule.GetBonds() if b.GetIdx() not in edges):
                continue
            product = Chem.MolToSmiles(candidate)
            parsed = Chem.MolFromSmiles(product)
            if parsed is None or Chem.MolToSmiles(parsed) != product:
                continue
            item = Opportunity(product, tuple(ring), doubles, cost)
            if product not in products or cost < products[product].cost:
                products[product] = item
    return sorted(products.values(), key=lambda x: (x.cost, x.product))


@lru_cache(maxsize=32768)
def classify(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    raw = Chem.MolToSmiles(mol)
    return raw, bool(rdMolDescriptors.CalcNumAromaticRings(mol)), opportunities(mol)


def summarize(samples):
    counts = Counter(draws=len(samples))
    raw, allowed_three, allowed_four = set(), set(), set()
    four_only_products = set()
    for s in samples:
        row = classify(s)
        if row is None:
            continue
        smiles, aromatic, options = row
        counts['valid'] += 1
        if aromatic:
            raw.add(smiles)
            allowed_three.add(smiles)
            allowed_four.add(smiles)
            continue
        if not options:
            continue
        chosen = options[0]
        if chosen.cost <= 3:
            allowed_three.add(chosen.product)
        allowed_four.add(chosen.product)
        counts[f'cheapest_{chosen.cost}'] += 1
        four = [x for x in options if x.cost == 4]
        if four:
            counts['draws_with_four_edit_product'] += 1
            four_only_products.update(x.product for x in four)
        if chosen.cost == 4:
            counts[f'only_four_ring_{len(chosen.ring)}'] += 1
    return dict(counts, raw_aromatics=len(raw), three_aromatics=len(allowed_three),
                four_aromatics=len(allowed_four), distinct_four_edit_opportunities=len(four_only_products))


def audit(paths, output):
    result = {}
    with rdBase.BlockLogs():
        for path in paths:
            data = json.loads(path.read_bytes())
            summary = {}
            for key in ('categorical', 'argmax'):
                if 'rows' in data:
                    samples = [row[0] for row in data['rows'][key]]
                else:
                    samples = data[key]
                summary[key] = summarize(samples)
            result[str(path)] = dict(seed=data['seed'], **summary)
    output.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    audit(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
