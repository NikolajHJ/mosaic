"""Identify exact one-bond amide losses on paired, chemically valid prior draws."""

from collections import Counter
import json
from pathlib import Path
import sys

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from experiments.vae.motif_fade_audit import AMIDE, labels


def skeleton(mol):
    """Canonical heavy-atom graph retaining element and charge but erasing all bond orders."""
    graph = Chem.RWMol()
    for atom in mol.GetAtoms():
        node = Chem.Atom(atom.GetAtomicNum())
        node.SetFormalCharge(atom.GetFormalCharge())
        node.SetNoImplicit(True)
        graph.AddAtom(node)
    for edge in mol.GetBonds():
        graph.AddBond(edge.GetBeginAtomIdx(), edge.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return Chem.MolToSmiles(graph, isomericSmiles=False)


def carbonyl_reduction(before, after):
    """Change one amide C=O to C–O and require the entire sanitized molecule to match."""
    after_key = Chem.MolToSmiles(after, isomericSmiles=False)
    for carbon, oxygen, _ in before.GetSubstructMatches(AMIDE):
        trial = Chem.RWMol(before)
        trial.GetBondBetweenAtoms(carbon, oxygen).SetBondType(Chem.BondType.SINGLE)
        if (Chem.SanitizeMol(trial, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE
                and Chem.MolToSmiles(trial, isomericSmiles=False) == after_key):
            return True
    return False


def classify(old, new):
    stats = Counter()
    with rdBase.BlockLogs():
        for a, b in zip(old, new, strict=True):
            if not a or not b:
                continue
            left, right = labels(a), labels(b)
            if not left[0] or not right[0] or not (left[1] and not right[1] or left[2] and not right[2]):
                continue
            before, after = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
            same = skeleton(before) == skeleton(after)
            for key, idx in (("aromatic", 1), ("amide", 2)):
                if left[idx] and not right[idx]:
                    stats[key + "_lost_to_valid"] += 1
                    stats[key + "_same_heavy_atom_skeleton"] += int(same)
            if left[2] and not right[2]:
                stats["amide_exact_single_carbonyl_reduction"] += int(same and carbonyl_reduction(before, after))
                stats["amide_product_any_carbonyl"] += int(after.HasSubstructMatch(CARBONYL))
            if left[1] and not right[1]:
                stats["aromatic_product_still_cyclic"] += int(rdMolDescriptors.CalcNumRings(after) > 0)
    return dict(stats)


CARBONYL = Chem.MolFromSmarts("[C]=[O]")

if __name__ == "__main__":
    directory = Path(sys.argv[1])
    a, b = (json.loads((directory / f"draws-{n}.json").read_bytes()) for n in (512, 2000))
    if any(a[k] != b[k] for k in ("seed", "targets", "validation_rows")):
        raise ValueError("Mismatched panel")
    result = {k: classify(a[k], b[k]) for k in ("argmax", "categorical")}
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
