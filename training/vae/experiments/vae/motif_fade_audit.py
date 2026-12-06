"""Decompose the saved paired prior draws into gains, losses and valid replacements."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


AMIDE = Chem.MolFromSmarts("[CX3](=[OX1])-[NX3,NX4+]")


@lru_cache(maxsize=100000)
def labels(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return (mol is not None, bool(mol and rdMolDescriptors.CalcNumAromaticRings(mol)),
            bool(mol and mol.HasSubstructMatch(AMIDE)))


def transitions(old, new):
    for field in ("seed", "validation_rows", "targets"):
        if old[field] != new[field]:
            raise ValueError(f"Different paired panels: {field}")
    counts = {}
    with rdBase.BlockLogs():
        for decode in ("categorical", "argmax"):
            by_motif = {"aromatic": Counter(), "amide": Counter()}
            for a, b in zip(old[decode], new[decode], strict=True):
                before, after = labels(a), labels(b)
                for idx, dest in enumerate(by_motif.values(), 1):
                    if before[idx] and after[idx]:
                        dest["retained"] += 1
                    elif before[idx]:
                        dest["lost_to_valid_without_motif" if after[0] else "lost_to_invalid"] += 1
                    elif after[idx]:
                        dest["gained_from_valid_without_motif" if before[0] else "gained_from_invalid"] += 1
            counts[decode] = by_motif
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    offsets = (0, 512, 1000, 2000)
    data = {n: json.loads((args.directory / f"draws-{n}.json").read_bytes()) for n in offsets}
    pairs = [(0, 512), (512, 1000), (1000, 2000), (512, 2000)]
    result = {f"{a}-{b}": transitions(data[a], data[b]) for a, b in pairs}
    args.output.write_text(json.dumps(result, indent=2))
