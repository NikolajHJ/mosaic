"""Attribute saved reconstruction misses and measure target motif recall."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from experiments.vae.reconstruction_continuation import GROUPS
from experiments.vae.reconstruction_study import size_bin
from experiments.vae.research_panel import paired_diff
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.motif_completion import AMIDE
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcNumAromaticRings


@lru_cache(maxsize=16384)
def motifs(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "aromatic": CalcNumAromaticRings(mol),
        "amide": mol.HasSubstructMatch(AMIDE),
        **{name: mol.HasSubstructMatch(query) for name, query in GROUPS.items()},
    }


def analyze(panel):
    details = defaultdict(Counter)
    chemistry = defaultdict(lambda: defaultdict(Counter))
    paired_exact = defaultdict(lambda: defaultdict(list))
    with rdBase.BlockLogs(), gzip.open(panel, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            target = row["target"]
            expected = motifs(target)
            if expected is None:
                raise ValueError(
                    f"Reconstruction panel has unreadable target at {row['index']}"
                )
            key = size_bin(row["target_atoms"])
            for name, result in row["outputs"].items():
                summary = details[key, name]
                actual = result["smiles"]
                exact = actual == target
                summary["attempts"] += 1
                summary["exact"] += exact
                summary["valid"] += actual is not None
                if actual is None:
                    reason = result.get("reason") or "unknown"
                    # Strip atom indices, values, and category IDs from RDKit messages.
                    reason = reason.split("#", 1)[0].split(":", 1)[0].strip()
                    summary[f"invalid: {reason}"] += 1
                elif not exact:
                    summary["valid but different"] += 1
                elif motifs(actual) is None:
                    summary["exact but unreadable"] += 1
                observed = motifs(actual)
                for motif, count in expected.items():
                    attachment = chemistry[key, name][motif]
                    attachment["target_with_motif"] += bool(count)
                    present = observed is not None and bool(observed[motif])
                    attachment["retained"] += bool(count) and present
                    attachment["extra"] += not count and present
                    attachment["missed"] += bool(count) and not present
                    if motif == "aromatic":
                        attachment["target_rings"] += count
                        attachment["output_rings"] += observed[motif] if observed else 0
                for group in (key, "all"):
                    paired_exact[group][name].append(exact)
    return {
        "sha256": file_sha256(panel),
        "breakdown": {
            f"{size}/{name}": counts for (size, name), counts in details.items()
        },
        "motif_retention": {
            f"{size}/{name}": stats for (size, name), stats in chemistry.items()
        },
        "vs_parent": {
            size: {
                name: paired_diff(counts["parent"], seq)
                for name, seq in counts.items()
                if name != "parent"
            }
            for size, counts in paired_exact.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write_json(args.output, analyze(args.panel))
