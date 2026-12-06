"""Audit saved SMILES against actual test targets, standardizing by exact heavy-atom count.

No model fitting, redraws or chemistry repairs. Intended for a short LSF CPU job.
"""

import argparse
import gzip
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from latentmol.guidance.motif_completion import AMIDE
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors as d
from rdkit.Contrib.SA_Score import sascorer

LABELS = (
    "aromatic",
    "amide",
    "cyclic_urea",
    "triangle",
    "large_ring",
    "spiro",
    "bridgehead",
    "sulfur",
    "rings",
    "sa_score",
    "sa_at_most_4",
)
UREA = Chem.MolFromSmarts("[#7;R]@[#6;R](=[#8])@[#7;R]")


@lru_cache(32)
def describe(s):
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    rings = list(map(len, m.GetRingInfo().AtomRings()))
    sa = sascorer.calculateScore(m)
    return m.GetNumHeavyAtoms(), (
        bool(d.CalcNumAromaticRings(m)),
        m.HasSubstructMatch(AMIDE),
        m.HasSubstructMatch(UREA),
        3 in rings,
        any(x >= 9 for x in rings),
        bool(d.CalcNumSpiroAtoms(m)),
        bool(d.CalcNumBridgeheadAtoms(m)),
        any(a.GetAtomicNum() == 16 for a in m.GetAtoms()),
        len(rings),
        sa,
        sa <= 4,
    )


def collect(panel, selection=None, limit=50000):
    groups = defaultdict(lambda: defaultdict(list))
    n = 0
    with gzip.open(panel, "rt") as f:
        for line in f:
            if n == limit:
                break
            n += 1
            row = json.loads(line)
            todo = (
                {"target": row["target"]}
                if selection is None
                else {k: row["outputs"][k]["smiles"] for k in selection}
            )
            for name, smi in todo.items():
                if smi is None:
                    continue
                pair = describe(smi)
                if pair is None:
                    continue
                size, features = pair
                groups[name][size].append(features)
    return groups, n


def standardize(real, generated):
    """Retain common sizes; weight both means by the observed generated count."""
    shared = sorted(set(real) & set(generated))
    if not shared:
        raise ValueError("No size overlap")
    weights = [len(generated[h]) for h in shared]
    data = {
        "common_sizes": shared,
        "real_rows": [len(real[h]) for h in shared],
        "generated_rows": weights,
        "readable": sum(map(len, generated.values())),
        "matched": sum(weights),
    }
    for label, rows in (("real", real), ("generated", generated)):
        means = [np.mean(rows[k], axis=0) for k in shared]
        values = np.average(means, axis=0, weights=weights)
        data[label] = dict(zip(LABELS, values.tolist(), strict=True))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--panel",
        action="append",
        nargs="+",
        required=True,
        help="Saved prior file followed by the arm names. Repeat for other files.",
    )
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--catalogue", type=Path)
    p.add_argument("--manifest", type=Path, help="Balanced training corpus manifest")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    cfg = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "job": os.environ.get("LSB_JOBID"),
        "rdkit": rdBase.rdkitVersion,
    }
    (args.output / "inputs.json").write_text(json.dumps(cfg, indent=2))
    reference, total = collect(args.reference)
    real = reference["target"]
    out = {
        "reference_total": total,
        "reference_readable": sum(map(len, real.values())),
        "arms": {},
    }
    for path, *names in args.panel:
        if not names:
            raise ValueError("Specify arm names")
        groups, n = collect(path, names, args.count)
        for arm in names:
            key = f"{Path(path).parent.name}/{arm}"
            out["arms"][key] = dict(attempted=n, **standardize(real, groups[arm]))
    (args.output / "shape.json").write_text(json.dumps(out, indent=2))
    if args.catalogue:
        from experiments.vae.research_anchors import match_catalogue, novel
        from experiments.vae.research_report import records

        # Catalogue coverage uses ALL rows and arms, even with a smaller
        # --count for descriptor computation. Check the reference as a
        # positive control for both the identity scheme and the source.
        controls = {r["target"].encode() for r in records(args.reference)}
        query = controls.copy()
        files = [Path(panel[0]) for panel in args.panel]
        for path in files:
            for r in records(path):
                query.update(
                    v["smiles"].encode() for v in r["outputs"].values() if v["smiles"]
                )
        provenance = json.loads(args.manifest.read_text())["provenance"]
        known, meta = match_catalogue(args.catalogue, provenance, query)
        if not controls.issubset(known):
            raise ValueError("Missing positive controls in catalogue")
        result = {
            "metainfo": meta,
            "positive_controls": len(controls),
            "counts": {p.parent.name: novel(p, known) for p in files},
        }
        (args.output / "novelty.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
