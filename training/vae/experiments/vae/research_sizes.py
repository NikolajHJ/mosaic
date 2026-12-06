"""Stratify saved reconstruction outputs by the true input size, never predicted size."""

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase


def summarize(path):
    bins = defaultdict(lambda: defaultdict(Counter))
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            with rdBase.BlockLogs():
                m = Chem.MolFromSmiles(row["target"])
            if m is None:
                raise ValueError("Unreadable held-out target")
            n = m.GetNumHeavyAtoms()
            group = str(((n - 1) // 10 + 1) * 10)
            for key, r in row["outputs"].items():
                c = bins[group][key]
                c["total"] += 1
                c["exact"] += int(r["smiles"] == row["target"])
                c["valid"] += int(r["smiles"] is not None)
                c["under"] += int(r["atoms"] < n)
                c["over"] += int(r["atoms"] > n)
                if r["atoms"] == n and r["smiles"] != row["target"]:
                    c["size_ok_" + str(r.get("reason") or "valid_other")] += 1
    return bins


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    (args.output / "inputs.json").write_text(
        json.dumps({"job": os.environ["LSB_JOBID"], "rdkit": rdBase.rdkitVersion})
    )
    out = {p.parent.name: summarize(p) for p in args.panels}
    (args.output / "sizes.json").write_text(json.dumps(out, indent=2))
