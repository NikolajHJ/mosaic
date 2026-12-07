"""Audit the coverage of verified order-only and closure teachers on saved draws."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from experiments.vae.compact_aromatic_targets import aromatic_targets
from latentmol.chemistry import MoleculeRejected, encode_canonical_smiles
from latentmol.experiments import write_json
from latentmol.representation import GraphSpec
from rdkit import rdBase


def audit(panel, arm, limit):
    spec = GraphSpec()
    sizes = defaultdict(Counter)
    with gzip.open(panel, "rt") as source, rdBase.BlockLogs():
        for line in islice(source, limit):
            output = json.loads(line)["outputs"][arm]
            row = sizes[(output["atoms"] - 1) // 10]
            row["draws"] += 1
            if output["smiles"] is None:
                row["invalid"] += 1
                continue
            if output["rings"] > 0:
                row["already_aromatic"] += 1
                continue
            try:
                data = encode_canonical_smiles(output["smiles"], spec)
            except MoleculeRejected:
                row["unsupported"] += 1
                continue
            options = aromatic_targets(
                data["atom_types"], data["charges"], data["bond_types"], spec
            )
            row["order"] += options.order is not None
            row["closure"] += options.closure is not None
            row["both"] += options.order is not None and options.closure is not None
            row["closure_only"] += options.closure is not None and options.order is None
    counts = sum(sizes.values(), Counter())
    return {
        "all": counts,
        "size_bins": {f"{10 * k + 1}-{10 * k + 10}": v for k, v in sizes.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", default="joint-3.45")
    parser.add_argument("--limit", type=int, default=8192)
    args = parser.parse_args()
    result = audit(args.panel, args.arm, args.limit)
    write_json(args.output, result)
    print(result["all"], flush=True)
