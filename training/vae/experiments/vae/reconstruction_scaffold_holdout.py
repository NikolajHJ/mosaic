"""Select PubChem test graphs with scaffolds absent from this study's fitting set."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.vae.reconstruction_study import size_bin
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import file_sha256, write_json
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


def scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def make_panel(args):
    config = json.loads(args.config.read_text())
    corpus = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"])
    view = corpus.split("test")
    provenance = view.manifest["provenance"]
    if provenance["added_holdout_source"] != "pubchem":
        raise ValueError("Expected the appended PubChem test partition")
    start = provenance["source_counts"]["test"]
    if len(view) - start != provenance["added_holdouts_per_split"]:
        raise ValueError("Unexpected appended test partition size")

    seen = set()
    identities = set()
    for split in ("train", "val", "test"):
        part = json.loads((args.cohorts / f"{split}.json").read_text())
        if part["data_sha256"] != corpus.dataset_sha256 or part["source"] != split:
            raise ValueError(
                f"Cohort {split} belongs to a different dataset or source split"
            )
        for row in part["rows"]:
            s = row["smiles"]
            identities.add(s)
            if split != "test":
                seen.add(scaffold(s))

    rng = random.Random(args.seed)
    counts = Counter(dict.fromkeys(args.bins, 0))
    scaffold_counts = Counter()
    scan = Counter()
    rows = []
    for i in rng.sample(range(start, len(view)), len(view) - start):
        data, index = view._row(i)
        size = int(data.active_counts(index, index + 1)[0])
        group = size_bin(size)
        if group not in counts or counts[group] >= args.per_bin:
            continue
        scan[group] += 1
        s = view.smiles[i]
        if s in identities:
            continue
        key = scaffold(s)
        if not key or key in seen or scaffold_counts[group, key] >= args.per_scaffold:
            continue
        identities.add(s)
        counts[group] += 1
        scaffold_counts[group, key] += 1
        rows.append({"index": i, "atoms": size, "smiles": s, "scaffold": key})
        if all(n >= args.per_bin for n in counts.values()):
            break
    if min(counts.values()) == 0:
        raise RuntimeError(f"No usable novel-scaffold rows in a required bin: {counts}")
    return {
        "source": "test",
        "partition": "appended PubChem",
        "seed": args.seed,
        "data_sha256": corpus.dataset_sha256,
        "counts": counts,
        "scanned": scan,
        "requested_per_bin": args.per_bin,
        "requested_bins": args.bins,
        "cap_per_scaffold_per_bin": args.per_scaffold,
        "prior_cohorts": {
            s: file_sha256(args.cohorts / f"{s}.json") for s in ("train", "val", "test")
        },
        "unique_scaffolds": len({r["scaffold"] for r in rows}),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cohorts", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=26122983)
    p.add_argument("--per-bin", type=int, default=1024)
    p.add_argument(
        "--bins",
        nargs="+",
        choices=("20", "30", "40", "50"),
        default=["20", "30", "40", "50"],
    )
    p.add_argument("--per-scaffold", type=int, default=4)
    args = p.parse_args()
    with rdBase.BlockLogs():
        panel = make_panel(args)
    write_json(args.output, panel)
    print(panel["counts"], panel["unique_scaffolds"], flush=True)
