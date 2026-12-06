"""Audit held-out reconstruction by scaffold and report a clustered paired interval."""

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from experiments.vae.reconstruction_fit import take_cohort
from latentmol.experiments import file_sha256, write_json
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


def chemical_labels(smi):
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError("Unreadable cohort identity")
    return (
        MurckoScaffoldSmiles(mol=m),
        any(a.GetIsAromatic() for a in m.GetAtoms()),
        (any(a.GetFormalCharge() != 0 for a in m.GetAtoms())),
        any(a.GetAtomicNum() == 16 for a in m.GetAtoms()),
    )


def clustered_interval(values, seed, replicates):
    pairs = np.asarray(list(values.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, replicates, 100):
        i = rng.integers(len(pairs), size=(min(100, replicates - start), len(pairs)))
        batch = pairs[i].sum(axis=1)
        estimates.extend(100 * batch[:, 1] / batch[:, 0])
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def main(args):
    teacher = take_cohort(
        args.cohorts / "train.json", args.train_per_bin, args.train_seed, "train"
    )
    known = {chemical_labels(r["smiles"])[0] for r in teacher}
    eval_rows = {
        r["index"]: r["smiles"]
        for r in json.loads((args.cohorts / "test.json").read_text())["rows"]
    }
    seen = set()
    clusters = {
        "all": defaultdict(lambda: np.zeros(2, dtype=np.int64)),
        "large": defaultdict(lambda: np.zeros(2, dtype=np.int64)),
    }
    subgroups = defaultdict(Counter)
    with gzip.open(args.test, "rt") as source:
        for record in map(json.loads, source):
            s = record["target"]
            i = record["index"]
            if i in seen or eval_rows.get(i) != s:
                raise ValueError("Unexpected test membership")
            seen.add(i)
            scaffold, aromatic, charge, sulfur = chemical_labels(s)
            parent, better = (
                record["outputs"][k]["smiles"] == s for k in ("parent", "1.0")
            )
            n = record["target_atoms"]
            scopes = ["all"] + ["large"] * (n > 30)
            signed = int(better) - int(parent)
            for key in scopes:
                clusters[key][scaffold] += np.array([1, signed])
                groups = (
                    "acyclic"
                    if not scaffold
                    else "in_degree_training"
                    if scaffold in known
                    else "outside_degree_training",
                    "aromatic" if aromatic else "nonaromatic",
                    "charged" if charge else "neutral",
                    "sulfur" if sulfur else "without_sulfur",
                )
                for group in groups:
                    c = subgroups[key + "/" + group]
                    c["n"] += 1
                    c["parent_exact"] += int(parent)
                    c["degree_exact"] += int(better)
                    c["gained"] += int(signed > 0)
                    c["lost"] += int(signed < 0)
    if seen != set(eval_rows):
        raise ValueError("Missing selected test molecules")
    result = {
        "subgroups": subgroups,
        "n_train": len(teacher),
        "training_scaffolds": len(known),
    }
    result["scaffold_bootstrap"] = {
        k: {
            "clusters": len(v),
            "ci95_pp": clustered_interval(v, args.seed + i, args.replicates),
        }
        for i, (k, v) in enumerate(clusters.items())
    }
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "rdkit": rdBase.rdkitVersion,
            "test_sha256": file_sha256(args.test),
            "job": os.environ.get("LSB_JOBID"),
        },
    )
    write_json(args.output / "scaffolds.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-per-bin", type=int, default=2048)
    p.add_argument("--train-seed", type=int, default=26120847)
    p.add_argument("--seed", type=int, default=26121115)
    p.add_argument("--replicates", type=int, default=2000)
    main(p.parse_args())
