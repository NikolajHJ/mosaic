"""Freeze fresh reconstruction cohorts before fitting any candidate."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.vae.reconstruction_cohorts import collect
from experiments.vae.reconstruction_study import read_rows, size_bin
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import file_sha256, write_json


def excluded_rows(earlier, previous):
    indices = set()
    smiles = set()
    for row in read_rows(earlier):
        indices.add(row["index"])
        smiles.add(row.get("target", row.get("smiles")))
    for row in json.loads(previous.read_text())["rows"]:
        indices.add(row["index"])
        smiles.add(row["smiles"])
    return indices, smiles


def fresh_test(corpus, excluded, used, seed, quotas):
    view = corpus.split("test")
    stop = view.manifest["provenance"]["source_counts"]["test"]
    rng = random.Random(seed)
    remaining = dict(zip(("20", "30", "40", "50"), quotas, strict=True))
    rows = []
    counts = Counter()
    for i in rng.sample(range(stop), stop):
        if i in excluded:
            continue
        data, index = view._row(i)
        size = int(data.active_counts(index, index + 1)[0])
        group = size_bin(size)
        if remaining.get(group, 0) <= 0:
            continue
        smiles = view.smiles[i]
        if smiles in used:
            continue
        rows.append({"index": i, "atoms": size, "smiles": smiles})
        used.add(smiles)
        remaining[group] -= 1
        counts[group] += 1
        if not any(remaining.values()):
            break
    if any(n == 0 for n in (counts[s] for s in remaining)):
        raise ValueError(f"No unused targets left for a required size bin: {counts}")
    return {
        "source": "test",
        "seed": seed,
        "data_sha256": corpus.dataset_sha256,
        "counts": dict(counts),
        "requested": quotas,
        "rows": rows,
    }


def main(args):
    config = json.loads(args.config.read_text())
    corpus = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"])
    exclude, previous_smiles = excluded_rows(args.earlier_test, args.previous_test)
    train = collect(corpus, "train", args.train, args.seed, set())
    val = collect(corpus, "val", args.val, args.seed + 1, set())
    train_keys = {r["smiles"] for r in train["rows"]}
    val_keys = {r["smiles"] for r in val["rows"]}
    if train_keys & val_keys or (train_keys | val_keys) & previous_smiles:
        raise ValueError("Selected source splits share canonical molecules")
    test = fresh_test(
        corpus,
        exclude,
        train_keys | val_keys | previous_smiles,
        args.seed + 2,
        args.test,
    )
    test["previous_test_sha256"] = file_sha256(args.previous_test)
    test["earlier_test_sha256"] = file_sha256(args.earlier_test)
    args.output.mkdir(exist_ok=False)
    for key, cohort in (("train", train), ("val", val), ("test", test)):
        write_json(args.output / (key + ".json"), cohort)
        print(key, len(cohort["rows"]), cohort["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "earlier-test", "previous-test", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=26122731)
    p.add_argument("--train", nargs=4, type=int, default=[8192, 8192, 16384, 16384])
    p.add_argument("--val", nargs=4, type=int, default=[1024, 1024, 1024, 1024])
    p.add_argument("--test", nargs=4, type=int, default=[2048, 2048, 2048, 2048])
    main(p.parse_args())
