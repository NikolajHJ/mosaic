"""Export small, size-stratified cohorts from the digest-bound sparse corpus."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.vae.reconstruction_study import read_rows, size_bin
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import file_sha256, write_json

BINS = ("20", "30", "40", "50")


def collect(corpus, split, limit, seed, excluded):
    view = corpus.split(split)
    rng = random.Random(seed)
    n = len(view)
    if split != "train":
        n = view.manifest["provenance"]["source_counts"][split]
    # The source split has diverse larger graphs. The view's added PubChem
    # holdouts have few above 30 heavy atoms.
    indexes = rng.sample(range(n), min(800_000 if split == "train" else n, n))
    quotas = dict(zip(BINS, limit, strict=True))
    counts = Counter()
    rows = []
    for i in indexes:
        if i in excluded:
            continue
        source, row = view._row(i)
        size = int(source.active_counts(row, row + 1)[0])
        k = size_bin(size)
        if k not in quotas or counts[k] >= quotas[k]:
            continue
        rows.append({"index": i, "atoms": size, "smiles": view.smiles[i]})
        counts[k] += 1
        if sum(counts.values()) == sum(limit):
            break
    if counts != quotas:
        raise ValueError(f"{split} has only {counts}, wanted {quotas}")
    if len({x["smiles"] for x in rows}) != sum(limit):
        raise ValueError(f"Duplicate canonical identities in {split}")
    return {
        "source": split,
        "seed": seed,
        "counts": dict(counts),
        "rows": rows,
        "data_sha256": corpus.dataset_sha256,
    }


def prepare(args):
    cfg = json.loads(args.config.read_text())
    corpus = BalancedSparseCorpus(cfg["data"], expected_sha256=cfg["data_sha256"])
    excluded = {r["index"] for r in read_rows(args.exclude_test)}
    args.output.mkdir(exist_ok=False)
    seen = set()
    for part, limit, delta in (
        ("train", args.train, 0),
        ("val", args.val, 1),
        ("test", args.test, 2),
    ):
        panel = collect(
            corpus,
            part,
            limit,
            args.seed + delta,
            excluded if part == "test" else set(),
        )
        if part == "test":
            panel["excluded_test_sha256"] = file_sha256(args.exclude_test)
        keys = {x["smiles"] for x in panel["rows"]}
        if seen & keys:
            raise ValueError("Selected corpus splits share canonical molecules")
        seen.update(keys)
        write_json(args.output / (part + ".json"), panel)
        print(part, len(keys), panel["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--exclude-test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26120711)
    p.add_argument("--train", type=int, nargs=4, default=[4096, 4096, 8192, 8192])
    p.add_argument("--val", type=int, nargs=4, default=[1024, 1024, 1024, 1024])
    p.add_argument("--test", type=int, nargs=4, default=[1600, 4000, 4000, 1600])
    prepare(p.parse_args())
