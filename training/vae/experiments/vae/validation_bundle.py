"""Pack just the two line-bond reconstruction panels for portable evaluation."""

import argparse
import gzip
import io
import random
from pathlib import Path

import torch
from experiments.vae.line_bond_study import FRESH, SCREEN
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.experiments import file_sha256

DATASET = "64247d04ec1f94d00320bb1e5a0d9c5540419eb37830050d3100775bf4385e18"


def selected(manifest):
    p = manifest["provenance"]
    start = p["source_counts"]["val"]
    population = range(start, start + p["added_holdouts_per_split"])
    return sorted({r for seed in (SCREEN, FRESH) for r in random.Random(seed).sample(population, 2048)})


def pack(val, path):
    if val.split != "val" or val.manifest["dataset_sha256"] != DATASET:
        raise ValueError("Expected pinned validation split")
    p = val.manifest["provenance"]
    manifest = {
        "dataset_sha256": DATASET,
        "spec_fingerprint": val.spec.fingerprint(),
        "provenance": {
            "source_counts": {"val": p["source_counts"]["val"]},
            "added_holdout_source": p["added_holdout_source"],
            "added_holdouts_per_split": p["added_holdouts_per_split"],
        },
    }
    indices = selected(manifest)
    rows = [val[r] for r in indices]
    labels = {k: torch.stack([row[k] for row in rows]).to(torch.uint8) for k in ("atoms", "charges", "bonds")}
    payload = {
        "manifest": manifest,
        "labels": labels,
        "indices": indices,
        "smiles": [val.smiles[r] for r in indices],
    }
    stream = io.BytesIO()
    torch.save(payload, stream)
    with path.open("xb") as f:
        data = stream.getvalue()
        f.write(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    print(file_sha256(path), path, len(indices), "validation rows")


class ValidationBundle:
    """Keep original row numbers so OccupancyMonitor reproduces both samples."""

    split = "val"

    def __init__(self, path, spec):
        if path.suffix == ".gz":
            path = io.BytesIO(gzip.decompress(path.read_bytes()))
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.manifest = m = data["manifest"]
        if m["dataset_sha256"] != DATASET or m["spec_fingerprint"] != spec.fingerprint():
            raise ValueError("Wrong validation dataset or graph schema")
        indices = selected(m)
        if indices != data["indices"]:
            raise ValueError("Wrong reconstruction panel rows")
        self.index = {r: i for i, r in enumerate(indices)}
        self.smiles = dict(zip(indices, data["smiles"], strict=True))
        self.labels = data["labels"]
        n = spec.max_nodes
        for key, shape in (("atoms", (n,)), ("charges", (n,)), ("bonds", (n, n))):
            tensor = self.labels[key]
            if tensor.dtype != torch.uint8 or tensor.shape != (len(indices), *shape):
                raise ValueError("Invalid validation tensor " + key)

    def __len__(self):
        p = self.manifest["provenance"]
        return p["source_counts"]["val"] + p["added_holdouts_per_split"]

    def __getitem__(self, row):
        return {k: t[self.index[row]].long() for k, t in self.labels.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(BalancedSparseCorpus(args.data, expected_sha256=DATASET).split("val"), args.output)
