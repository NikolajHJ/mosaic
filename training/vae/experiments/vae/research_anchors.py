"""Separate posterior-neighborhood test, with full parent-catalogue identity checks."""

import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.research_panel import (
    BalancedSparseCorpus,
    collate_graphs,
    entry,
    evaluate,
    file_sha256,
    models,
    write_json,
)
from experiments.vae.research_sequence import assemble
from experiments.vae.research_sequence import extra as seq_args
from rdkit import rdBase


def match_catalogue(directory, provenance, query):
    """Read verified gzip shards once. Exact canonical-string matches only."""
    manifest = directory / "manifest.json"
    if file_sha256(manifest) != provenance["canonical_manifest_sha256"]:
        raise ValueError("Wrong parent catalogue")
    data = json.loads(manifest.read_bytes())
    known = set()
    seen = 0
    for name, record in data["files"].items():
        path = directory / name
        buf = path.read_bytes()
        if hashlib.sha256(buf).hexdigest() != record["sha256"]:
            raise ValueError("Unexpected catalogue shard")
        for row in gzip.decompress(buf).splitlines():
            smi = row.partition(b"\t")[0]
            if smi in query:
                known.add(smi)
            seen += 1
    if seen != data["counts"]["total"]:
        raise ValueError("Incomplete catalogue")
    return known, {
        "rows": seen,
        "sha256": data["dataset_sha256"],
        "rdkit": data["rdkit_version"],
        "evaluation_rdkit": rdBase.rdkitVersion,
    }


def novel(path, known, anchors=None):
    bins = {}
    with gzip.open(path, "rt") as f:
        for ix, line in enumerate(f):
            for key, row in json.loads(line)["outputs"].items():
                r = bins.setdefault(key, Counter())
                r["attempts"] += 1
                smi = row["smiles"]
                if smi is None:
                    continue
                r["valid"] += 1
                if not row["readable"]:
                    continue
                r["readable"] += 1
                if anchors is not None:
                    r["same_anchor"] += int(smi == anchors[ix])
                if smi.encode() in known:
                    r["known"] += 1
                    continue
                r["absent"] += 1
                r["absent_aromatic"] += int(row["rings"] > 0)
                r["absent_amide"] += int(row["amide"])
                unflagged = not (row["triangle"] or row["large_ring"])
                r["absent_unflagged"] += int(unflagged)
                r["absent_unflagged_aromatic"] += int(unflagged and row["rings"] > 0)
    return bins


@torch.no_grad()
def main(args, cfg):
    model, head = models(cfg)
    tail = assemble(args, model, head)
    data = BalancedSparseCorpus(cfg["data"], expected_sha256=cfg["data_sha256"]).split(
        "train"
    )
    gen = random.Random(args.seed + 1)
    rows = []
    anchors = []
    codes = []
    items = []
    for i in gen.sample(range(len(data)), args.count * 12):
        graph = data[i]
        if not 18 <= int((graph["atoms"] != 0).sum()) <= 27:
            continue
        rows.append(i)
        anchors.append(data.smiles[i])
        items.append(graph)
        if len(items) == 16 or len(rows) == args.count:
            codes.append(
                model.encoder(
                    collate_graphs(items).to("cuda"), from_canonical_cache=True
                )
            )
            items = []
        if len(rows) == args.count:
            break
    if len(rows) != args.count:
        raise ValueError("Insufficient training anchors")
    mu, lv = [torch.cat(a) for a in zip(*codes)]
    write_json(args.output / "anchors.json", {"training_rows": rows, "smiles": anchors})
    start = 0

    def outputs(z, raw):
        nonlocal start
        ix = slice(start, start + len(z))
        start += len(z)
        yield "gaussian", tail(raw)
        yield "posterior", tail(model.decode(mu[ix] + (0.5 * lv[ix]).exp() * z))
        for s in (0.0, 0.25, 0.5, 0.75):
            yield str(s), tail(model.decode((1 - s * s) ** 0.5 * mu[ix] + s * z))

    evaluate(cfg, model, outputs, args.output, args.count, args.seed, "prior")
    files = [args.output / "prior.jsonl.gz", *args.include]
    query = {s.encode() for s in anchors}
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                query.update(
                    row["smiles"].encode()
                    for row in json.loads(line)["outputs"].values()
                    if row["smiles"]
                )
    known, meta = match_catalogue(args.catalogue, data.manifest["provenance"], query)
    assert all(s.encode() in known for s in anchors)
    summary = {
        p.parent.name: novel(p, known, anchors if i == 0 else None)
        for i, p in enumerate(files)
    }
    write_json(args.output / "novelty.json", {"catalogue": meta, "panels": summary})


def extra(p):
    seq_args(p)
    p.add_argument("--catalogue", type=Path, required=True)
    p.add_argument("--include", type=Path, nargs="*", default=[])


if __name__ == "__main__":
    entry(main, extra)
