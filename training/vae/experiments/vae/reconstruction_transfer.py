"""Audit the frozen decoder on added PubChem holdout rows and generated graphs."""

import argparse
import gzip
import json
import os
import random
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import DEGREE_SHA256, load_control, load_degree_decoder
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_study import inspect_batch, packed, size_bin
from latentmol.datasets.bulk_view import BalancedSparseCorpus
from latentmol.evaluation.atom_order import permute_batch
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.training.generated_roundtrip import canonical_generated_parents


def pubchem_panel(config, seed, per_small_bin):
    corpus = BalancedSparseCorpus(config["data"], expected_sha256=config["data_sha256"])
    view = corpus.split("test")
    start = view.manifest["provenance"]["source_counts"]["test"]
    rng = random.Random(seed)
    rows = []
    sizes = Counter()
    for i in rng.sample(range(start, len(view)), len(view) - start):
        source, row = view._row(i)
        size = int(source.active_counts(row, row + 1)[0])
        b = size_bin(size)
        if b in ("20", "30") and sizes[b] >= per_small_bin:
            continue
        rows.append({"index": i, "atoms": size, "smiles": view.smiles[i]})
        sizes[b] += 1
    if len({x["smiles"] for x in rows}) != len(rows):
        raise ValueError("Repeated PubChem holdout identity")
    return rows, {"data_sha256": corpus.dataset_sha256, "count_by_bin": sizes}


def canonical_mean(model, graphs):
    mu, _ = model.encoder(graphs, from_canonical_cache=True)
    return mu


def shuffle_report(model, decoder, rows, seed):
    rand = torch.Generator().manual_seed(seed)
    report = Counter()
    delta_max = 0.0
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        original = packed(batch, model.spec, "cuda")
        order = torch.stack(
            [torch.randperm(model.spec.max_nodes, generator=rand) for _ in batch]
        )
        shuffled = permute_batch(original, order)
        a = canonical_mean(model, original)
        b, _ = model.encode(shuffled.to_relaxed(model.spec))
        delta = (a - b).abs()
        delta_max = max(delta_max, float(delta.max()))
        left = decoder(a).harden(model.spec)
        right = decoder(b).harden(model.spec)
        report["points"] += len(batch)
        report["codes_close"] += int(
            torch.isclose(a, b, atol=1e-6, rtol=1e-5).all(-1).sum()
        )
        report["labels_equal"] += int(
            (
                left.atoms.eq(right.atoms).flatten(1).all(-1)
                & left.charges.eq(right.charges).flatten(1).all(-1)
                & left.bonds.eq(right.bonds).flatten(1).all(-1)
            ).sum()
        )
    return {"counts": report, "max_abs_mean_difference": delta_max}


def roundtrip(path, model, decoders, args):
    rand = torch.Generator().manual_seed(args.seed + 2)
    points = torch.randn(args.prior, model.config.latent, generator=rand)
    counts = {name: Counter() for name in decoders}
    with gzip.open(path, "wt", compresslevel=1) as stream:
        for i in range(0, len(points), 16):
            z = points[i : i + 16].cuda()
            records = [{"index": j, "arms": {}} for j in range(i, i + len(z))]
            for name, decode in decoders.items():
                reference = decode(z).harden(model.spec)
                graphs, info = canonical_generated_parents(
                    reference, model.spec, include_smiles=True
                )
                counts[name]["draws"] += len(z)
                counts[name]["canonicalizable"] += info["selected"]
                for key, n in info["rejections"].items():
                    counts[name]["rejected_" + key] += n
                if graphs is None:
                    continue
                mu = canonical_mean(model, graphs)
                result = inspect_batch(decode(mu).harden(model.spec), model.spec)
                z_distance = (z[info["rows"]] - mu).norm(dim=-1).tolist()
                for row, source, after, d in zip(
                    info["rows"], info["smiles"], result, z_distance, strict=True
                ):
                    counts[name]["exact"] += int(source == after.smiles)
                    counts[name]["valid"] += int(after.smiles is not None)
                    records[row]["arms"][name] = {
                        "source": source,
                        "reconstruction": after.smiles,
                        "mean_distance": d,
                    }
            for record in records:
                print(json.dumps(record, separators=(",", ":")), file=stream)
    return counts


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single scheduler GPU required")
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(exist_ok=False)
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, "motifs", args.assets, "cuda")
    degree = load_degree_decoder(model, args.assets, "cuda")

    def parent(z):
        return tail(model.decode(z))

    decoders = {"parent": parent, "degree": degree}
    rows, receipt = pubchem_panel(
        json.loads(args.config.read_text()), args.seed, args.per_bin
    )

    def predict(batch, _):
        mu = canonical_mean(model, packed(batch, model.spec, "cuda"))
        return {key: decoder(mu) for key, decoder in decoders.items()}

    write_json(
        args.output / "inputs.json",
        receipt
        | {
            "degree": DEGREE_SHA256,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "job": os.environ["LSB_JOBID"],
            "seed": args.seed,
            "config_sha256": file_sha256(args.config),
        },
    )
    write_json(args.output / "pubchem_rows.json", rows)
    out = matched_panel(args.output / "pubchem.jsonl.gz", rows, model.spec, predict)
    write_json(args.output / "pubchem.json", out)
    shuffle_rows = [r for r in rows if r["atoms"] > 30][:256]
    write_json(
        args.output / "ordering.json",
        shuffle_report(model, degree, shuffle_rows, args.seed + 1),
    )
    write_json(
        args.output / "roundtrip.json",
        roundtrip(args.output / "roundtrip.jsonl.gz", model, decoders, args),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=26121800)
    p.add_argument("--per-bin", type=int, default=2000)
    p.add_argument("--prior", type=int, default=4096)
    main(p.parse_args())
