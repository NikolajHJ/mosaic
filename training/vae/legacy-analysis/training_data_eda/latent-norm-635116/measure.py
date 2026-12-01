"""Measure posterior-mean L2 norms on the saved 5,000 held-out graphs."""

import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch

from latentmol.evaluation.evaluate import load_model
from latentmol.representation import GraphSpec, HardGraphBatch


ROOT = Path(__file__).resolve().parent
SHA256 = "e4154a92fca73f8bd9538b1926c22e3b986e77bfd9a8baec97aa0b2d7377e5b1"
HEADER = struct.Struct("<BH")


def to_batch(entries, spec):
    atoms = np.zeros((len(entries), spec.max_nodes), dtype=np.int64)
    charges = np.full_like(atoms, spec.formal_charges.index(0))
    bonds = np.zeros((len(entries), spec.max_nodes, spec.max_nodes), dtype=np.int64)
    sizes = []
    for slot, (_, encoded) in enumerate(entries):
        record = base64.b64decode(encoded, validate=True)
        size, edge_count = HEADER.unpack_from(record)
        sizes.append(size)
        offset = HEADER.size
        assert len(record) == offset + 2 * size + 3 * edge_count
        atoms[slot, :size] = np.frombuffer(record[offset: offset + size], dtype=np.uint8)
        charges[slot, :size] = np.frombuffer(record[offset + size: offset + 2 * size], dtype=np.uint8)
        left, right, labels = np.frombuffer(record[offset + 2 * size:], dtype=np.uint8).reshape(-1, 3).T
        bonds[slot, left, right] = bonds[slot, right, left] = labels
    batch = HardGraphBatch(*(torch.from_numpy(x) for x in (atoms, charges, bonds)))
    return batch, sizes


def main():
    torch.set_num_threads(6)
    panel = json.loads((ROOT / "panel.json").read_text(encoding="utf-8-sig"))
    spec = GraphSpec.from_dict(panel["spec"])
    checkpoint = ROOT / "checkpoint-000635116.pt"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Checkpoint differs from the durable HPC receipt.")
    model, state = load_model(checkpoint, "cpu", expected_spec=spec)
    assert model.config.encoder_pooling == "canonical"
    records = panel["records"]
    assert len(records) == len({row for row, _ in records}) == 5000
    rows = []
    total_posterior_sq = 0.
    with torch.inference_mode():
        for start in range(0, len(records), 32):
            entries = records[start: start + 32]
            batch, sizes = to_batch(entries, spec)
            mu, logvar = model.encoder(batch, from_canonical_cache=True)
            assert mu.shape == (len(entries), model.config.latent)
            if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
                raise ValueError("Nonfinite posterior parameters")
            norms = mu.double().norm(dim=1).tolist()
            total_posterior_sq += sum(v*v for v in norms) + float(logvar.double().exp().sum())
            rows.extend((row, size, norm) for (row, _), size, norm in zip(entries, sizes, norms, strict=True))
    arr = np.asarray(rows)
    values = arr[:, 2]
    d = model.config.latent
    bins = {}
    for lo, hi in ((1, 15), (16, 25), (26, 35), (36, 50)):
        selected = values[(arr[:, 1] >= lo) & (arr[:, 1] <= hi)]
        if selected.size:
            bins[f"{lo}-{hi}"] = dict(n=len(selected), mean=float(selected.mean()))
    summary = dict(
        checkpoint_sha256=SHA256, update=635116, panel="60M training view held-out validation split",
        dataset_sha256=panel["dataset_sha256"], split=panel["split"], seed=panel["seed"],
        population=panel["population"], sampling=panel["sampling"], samples=len(values),
        metric="Euclidean norm of the encoder posterior mean", latent_dim=d,
        mean=float(values.mean()), std=float(values.std(ddof=1)),
        quantiles={str(q): float(np.quantile(values, q)) for q in (.0, .05, .25, .5, .75, .95, 1.)},
        by_heavy_atom_count=bins,
        gaussian_prior_expected_norm=math.sqrt(2)*math.exp(math.lgamma((d+1)/2)-math.lgamma(d/2)),
        posterior_draw_rms_norm=math.sqrt(total_posterior_sq / len(values)),
        checkpoint_parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__,
    )
    with (ROOT / "norms.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("validation_row", "heavy_atoms", "posterior_mean_l2_norm"))
        writer.writerows(rows)
    with (ROOT / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
