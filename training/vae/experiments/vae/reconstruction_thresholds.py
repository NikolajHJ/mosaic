"""Audit one presence threshold, size dependence and the per-molecule ceiling."""

import argparse
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.portable import load_control
from experiments.vae.reconstruction_fit import features, take_cohort
from experiments.vae.reconstruction_study import packed, size_bin
from experiments.vae.research_panel import score, summarize
from latentmol.experiments import file_sha256, write_json
from latentmol.models.confirmed_tail import load_refinement
from latentmol.representation import DecoderOutput
from latentmol.training.losses import LossConfig
from latentmol.training.matching import align_targets


def shift(logits, value):
    b = logits.symmetric_bond_logits
    return DecoderOutput(
        logits.atoms,
        logits.charges,
        torch.cat((b[..., :1] + value, b[..., 1:]), dim=-1),
    )


def thresholds(raw, hard, aligned):
    """Gold interval for a constant additive increment to NO_BOND per molecule.

    Exact sufficient conditions in the chosen alignment require atom and charge
    labels and the best bonded class at every true pair to agree with target.
    The score interval is closed at its extra-edge bound (ties go to NONE).
    The true-edge bound is open.
    """
    live = aligned.atoms.ne(0)
    mask = (live[:, :, None] & live[:, None, :]).triu(1)
    bond_logits = raw.symmetric_bond_logits
    best, labels = bond_logits[..., 1:].max(-1)
    margin = best - bond_logits[..., 0]
    nodes = (hard.atoms == aligned.atoms).all(1) & (
        (hard.charges == aligned.charges) | ~live
    ).all(1)
    wanted = mask & aligned.bonds.ne(0)
    ok_order = (~wanted | (labels + 1 == aligned.bonds)).flatten(1).all(1)
    lo = margin.masked_fill(~(mask & ~wanted), -torch.inf).flatten(1).amax(1)
    hi = margin.masked_fill(~wanted, torch.inf).flatten(1).amin(1)
    return nodes, ok_order, lo, hi


@torch.no_grad()
def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
        "selected_cuda_visible_devices"
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Single GPU required")
    torch.set_float32_matmul_precision("highest")
    model = load_control(args.assets / "checkpoint.pt", "cuda")
    tail = load_refinement(model.spec, args.head, args.assets, "cuda")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "job": os.environ["LSB_JOBID"],
            "gpu": torch.cuda.get_device_name(),
            "val_sha256": file_sha256(args.cohorts / "val.json"),
        },
    )
    val = take_cohort(args.cohorts / "val.json", args.per_bin, args.seed, "val")
    prior = torch.randn(
        args.prior,
        model.config.latent,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    scope = {}
    for part in ("val", "prior"):
        path = args.output / (part + ".jsonl.gz")
        rows = (
            val
            if part == "val"
            else [
                {"index": k, "smiles": None, "atoms": None} for k in range(len(prior))
            ]
        )
        with gzip.open(path, "wt", compresslevel=1) as stream:
            for i in range(0, len(rows), 16):
                batch = rows[i : i + 16]
                if part == "val":
                    g = packed(batch, model.spec, "cuda")
                    _, mu, _ = features(model, g)
                else:
                    mu = prior[i : i + 16].cuda()
                raw = tail(model.decode(mu))
                rec = [
                    {
                        "index": x["index"],
                        "target": x["smiles"],
                        "target_atoms": x["atoms"],
                        "outputs": {},
                    }
                    for x in batch
                ]
                for v in args.thresholds:
                    out = shift(raw, v).harden(model.spec).to("cpu")
                    for row, sample in zip(
                        rec, zip(out.atoms, out.charges, out.bonds), strict=True
                    ):
                        row["outputs"][str(v)] = score(
                            tuple(x.numpy() for x in sample), model.spec
                        )
                if part == "val":
                    h = raw.harden(model.spec)
                    aligned, _ = align_targets(
                        raw, g, LossConfig(), preserve_exact=True
                    )
                    nodes, labels, lo, hi = (
                        x.cpu().tolist() for x in thresholds(raw, h, aligned)
                    )
                    for row, a, b, c, d in zip(rec, nodes, labels, lo, hi, strict=True):
                        bound = {
                            "lo": c if np.isfinite(c) else None,
                            "hi": d if np.isfinite(d) else None,
                        }
                        row["presence_bounds"] = bound | {
                            "nodes": a,
                            "order_labels": b,
                            "separable": c < d,
                        }
                        counts = scope.setdefault(
                            size_bin(row["target_atoms"]), Counter()
                        )
                        exact = row["outputs"]["0.0"]["smiles"] == row["target"]
                        counts["n"] += 1
                        counts["baseline_exact"] += int(exact)
                        counts["strict_recoverable"] += int(
                            not exact and a and b and c < d
                        )
                        counts["bad_ranking"] += int(not exact and a and b and c >= d)
                        counts["bad_nodes"] += int(not exact and not a)
                        counts["bad_order"] += int(not exact and a and not b)
                        for v in args.thresholds:
                            counts[str(v)] += int(
                                row["outputs"][str(v)]["smiles"] == row["target"]
                            )
                for row in rec:
                    print(json.dumps(row, separators=(",", ":")), file=stream)
                if i % 2048 == 0:
                    print(part, i + len(batch), len(rows), flush=True)
        write_json(args.output / (part + ".json"), summarize(path))
    write_json(args.output / "intervals.json", scope)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--head", choices=("competition", "motifs"), default="motifs")
    p.add_argument("--seed", type=int, default=26120722)
    p.add_argument("--per-bin", type=int, default=512)
    p.add_argument("--prior", type=int, default=4096)
    p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[-0.5, 0.0, 0.1, 0.2, 0.4, 0.8, 1.2],
    )
    args = p.parse_args()
    if 0.0 not in args.thresholds:
        raise ValueError("Include the unmodified baseline (zero)")
    main(args)
