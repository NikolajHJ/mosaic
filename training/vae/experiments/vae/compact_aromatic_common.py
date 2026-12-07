"""Verify the frozen compact VAE and evaluate matched raw-argmax panels."""

import gzip
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from experiments.vae.compact_motif_pilot import COMPACT_SHA, Arm, CompactMotifs
from experiments.vae.cuda_ownership import resolve_visibility
from experiments.vae.reconstruction_continuation import generation_rows, motif_counts
from experiments.vae.reconstruction_fit import take_cohort
from experiments.vae.reconstruction_panels import matched_panel
from experiments.vae.reconstruction_slot_latent import load_slot_reconstruction
from experiments.vae.reconstruction_study import packed
from latentmol.experiments import file_sha256, write_json

JOINT = Arm(3.45, 4.2)


@dataclass(frozen=True)
class Experiment:
    model: CompactMotifs
    device: torch.device

    def joint(self, prepared):
        return self.model.candidate(prepared, JOINT)


def random_points(n, seed):
    return torch.randn(n, 256, generator=torch.Generator().manual_seed(seed))


def add_common_arguments(parser):
    for arg in ("assets", "slot", "cohorts", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=26127101)
    parser.add_argument("--screen", type=int, default=4096)
    parser.add_argument("--confirm", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=256)
    parser.add_argument("--test-limit", type=int, default=2048)
    parser.add_argument("--smoke", action="store_true")


def prepare_experiment(args):
    torch.set_num_threads(4)
    if args.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_visibility(os.environ)[
            "selected_cuda_visible_devices"
        ]
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Require one allocated GPU")
    if file_sha256(args.slot) != COMPACT_SHA:
        raise ValueError("Wrong compact checkpoint")
    device = torch.device(args.device)
    compact = load_slot_reconstruction(
        args.assets,
        args.slot,
        device=device,
        shared_latent=True,
        cycle_threshold=0.17,
        cycle_width=0.02,
    )
    experiment = Experiment(CompactMotifs(compact).eval().requires_grad_(False), device)
    z = random_points(2, args.seed + 1).to(device).requires_grad_(True)
    prepared = experiment.model.prepare(z)
    torch.testing.assert_close(
        compact.decode(z).bonds, prepared[1].bonds, atol=0, rtol=0
    )
    (grad,) = torch.autograd.grad(
        experiment.joint(prepared).probabilities().bonds[..., -1].sum(), z
    )
    if not grad.isfinite().all() or grad.norm() == 0:
        raise RuntimeError("Nonfinite or zero joint latent gradient")
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "inputs.json",
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "compact_sha256": COMPACT_SHA,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "job": os.environ.get("LSB_JOBID"),
            "cohorts": {
                s: file_sha256(args.cohorts / f"{s}.json") for s in ("val", "test")
            },
        },
    )
    return experiment


def _panel(args, experiment, rows, split, latents, predictions):
    model = experiment.model

    def run(batch, index):
        z = latents(batch, index)
        return predictions(z, model.prepare(z))

    path = args.output / f"{split}.jsonl.gz"
    panel = matched_panel(path, rows, model.compact.spec, run, batch_size=args.batch)
    panel["motifs_by_size"] = motif_counts(path)
    if split.startswith("prior"):
        training_ids = {
            row["smiles"]
            for row in json.loads((args.cohorts / "train.json").read_text())["rows"]
        }
        panel["aromatic_diversity"] = aromatic_diversity(path, training_ids)
    write_json(args.output / f"{split}.json", panel)
    print(
        split,
        {
            k: [v[s] for s in ("points", "valid", "aromatic", "amide", "exact")]
            for k, v in panel["results"].items()
        },
        flush=True,
    )
    return panel


def aromatic_diversity(path, training_ids):
    """Keep distinct identities and scaffold concentration for aromatic outputs."""
    compounds, scaffolds, seen = {}, {}, Counter()
    with gzip.open(path, "rt") as source:
        for line in source:
            for name, row in json.loads(line)["outputs"].items():
                if row["rings"] <= 0 or row["smiles"] is None:
                    continue
                compounds.setdefault(name, set()).add(row["smiles"])
                seen[name] += row["smiles"] in training_ids
                if row["scaffold"]:
                    scaffolds.setdefault(name, Counter())[row["scaffold"]] += 1
    return {
        name: {
            "unique_aromatic": len(values),
            "aromatic_draws_in_training_cohort": seen[name],
            "aromatic_scaffolds": len(scaffolds.get(name, {})),
            "most_common_scaffolds": scaffolds.get(name, Counter()).most_common(5),
        }
        for name, values in compounds.items()
    }


def matched_generation(args, experiment, count, offset, split, predictions):
    points = random_points(count, args.seed + offset)

    def latents(batch, index):
        return points[index : index + len(batch)].to(experiment.device)

    return _panel(args, experiment, generation_rows(count), split, latents, predictions)


def matched_reconstruction(args, experiment, split, predictions):
    limit = args.val_limit if split == "val" else args.test_limit
    rows = take_cohort(args.cohorts / f"{split}.json", limit, args.seed + 11, split)
    compact = experiment.model.compact

    def latents(batch, index):
        return compact.encode_canonical(packed(batch, compact.spec, experiment.device))[
            0
        ]

    return _panel(args, experiment, rows, split, latents, predictions)
