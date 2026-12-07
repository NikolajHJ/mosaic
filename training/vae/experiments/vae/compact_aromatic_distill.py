"""Distill a coherent aromatic ring teacher into a fully relaxed bond head."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from experiments.vae.compact_aromatic_bonds import (
    bank_columns,
    fit,
    graph_input,
    predictors,
)
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_aromatic_structured import (
    predictors as teacher_predictions,
)
from experiments.vae.compact_aromatic_structured import (
    ring_scorer,
)
from latentmol.chemistry import inspect_graph
from latentmol.experiments import file_sha256, write_json
from latentmol.models.line_bond import LineBondHead
from rdkit import rdBase


def load_teacher(args, experiment, spec):
    info = json.loads(args.teacher.read_text())
    state = args.teacher.with_name("ring-scorer.pt")
    if file_sha256(state) != info["weights"] or info.get("feature_sha256"):
        raise ValueError("The teacher must use an authenticated standalone ring scorer")
    args.limit, args.chemistry = info["limit"], info["chemistry"]
    weights = torch.load(state, weights_only=True, map_location="cpu")
    scorer = ring_scorer(weights["0.weight"].shape[-1]).to(experiment.device)
    scorer.load_state_dict(weights)
    teacher = teacher_predictions(
        experiment,
        spec,
        args,
        scorer.eval().requires_grad_(False),
        {"teacher": info["arm"]},
        None,
    )
    write_json(args.output / "teacher.json", info)
    return teacher


@torch.no_grad()
def training_bank(args, experiment, spec, teacher):
    prior = random_points(args.bank, args.seed + 20)
    batches = []
    counts = Counter()
    with rdBase.BlockLogs():
        for z in prior.split(args.batch):
            z = z.to(experiment.device)
            prepared = experiment.model.prepare(z)
            out = teacher(z, prepared)
            parent = out["joint"].harden(spec).to("cpu")
            repair = out["teacher"].harden(spec).to("cpu").bonds
            preserve, target = [], []
            for idx, (a, q, b, y) in enumerate(
                zip(parent.atoms, parent.charges, parent.bonds, repair, strict=True)
            ):
                if not torch.equal(b, y):
                    if inspect_graph(a, q, y, spec).smiles is not None:
                        preserve.append(idx)
                        target.append(y)
                        counts["verified_ring_target"] += 1
                        continue
                    counts["teacher_reject"] += 1
                if inspect_graph(a, q, b, spec).smiles is not None:
                    preserve.append(idx)
                    target.append(b)
                    counts["unchanged_valid"] += 1
                else:
                    counts["dropped_invalid"] += 1
            if preserve:
                targets = torch.stack(target)
                batches.append(
                    bank_columns(
                        graph_input(out["joint"]),
                        prepared[3],
                        parent,
                        preserve,
                        targets,
                        targets,
                    )
                )
    write_json(args.output / "bank.json", counts)
    if not batches or not counts["verified_ring_target"]:
        raise RuntimeError("The ring teacher produced no valid targets on this bank")
    return tuple(torch.cat(group) for group in zip(*batches, strict=True))


def main(args):
    experiment = prepare_experiment(args)
    if args.smoke:
        return
    spec = experiment.model.compact.spec
    teacher = load_teacher(args, experiment, spec)
    bank = training_bank(args, experiment, spec, teacher)
    torch.manual_seed(args.seed)
    initial = LineBondHead(spec).state_dict()
    arms = {}
    settings = {
        "three-margins": (3, 0),
        "three-sync": (3, args.synchronize),
        "five-sync": (5, args.synchronize),
    }
    for name, (passes, synchrony) in settings.items():
        head = fit(args, experiment, bank, passes, True, initial, name, synchrony)
        for strength in args.strengths:
            arms[f"{name}/{strength:g}"] = (head, True, strength)
    predict = predictors(experiment, arms)
    prior = matched_generation(
        args, experiment, args.screen, 101, "prior-screen", predict
    )
    real = matched_reconstruction(args, experiment, "val", predict)
    eligible = [
        name
        for name, r in prior["results"].items()
        if name in arms
        and r["valid"] / r["points"] > 0.99
        and r["aromatic"] > prior["results"]["joint"]["aromatic"]
        and real["pairs"][f"{name} vs compact"]["exact"]["lost"] == 0
    ]
    winner = max(eligible, key=lambda a: prior["results"][a]["aromatic"], default=None)
    write_json(args.output / "selection.json", {"screen_winner": winner})
    if winner is not None and args.confirm:
        predict = predictors(experiment, {winner: arms[winner]})
        matched_reconstruction(args, experiment, "test", predict)
        matched_generation(
            args, experiment, args.confirm, 701, "prior-confirm", predict
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--bank", type=int, default=12288)
    parser.add_argument("--train-batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--protect", type=float, default=4.0)
    parser.add_argument("--synchronize", type=float, default=2.0)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.35, 0.65, 1.0])
    main(parser.parse_args())
