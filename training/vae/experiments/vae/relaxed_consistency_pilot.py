"""Matched local VAE pilot of weak soft-output consistency on valid prior centers."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from rdkit import rdBase
from torch.nn import functional as F

from experiments.vae.attention_next_leg import PILOT_RECIPE, inherited_config
from experiments.vae.relaxed_local_geometry import (
    encoded_centers, graph_batch, output_row, random_probes, read_json, soft_changes,
)
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import HardGraphBatch
from latentmol.training.occupancy_monitor import OccupancyMonitor, _inspect
from latentmol.training.projected_continuation import _student, projected_update


def eval_decode(model, z):
    was_training = model.training
    model.eval()
    try:
        return model.decode(z)
    finally:
        model.train(was_training)


def consistency_callback(model, *, update, weight=.12, radius=.15):
    """Use both ends of a small step and a detached, valid prior anchor."""
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(2026112789 + update)
    points = torch.randn(8, model.config.latent, generator=generator).to(device)
    directions = F.normalize(torch.randn(points.shape, generator=generator), dim=-1).to(device)

    def backward():
        with torch.no_grad(), rdBase.BlockLogs():
            center = eval_decode(model, points)
            valid = [i for i, row in enumerate(_inspect(center.harden(model.spec), model.spec)) if row.smiles]
        if not valid:
            return 0., dict(centers=0, weight=0., norm_ratio=0.)
        chosen = valid[:4]
        base, offsets = points[chosen], directions[chosen] * radius
        target = output_row(center, chosen * 2)
        student = eval_decode(model, torch.cat([base + offsets, base - offsets]))
        difference = soft_changes(target, student)
        # An allowance gives ordinary small moves room. Averaging large changes
        # per graph avoids diluting them over the 1,225 possible bonds.
        loss = sum(F.relu(x.topk(min(4, x.shape[-1]), dim=-1).values - .035).square().mean()
                   for x in difference.values())
        parameters = [p for p in model.decoder.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, parameters, allow_unused=True)
        valid_grads = [(p, g) for p, g in zip(parameters, grads, strict=True) if g is not None]
        base_norm = torch.stack([p.grad.detach().float().square().sum() for p in model.parameters()
                                 if p.grad is not None]).sum().sqrt()
        added_norm = torch.stack([g.float().square().sum() for _, g in valid_grads]).sum().sqrt()
        if not (torch.isfinite(base_norm) and torch.isfinite(added_norm)):
            raise FloatingPointError("Nonfinite local consistency gradient")
        scale = min(weight, float(.15 * base_norm / added_norm.clamp_min(1e-9)))
        for parameter, gradient in valid_grads:
            if parameter.grad is None:
                parameter.grad = gradient * scale
            else:
                parameter.grad.add_(gradient, alpha=scale)
        return float(loss.detach()) * scale, dict(
            centers=len(chosen), weight=scale, norm_ratio=float(added_norm * scale / base_norm.clamp_min(1e-9)),
            unweighted=float(loss.detach()),
        )

    return backward


class Validation(list):
    split = "val"

    def __init__(self, graph, smiles, dataset):
        super().__init__([dict(atoms=a, charges=c, bonds=b)
                         for a, c, b in zip(graph.atoms, graph.charges, graph.bonds, strict=True)])
        self.smiles = smiles
        self.manifest = dict(dataset_sha256=dataset, provenance=dict(
            source_counts={"val": 0}, added_holdout_source="pubchem", added_holdouts_per_split=len(self)))


@torch.inference_mode()
def local_edits(model, points, seed=62666, radius=.5):
    unit = F.normalize(torch.randn(len(points), 4, points.shape[-1],
                                   generator=torch.Generator().manual_seed(seed)), dim=-1)
    step = unit.flatten(0, 1).to(points.device) * radius
    unchanged, valid_changed, valid_small, total = 0, 0, 0, 0
    upper = torch.ones(model.spec.max_nodes, model.spec.max_nodes, device=points.device, dtype=torch.bool).triu(1)
    with rdBase.BlockLogs():
        for z, dz in zip(points.repeat_interleave(4, 0).split(16), step.split(16), strict=True):
            a, b = [model.decode(v).harden(model.spec) for v in (z, z + dz)]
            first, second = [_inspect(hard, model.spec) for hard in (a, b)]
            labels = (a.atoms != b.atoms).sum(-1) + (a.charges != b.charges).sum(-1)
            labels += ((a.bonds != b.bonds) & upper).sum((-1, -2))
            for left, right, n in zip(first, second, labels.tolist(), strict=True):
                if left.smiles is None:
                    continue
                total += 1
                unchanged += int(left.smiles == right.smiles)
                changed = right.smiles is not None and left.smiles != right.smiles
                valid_changed += int(changed)
                valid_small += int(changed and 1 <= n <= 2)
    return dict(valid_center_proposals=total, unchanged=unchanged, valid_changed=valid_changed, valid_small=valid_small)


def score(model, validation, centers, trajectories, output):
    output.mkdir()
    policy = dict(seed=632171, prior_points=1024, validation_points=192, batch_size=16,
                  interval_updates=10000000, early_updates=[], monitor_motifs=True,
                  count_distinct_motifs=True, monitor_ring_sizes=True)
    monitor = OccupancyMonitor(policy, validation, model, output, 0)
    event = monitor.record(model, {"updates": 0}, force=True)
    report = dict(sampled_valid=event["prior_categorical_motifs"]["valid"], argmax_valid=event["prior_valid"],
                  exact=event["reconstruction_exact"], aromatic=event["prior_categorical_motifs"]["distinct_valid_aromatic"],
                  amide=event["prior_categorical_motifs"]["distinct_valid_amide"], probes={})
    for name, points in centers.items():
        result, _ = random_probes(model, points, seed=628113, radii=(.05, .15, .5), directions=4)
        report["probes"][name] = {k: v["any"] for k, v in result.items()}
    a, b = trajectories
    diffs = []
    for left, right in zip(a.split(16), b.split(16), strict=True):
        with torch.inference_mode():
            x = soft_changes(model.decode(left), model.decode(right))
        diffs.extend(torch.stack([y.amax(-1) for y in x.values()], dim=-1).amax(-1).tolist())
    report["trajectory_point_one"] = sum(v > .10 for v in diffs)
    report["trajectory_median"] = statistics.median(diffs)
    report["trajectory_maximum"] = max(diffs)
    report["local_edits"] = local_edits(model, centers["prior"])
    write_json(output / "metrics.json", report)
    return report


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(exist_ok=False)
    template, state = load_model(args.checkpoint, "cpu")
    before = int(state["continuation"]["updates"])
    precursor = torch.load(args.pre_graft, map_location="cpu", weights_only=True)
    encoder_recipe = read_json(PILOT_RECIPE)
    recipe_path = PILOT_RECIPE.with_name(encoder_recipe["source_recipe"])
    source = read_json(recipe_path)
    config = inherited_config(recipe_path, encoder_recipe, source, precursor, read_json(args.fork))
    size, microbatch = 16, 8
    config["functional_groups"] = dict(config["functional_groups"], draws=microbatch, score_draws=size)
    config["projection"] = dict(config["projection"], reference_priors=microbatch)
    config["generated_roundtrip"] = dict(config["generated_roundtrip"], draws=microbatch, max_parents=4)
    reference, _ = load_model(args.reference, args.device)
    reference.eval().requires_grad_(False)
    val_smiles = [r[2] for r in read_json(args.heldout)["rows"]]
    heldout_ids = set(val_smiles)
    train_smiles = [r[2] for r in read_json(args.training)["rows"] if r[2] not in heldout_ids]
    train = graph_batch(train_smiles, template.spec)
    validation = Validation(graph_batch(val_smiles, template.spec), val_smiles, source["data_sha256"])
    template.to(args.device).eval()
    centers = dict(prior=torch.randn(64, template.config.latent,
                                     generator=torch.Generator().manual_seed(628112)).to(args.device),
                   encoded=encoded_centers(template, val_smiles[256:320]))
    intervals = [x for x in read_json(args.cases)["intervals"] if x["group"] == "uniform"]
    a = torch.tensor([c["left"] for c in intervals], device=args.device)
    b = torch.tensor([c["right"] for c in intervals], device=args.device)
    retain = (a - b).norm(dim=-1).le(.10)
    trajectories = (a[retain], b[retain])
    result = dict(seed=args.seed, updates_per_arm=args.updates, checkpoint=file_sha256(args.checkpoint),
                  batch_size=size, microbatch=microbatch, trajectory_steps=int(retain.sum()))
    result["parent"] = score(template, validation, centers, trajectories, args.output / "parent")
    template.cpu()
    for arm in ("control", "consistency"):
        model, optimizer, training, generators = _student(
            template, precursor, None, size, args.device, state, count=3, seed=config["extension_seed"],
            atom_order=config["atom_order"],
        )
        torch.manual_seed(args.seed)
        for i, name in enumerate(sorted(generators), start=1):
            generators[name].manual_seed(args.seed + i)
        order = torch.Generator().manual_seed(args.seed + 1000)
        start = time.monotonic()
        with (args.output / f"{arm}.jsonl").open("x", encoding="utf-8") as log:
            for offset in range(args.updates):
                idx = torch.randint(len(train.atoms), (size,), generator=order)
                hard = HardGraphBatch(train.atoms[idx], train.charges[idx], train.bonds[idx])
                aux = None
                if arm == "consistency" and (offset + 1) % 2 == 0:
                    aux = consistency_callback(model, update=before + offset)
                row = projected_update(config, model, reference, optimizer, hard, training, None, None,
                                       generators, before + offset, 48, microbatch, auxiliary_before_clip=aux)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if (offset + 1) % 16 == 0:
                    print(args.seed, arm, offset + 1, flush=True)
        elapsed = time.monotonic() - start
        model.eval()
        result[arm] = score(model, validation, centers, trajectories, args.output / arm)
        result[arm]["seconds_per_update"] = elapsed / args.updates
        write_json(args.output / "pilot.json", result)
        del model, optimizer
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "pre-graft", "fork", "reference", "training", "heldout", "cases", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=27011)
    parser.add_argument("--updates", type=int, default=96)
    run(parser.parse_args())
