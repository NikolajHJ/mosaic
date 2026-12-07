"""Fit shared-atom bond heads to verified rings with controlled topology edits."""

import argparse
import copy
from collections import Counter

import numpy as np
import torch
from experiments.vae.compact_aromatic_common import (
    add_common_arguments,
    matched_generation,
    matched_reconstruction,
    prepare_experiment,
    random_points,
)
from experiments.vae.compact_aromatic_targets import aromatic_targets
from experiments.vae.compact_motif_pilot import bond_order_update
from latentmol.experiments import write_json
from latentmol.models.line_bond import LineBondHead
from latentmol.representation import DecoderOutput
from rdkit import rdBase
from torch.nn import functional as F

LOGIT_SCALE = 4


def graph_input(raw):
    bonds = raw.symmetric_bond_logits
    centered = (bonds - bonds.mean(-1, keepdim=True)) / LOGIT_SCALE
    return DecoderOutput(raw.atoms, raw.charges, centered)


def update(head, graph, route, allow_closure, strength):
    proposal = head(graph)
    if not allow_closure:
        return bond_order_update(graph, proposal, route * strength)
    bonds = graph.bonds + (proposal.bonds - graph.bonds) * (
        route[:, None, None, None] * strength
    )
    return DecoderOutput(graph.atoms, graph.charges, bonds)


def generation_output(head, raw, graph, route, allow_closure, strength):
    out = update(head, graph, route, allow_closure, strength)
    logits = raw.symmetric_bond_logits + (out.bonds - graph.bonds) * LOGIT_SCALE
    return DecoderOutput(raw.atoms, raw.charges, logits)


def bank_columns(graph, route, parent, preserve, order, closure):
    return (
        graph.atoms[preserve].cpu().half(),
        graph.charges[preserve].cpu().half(),
        graph.bonds[preserve].cpu().half(),
        route[preserve].cpu(),
        parent.atoms[preserve].ne(0),
        parent.bonds[preserve].byte(),
        torch.as_tensor(order).byte(),
        torch.as_tensor(closure).byte(),
    )


@torch.no_grad()
def training_bank(args, experiment):
    """Keep chemistry calls and the frozen model outside the optimization loop."""
    spec = experiment.model.compact.spec
    points = random_points(args.bank, args.seed + 20)
    counts = Counter()
    batches = []
    with rdBase.BlockLogs():
        for batch in points.split(args.batch):
            plan = experiment.model.prepare(batch.to(experiment.device))
            raw = experiment.joint(plan)
            parent = raw.harden(spec).to("cpu")
            targets = [
                aromatic_targets(a.numpy(), c.numpy(), b.numpy(), spec)
                for a, c, b in zip(
                    parent.atoms, parent.charges, parent.bonds, strict=True
                )
            ]
            graph = graph_input(raw)
            counts.update(x.status for x in targets)
            counts["order"] += sum(x.order is not None for x in targets)
            counts["closure"] += sum(x.closure is not None for x in targets)
            counts["closure_only"] += sum(
                x.order is None and x.closure is not None for x in targets
            )
            preserve = [i for i, t in enumerate(targets) if t.status != "invalid"]
            if not preserve:
                continue
            bonds = parent.bonds.numpy()
            order = np.stack(
                [
                    targets[i].order if targets[i].order is not None else bonds[i]
                    for i in preserve
                ]
            )
            closure = np.stack(
                [
                    targets[i].order
                    if targets[i].order is not None
                    else targets[i].closure
                    if targets[i].closure is not None
                    else bonds[i]
                    for i in preserve
                ]
            )
            batches.append(
                bank_columns(graph, plan[3], parent, preserve, order, closure)
            )
    write_json(args.output / "bank.json", dict(counts, draws=len(points)))
    print("bank", counts, flush=True)
    if not batches:
        raise RuntimeError("Training prior did not decode any valid graphs")
    return tuple(torch.cat(col) for col in zip(*batches, strict=True))


def margins(logits, labels):
    correct = logits.gather(-1, labels[..., None]).squeeze(-1)
    competitor = logits.masked_fill(
        F.one_hot(labels, logits.shape[-1]).bool(), -torch.inf
    ).amax(-1)
    return competitor - correct


def ring_loss(graph, out, live, original, target, protect, synchronize=0):
    """Train whole rings and protect the most vulnerable untouched decisions."""
    pairs = (live[:, :, None] & live[:, None, :]).triu(1)
    change = target.ne(original) & pairs
    original_margin = margins(graph.bonds, original)
    target_margin = margins(out.bonds, target)
    cost = F.softplus(0.25 + target_margin).masked_fill(~change, 0)
    means = cost.sum((1, 2)) / change.sum((1, 2)).clamp_min(1)
    positive = change.flatten(1).any(-1)
    edit = ((means + cost.amax((1, 2))) * positive).sum() / positive.sum().clamp_min(1)
    if synchronize:
        win_probability = (-target_margin).sigmoid()
        largest = win_probability.masked_fill(~change, 0).amax((1, 2))
        least = win_probability.masked_fill(~change, 1).amin((1, 2))
        spread = (
            (largest - least).square() * positive
        ).sum() / positive.sum().clamp_min(1)
        edit = edit + synchronize * spread

    outside = pairs & ~change
    change_in_margin = margins(out.bonds, original) - original_margin.clamp_max(-0.15)
    harm = change_in_margin.relu().masked_fill(~outside, 0)
    guard = harm.flatten(1).topk(min(8, harm[0].numel())).values.mean()
    drift = (out.bonds - graph.bonds).square().mean(-1)
    anchor = drift.masked_fill(~outside, 0).sum() / outside.sum().clamp_min(1)
    return edit + protect * (guard + 0.10 * anchor), edit, guard


def fit(args, experiment, bank, passes, allow_closure, initial, name, synchronize=0):
    device = experiment.device
    head = LineBondHead(experiment.model.compact.spec, passes).to(device)
    head.load_state_dict(initial)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0001)
    atoms, charges, bonds, route, occupancy, parent, order, closure = bank
    wanted = closure if allow_closure else order
    is_positive = wanted.ne(parent).flatten(1).any(-1)
    pool = is_positive.nonzero().flatten()
    if len(pool) == 0:
        raise RuntimeError(f"No verified training targets for {name}")
    rng = torch.Generator().manual_seed(args.seed + 21)
    for step in range(1, args.steps + 1):
        half = args.train_batch // 2
        idx = torch.cat(
            (
                pool[torch.randint(len(pool), (half,), generator=rng)],
                torch.randint(len(atoms), (args.train_batch - half,), generator=rng),
            )
        )
        x = DecoderOutput(
            *(v[idx].to(device, dtype=torch.float32) for v in (atoms, charges, bonds))
        )
        # Training and inference use the same normalized logits and routing rule.
        out = update(head, x, route[idx].to(device), allow_closure, 1)
        obj, edit, guard = ring_loss(
            x,
            out,
            occupancy[idx].to(device),
            parent[idx].to(device).long(),
            wanted[idx].to(device).long(),
            args.protect,
            synchronize,
        )
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(name, step, float(edit.detach()), float(guard.detach()), flush=True)
    torch.save(
        {
            "passes": passes,
            "closure": allow_closure,
            "synchronize": synchronize,
            "state": head.state_dict(),
        },
        args.output / f"{name}.pt",
    )
    return head.eval().requires_grad_(False)


def predictors(experiment, choices):
    def predictions(z, prepared):
        joint = experiment.joint(prepared)
        graph = graph_input(joint)
        return {
            "compact": prepared[1],
            "joint": joint,
            **{
                name: generation_output(head, joint, graph, prepared[3], close, scale)
                for name, (head, close, scale) in choices.items()
            },
        }

    return predictions


def main(args):
    experiment = prepare_experiment(args)
    torch.manual_seed(args.seed)
    spec = experiment.model.compact.spec
    initial = copy.deepcopy(LineBondHead(spec).state_dict())
    counts = {"parameters": sum(x.numel() for x in LineBondHead(spec).parameters())}
    checks = random_points(2, args.seed + 12).to(experiment.device).requires_grad_(True)
    joint = experiment.joint(experiment.model.prepare(checks))
    for n in args.passes:
        zero = LineBondHead(spec, n).to(experiment.device)
        updated = generation_output(
            zero, joint, graph_input(joint), checks.new_ones(len(checks)), True, 1
        )
        torch.testing.assert_close(updated.bonds, joint.bonds, rtol=0, atol=0)
        (grad,) = torch.autograd.grad(
            updated.bonds.square().mean(), checks, retain_graph=True
        )
        if not grad.isfinite().all() or grad.norm() == 0:
            raise RuntimeError(f"Depth {n} has no finite decoder gradient")
    write_json(args.output / "head.json", counts)
    if args.smoke:
        return
    bank = training_bank(args, experiment)
    structure = {f"closure-{n}": (n, True) for n in args.passes}
    if args.order_control:
        structure["order-3"] = (3, False)
    arms = {}
    for name, (n, close) in structure.items():
        head = fit(args, experiment, bank, n, close, initial, name)
        for strength in args.strengths:
            arms[f"{name}/{strength:g}"] = head, close, strength
    predictions = predictors(experiment, arms)
    prior = matched_generation(
        args, experiment, args.screen, 101, "prior-screen", predictions
    )
    heldout = matched_reconstruction(args, experiment, "val", predictions)
    base = prior["results"]["joint"]
    eligible = [
        name
        for name, row in prior["results"].items()
        if name in arms
        and row["valid"] / row["points"] > 0.99
        and row["aromatic"] > base["aromatic"]
        and not (
            heldout["pairs"][f"{name} vs joint"]["exact"]["lost"]
            or heldout["pairs"][f"{name} vs compact"]["exact"]["lost"]
        )
    ]
    winner = max(eligible, key=lambda a: prior["results"][a]["aromatic"], default=None)
    write_json(args.output / "selection.json", {"screen_winner": winner})
    if winner is not None and args.confirm:
        prediction = predictors(experiment, {winner: arms[winner]})
        matched_reconstruction(args, experiment, "test", prediction)
        matched_generation(
            args, experiment, args.confirm, 701, "prior-confirm", prediction
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--passes", type=int, nargs="+", default=[0, 1, 3, 5])
    parser.add_argument("--order-control", action="store_true")
    parser.add_argument("--bank", type=int, default=6144)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--train-batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--protect", type=float, default=3.0)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.6, 1.0])
    main(parser.parse_args())
