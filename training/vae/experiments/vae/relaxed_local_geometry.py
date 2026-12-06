"""Measure and trace local changes in the VAE's relaxed molecular graph."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase
from torch.nn import functional as F

from latentmol.chemistry import encode_smiles
from latentmol.datasets.data import collate_graphs
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput, HardGraphBatch
from latentmol.sampling import sample_hard_graph
from latentmol.training.occupancy_monitor import _inspect


def read_json(path):
    return json.loads(path.read_bytes())


def graph_batch(smiles, spec):
    graphs = (encode_smiles(s, spec) for s in smiles)
    return collate_graphs([
        dict(atoms=torch.as_tensor(g["atom_types"], dtype=torch.long),
             charges=torch.as_tensor(g["charges"], dtype=torch.long),
             bonds=torch.as_tensor(g["bond_types"], dtype=torch.long))
        for g in graphs
    ])


def output_row(decoded, row):
    return DecoderOutput(decoded.atoms[row], decoded.charges[row], decoded.bonds[row])


def tv(left, right):
    return (left - right).abs().sum(-1) * 0.5


def soft_changes(left, right, temperature=1.0):
    """Report TV per occupied atom and per undirected probability distribution."""
    first, second = left.probabilities(temperature), right.probabilities(temperature)
    nodes = first.atoms.shape[1]
    i, j = torch.triu_indices(nodes, nodes, 1, device=first.atoms.device)
    occupied = 1 - (first.atoms[..., 0] + second.atoms[..., 0]) * 0.5
    return dict(
        atoms=tv(first.atoms, second.atoms),
        charges=tv(first.charges, second.charges) * occupied,
        bonds=tv(first.bonds[:, i, j], second.bonds[:, i, j]),
    )


def maxima(changes):
    return torch.stack([x.amax(-1) for x in changes.values()], dim=-1)


@torch.inference_mode()
def decode_batches(model, points, batch=16):
    chunks = [model.decode(x) for x in points.split(batch)]
    return DecoderOutput(*(torch.cat([getattr(d, field) for d in chunks])
                           for field in ("atoms", "charges", "bonds")))


def describe(values):
    a = np.asarray(values)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty, finite measurement panel")
    return dict(n=int(len(a)), median=float(np.median(a)), p95=float(np.quantile(a, 0.95)),
                maximum=float(a.max()), above_point_one=float((a > .10).mean()))


@torch.inference_mode()
def random_probes(model, centers, *, seed, radii, directions=8, batch=16, temperature=1.0):
    generator = torch.Generator().manual_seed(seed)
    unit = torch.randn(len(centers), directions, centers.shape[-1], generator=generator)
    unit = F.normalize(unit, dim=-1).flatten(0, 1).to(centers.device)
    base = centers.repeat_interleave(directions, dim=0)
    rows = {}
    candidates = {}
    for radius in radii:
        changes = []
        for x, v in zip(base.split(batch), unit.split(batch), strict=True):
            changes.append(maxima(soft_changes(model.decode(x), model.decode(x + radius * v), temperature)).cpu())
        change = torch.cat(changes)
        worst = change.amax(-1)
        rows[str(radius)] = {
            name: describe(change[:, k].numpy()) for k, name in enumerate(("atoms", "charges", "bonds"))
        }
        rows[str(radius)]["any"] = describe(worst.numpy())
        rows[str(radius)]["per_center_worst"] = describe(worst.view(len(centers), directions).amax(-1).numpy())
        ids = torch.argsort(worst, descending=True)
        # Retain one direction per start, so the trace covers distinct molecules.
        picked = {}
        for k in ids.tolist():
            picked.setdefault(k // directions, k)
            if len(picked) >= 4:
                break
        candidates[str(radius)] = [(k // directions, base[k], base[k] + radius * unit[k], float(worst[k]))
                                    for k in picked.values()]
    return rows, candidates


def branches(model):
    decoder = model.decoder
    return dict(early_refinement=list(decoder.rounds), extra_refinement=list(decoder.extra_rounds),
                bond_attention=list(decoder.bond_attention))


@torch.inference_mode()
def freeze_residual_change(model, start, end, modules):
    """Use each selected block's reference residual while propagating changes to its input."""
    base = {}

    def capture(module, args, value):
        base[module] = (tuple(y - x for x, y in zip(args[:2], value, strict=True))
                        if isinstance(value, tuple) else value - args[0])

    with ExitStack() as stack:
        for module in modules:
            stack.callback(module.register_forward_hook(capture).remove)
        model.decode(start)

    def replace(module, args, value):
        delta = base[module]
        return (tuple(x + d for x, d in zip(args[:2], delta, strict=True))
                if isinstance(value, tuple) else args[0] + delta)

    with ExitStack() as stack:
        for module in modules:
            stack.callback(module.register_forward_hook(replace).remove)
        return model.decode(end)


@torch.inference_mode()
def trace_pair(model, before, after, temperature=1.0):
    device = next(model.parameters()).device
    a, b = before.to(device).view(1, -1), after.to(device).view(1, -1)
    x, y = model.decode(a), model.decode(b)
    changes = soft_changes(x, y, temperature)
    nodes = x.atoms.shape[1]
    i, j = torch.triu_indices(nodes, nodes, 1, device=device)
    k = int(changes["bonds"].argmax())
    left, right = int(i[k]), int(j[k])
    p, q = x.probabilities(temperature), y.probabilities(temperature)
    occupancy = torch.stack([1 - z.atoms[0, [left, right], 0] for z in (p, q)])
    conditional = torch.stack([(d.symmetric_bond_logits[0, left, right] / temperature).softmax(-1)
                                for d in (x, y)])
    gate = occupancy.prod(-1)
    none = F.one_hot(torch.zeros((), device=device, dtype=torch.long), conditional.shape[-1])
    conditional_term = gate.mean() * (conditional[1] - conditional[0])
    occupancy_term = (gate[1] - gate[0]) * (conditional.mean(0) - none)
    observed = q.bonds[0, left, right] - p.bonds[0, left, right]
    torch.testing.assert_close(conditional_term + occupancy_term, observed, rtol=1e-4, atol=1e-6)
    hard = [d.harden(model.spec) for d in (x, y)]
    labeled = [_inspect(d, model.spec)[0].smiles for d in hard]
    bond_logits = torch.stack([d.symmetric_bond_logits[0, left, right] for d in (x, y)])
    log_odds = bond_logits[:, 1:].logsumexp(-1) - bond_logits[:, 0]
    # The intervention preserves each tested block's output at the reference.
    # On the neighboring point it holds only the block's residual fixed.
    intervention = {}
    for name, modules in branches(model).items():
        if modules:
            flat = freeze_residual_change(model, a, b, modules)
            local = soft_changes(x, flat, temperature)
            intervention[name] = dict(edge_tv=float(local["bonds"][0, k]),
                                      max_bond_tv=float(local["bonds"].max()))
    return dict(
        step=float((a - b).norm()), endpoint_norm=float(a.norm()), edge=[left, right],
        max_tv={k: float(v.max()) for k, v in changes.items()}, smiles=labeled,
        same_hard_slots=all(torch.equal(getattr(hard[0], f), getattr(hard[1], f)) for f in ("atoms", "charges", "bonds")),
        bond_presence=[float(1 - r.bonds[0, left, right, 0]) for r in (p, q)],
        conditional_presence=(1 - conditional[:, 0]).tolist(),
        conditional_log_odds=log_odds.tolist(),
        occupancy=occupancy.tolist(),
        conditional_tv_component=float(conditional_term.abs().sum() * .5),
        occupancy_tv_component=float(occupancy_term.abs().sum() * .5),
        frozen_residual=intervention,
    )


@torch.inference_mode()
def readout_inputs(model, before, after, edge):
    """Hold one input to the bond classifier fixed while moving the other."""
    device = next(model.parameters()).device
    a, b = [model.decode_with_features(z.to(device).view(1, -1))[1] for z in (before, after)]
    i, j = edge
    width = a.pair_hidden.shape[-1]
    earlier = a.bond_input[0, i, j]
    later = b.bond_input[0, i, j]
    composed = torch.stack([earlier, later,
                            torch.cat([later[:width], earlier[width:]]),
                            torch.cat([earlier[:width], later[width:]])])
    logits = model.decoder.bond_head(composed)
    odds = logits[:, 1:].logsumexp(-1) - logits[:, 0]
    labels = ("before", "after", "vary_pair_state", "vary_node_context")
    return {label: dict(conditional_log_odds=float(odds[k]), conditional_presence=float(odds[k].sigmoid()))
            for k, label in enumerate(labels)}


@torch.inference_mode()
def backtrack(model, start, end, limit=.10, trials=7, batch=16, temperature=1.0):
    """Cap maximum relaxed probability change without a native scorer call."""
    fractions, original, accepted = [], [], []
    for x, y in zip(start.split(batch), end.split(batch), strict=True):
        reference = model.decode(x)
        steps = y - x
        scale = torch.ones(len(x), device=x.device)
        for trial in range(trials):
            proposed = model.decode(x + scale[:, None] * steps)
            change = maxima(soft_changes(reference, proposed, temperature)).amax(-1)
            if not trial:
                original.extend(change.cpu().tolist())
            failed = (change > limit) | ~change.isfinite()
            if not failed.any():
                break
            if trial + 1 == trials:
                change = change.masked_fill(failed, 0)
                scale = scale.masked_fill(failed, 0)
            else:
                scale = torch.where(failed, scale * .5, scale)
        fractions.extend(scale.cpu().tolist())
        accepted.extend(change.cpu().tolist())
    return dict(limit=limit, original=describe(original), accepted=describe(accepted),
                shortened=int(sum(x < 1 for x in fractions)), rejected=fractions.count(0.0),
                mean_fraction=float(np.mean(fractions)), fractions=fractions)


@torch.no_grad()
def encoded_centers(model, smiles):
    graphs = graph_batch(smiles, model.spec).to(next(model.parameters()).device)
    batches = [HardGraphBatch(a, c, b) for a, c, b in zip(
        graphs.atoms.split(16), graphs.charges.split(16), graphs.bonds.split(16), strict=True)]
    return torch.cat([model.encoder(batch, from_canonical_cache=True)[0] for batch in batches])


@torch.inference_mode()
def line_profile(model, start, stop, edge):
    """Check whether the measured peak resolves across several substeps."""
    scale = torch.linspace(-1, 2, 61, device=start.device)
    direction = stop - start
    points = start + scale[:, None] * direction
    logits = decode_batches(model, points).symmetric_bond_logits[:, edge[0], edge[1]]
    odds = logits[:, 1:].logsumexp(-1) - logits[:, 0]
    distance = scale * direction.norm()
    return dict(distances=distance.tolist(), conditional_presence=odds.sigmoid().tolist(),
                log_odds=odds.tolist(), max_slope=float((odds.diff() / distance.diff()).abs().max()))


@torch.inference_mode()
def temperature_study(current, old, start, end, example):
    """Replay the same steps and check the effect of temperature on categorical draws."""
    device = next(current.parameters()).device
    points = torch.randn(384, current.config.latent, generator=torch.Generator().manual_seed(611550)).to(device)
    decoded = decode_batches(current, points, batch=12)
    results = {}
    for temperature in (1., 1.3, 1.6):
        generator = torch.Generator(device=device).manual_seed(611551)
        with rdBase.BlockLogs():
            hard = sample_hard_graph(decoded, current.spec, generator=generator, temperature=temperature)
            valid = sum(row.smiles is not None for row in _inspect(hard, current.spec))
        bounded = backtrack(old, start, end, temperature=temperature, batch=12)
        left, right = [old.decode(z.to(device).view(1, -1)) for z in example]
        local = soft_changes(left, right, temperature)
        results[str(temperature)] = dict(valid=valid, draws=len(points), max_jumps=bounded["original"],
                                         exemplar=float(local["bonds"].max()))
    return results


def main(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint, _ = load_model(args.checkpoint, args.device)
    old, _ = load_model(args.trajectory_checkpoint, args.device)
    cases = read_json(args.cases)["intervals"]
    cases = [x for x in cases if x["group"] == "uniform"]
    exemplar_dir = args.trajectory_checkpoint.parent / "saved-trajectory/arm-01/arms/latent/raw-blocks"
    with np.load(exemplar_dir / "states-000200-000299.npz") as array:
        left, right = array["latent"][np.isin(array["steps"], [236, 237])]
    example = trace_pair(old, torch.from_numpy(left), torch.from_numpy(right))
    example["readout_inputs"] = readout_inputs(old, torch.from_numpy(left), torch.from_numpy(right), example["edge"])
    write_json(args.output / "trajectory-exemplar.json", example)
    print("saved optimization example", example["step"], example["max_tv"], flush=True)
    a = torch.tensor([c["left"] for c in cases], device=args.device)
    b = torch.tensor([c["right"] for c in cases], device=args.device)
    mask = (a - b).norm(dim=-1).le(.10)
    result = dict(checkpoint=args.checkpoint.name, checkpoint_sha256=file_sha256(args.checkpoint),
                  trajectory_checkpoint_sha256=file_sha256(args.trajectory_checkpoint),
                  centers=args.centers, directions=args.directions, temperature=1.0,
                  prior_seed=788117, direction_seed=80013)
    result["bounded_steps_old"] = backtrack(old, a[mask], b[mask])
    result["line_profile"] = line_profile(old, torch.from_numpy(left).to(args.device),
                                          torch.from_numpy(right).to(args.device), example["edge"])
    result["temperature"] = temperature_study(
        checkpoint, old, a[mask], b[mask], (torch.from_numpy(left), torch.from_numpy(right)))
    del old
    if args.device == "cuda":
        torch.cuda.empty_cache()
    smiles = [r[2] for r in read_json(args.heldout)["rows"][:args.centers]]
    encoded = encoded_centers(checkpoint, smiles)
    random = torch.randn(encoded.shape, generator=torch.Generator().manual_seed(788117)).to(args.device)
    result["probes"] = {}
    evidence = []
    for name, population in (("random_prior", random), ("heldout_encoded", encoded)):
        stats, pairs = random_probes(checkpoint, population, seed=80013,
                                     radii=(.01, .05, .10, .25), directions=args.directions)
        result["probes"][name] = stats
        for row, x, y, _ in pairs["0.05"]:
            trace = trace_pair(checkpoint, x, y)
            trace["readout_inputs"] = readout_inputs(checkpoint, x, y, trace["edge"])
            evidence.append(dict(cohort=name, center=row, **trace))
        print(name, stats["0.05"]["any"], flush=True)
    result["bounded_steps_latest_at_old_points"] = backtrack(checkpoint, a[mask], b[mask])
    result["traces"] = evidence
    write_json(args.output / "audit.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "trajectory-checkpoint", "cases", "heldout", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--centers", type=int, default=96)
    parser.add_argument("--directions", type=int, default=6)
    main(parser.parse_args())
