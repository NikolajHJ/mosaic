"""Compare same-molecule chord interpolation with a direct local slope penalty."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch
from rdkit import rdBase
from torch.nn import functional as F

from experiments.vae.relaxed_consistency_pilot import Validation, score
from experiments.vae.relaxed_local_geometry import (
    decode_batches, describe, encoded_centers, graph_batch, maxima, output_row, read_json, soft_changes, tv,
)
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.representation import DecoderOutput
from latentmol.training.occupancy_monitor import _inspect



OUTER, INNER = .28, .05


def points_on_chord(center, direction, locations):
    scale = center.new_tensor(locations)
    return center[:, None] + direction[:, None] * scale[None, :, None]


@dataclass
class Chords:
    points: torch.Tensor
    teacher: DecoderOutput
    active: torch.Tensor
    initial_excess: torch.Tensor


@torch.inference_mode()
def mine_chords(model, points, seed, *, minimum=24):
    center_output = decode_batches(model, points)
    center_hard = center_output.harden(model.spec)
    with rdBase.BlockLogs():
        is_valid = [bool(r.smiles) for r in _inspect(center_hard, model.spec)]
    ids = torch.as_tensor(is_valid, device=points.device).nonzero().flatten()
    directions = F.normalize(torch.randn(len(ids), 5, points.shape[-1],
                                         generator=torch.Generator().manual_seed(seed)), dim=-1)
    directions = directions.flatten(0, 1).to(points.device)
    refs = ids.repeat_interleave(5)
    segments = points_on_chord(points[refs], directions, (-OUTER, -INNER, INNER, OUTER))
    output = decode_batches(model, segments.flatten(0, 1))
    hard = output.harden(model.spec)
    outer_rows = (torch.arange(len(refs), device=points.device) * 4).view(-1, 1) + torch.tensor([0, 3], device=points.device)
    same = torch.ones(len(refs), device=points.device, dtype=torch.bool)
    for name in ("atoms", "charges", "bonds"):
        endpoints = getattr(hard, name)[outer_rows].flatten(2)
        matches = endpoints == getattr(center_hard, name)[refs].flatten(1)[:, None]
        same &= matches.flatten(1).all(-1)
    inner_rows = outer_rows[:, 0] + 1
    left, right = (output_row(output, outer_rows[:, k]) for k in range(2))
    small = soft_changes(output_row(output, inner_rows), output_row(output, inner_rows + 1))
    span = soft_changes(left, right)
    excess = {k: small[k] - (INNER / OUTER) * span[k] for k in small}
    excess_max = maxima(excess).amax(-1)
    # Choose one direction per valid center. Min response threshold is in
    # probability units over a chord of length 2 * INNER.
    priority = (excess_max + .15 * maxima(small).amax(-1)).masked_fill(~same, -torch.inf)
    best = priority.reshape(-1, 5).argmax(-1) + torch.arange(len(ids), device=points.device) * 5
    eligible = best[priority[best].isfinite() & (maxima(small).amax(-1)[best] >= .05)]
    chosen = eligible[priority[eligible].argsort(descending=True)[:96]]
    if len(chosen) < minimum:
        raise RuntimeError(f"Only {len(chosen)} same-molecule chords passed")
    full_points = points_on_chord(points[refs[chosen]], directions[chosen], (-OUTER, -INNER, INNER, OUTER))
    teacher_rows = outer_rows[chosen].flatten()
    teacher = output_row(output, teacher_rows)
    return Chords(full_points, teacher, center_hard.atoms[refs[chosen]] != 0, excess_max[chosen])


def active_view(decoded, active):
    """Categorical atom/charge distributions and bond probabilities on the common slots."""
    n = active.shape[-1]
    i, j = torch.triu_indices(n, n, 1, device=active.device)
    a = active.to(decoded.atoms.dtype)
    bond_mask = a[:, i] * a[:, j]
    # Atom distributions include occupancy. Keep absent slots at lower weight
    # so that optional sites can re-enter the graph during larger moves.
    # Conditional bond labels preserve the shared categorical mode when
    # interpolating endpoints. Evaluation still uses the gated soft graph.
    conditional = decoded.symmetric_bond_logits[:, i, j].softmax(-1)
    return ((decoded.atoms.softmax(-1), .25 + .75 * a), (decoded.charges.softmax(-1), a),
            (conditional, bond_mask))


def tail(x):
    return x.topk(min(4, x.shape[-1]), dim=-1).values.square().mean()


def objective(student, endpoints, active, method):
    b = len(active)
    p = active_view(student, active.repeat_interleave(4, dim=0))
    t = active_view(endpoints, active.repeat_interleave(2, dim=0))
    anchor = student.atoms.new_zeros(())
    change = anchor
    for (live, mask), (teacher, _) in zip(p, t, strict=True):
        live = live.unflatten(0, (b, 4))
        teacher = teacher.unflatten(0, (b, 2))
        mask = mask.unflatten(0, (b, 4))[:, 0]
        anchor = anchor + tail(tv(live[:, (0, 3)], teacher) * mask[:, None])
        if method == "interpolation":
            fractions = ((OUTER - INNER) / (2 * OUTER), (OUTER + INNER) / (2 * OUTER))
            target = torch.stack([teacher[:, 0].lerp(teacher[:, 1], part) for part in fractions], dim=1)
            change = change + tail(tv(live[:, 1:3], target) * mask[:, None])
        else:
            allowed = tv(teacher[:, 0], teacher[:, 1]) * (INNER / OUTER) + .002
            jump = tv(live[:, 1], live[:, 2])
            change = change + tail((jump - allowed).relu() * mask)
    return 5 * anchor + change


@torch.inference_mode()
def trajectory_panel(model, a, b):
    changes = []
    for x, y in zip(a.split(16), b.split(16), strict=True):
        changes.append(maxima(soft_changes(model.decode(x), model.decode(y))).amax(-1).cpu())
    values = torch.cat(changes).numpy()
    return dict(**describe(values), above_limit=int((values > .10).sum()))


@torch.inference_mode()
def chord_panel(model, bank):
    count = len(bank.points)
    decoded = decode_batches(model, bank.points.flatten(0, 1))
    ids = torch.arange(count, device=bank.points.device) * 4
    outs = [output_row(decoded, ids + k) for k in range(4)]
    small = soft_changes(outs[1], outs[2])
    span = soft_changes(outs[0], outs[3])
    excess = {k: (small[k] - (INNER / OUTER) * span[k]).clamp_min(0) for k in small}
    endpoints = output_row(decoded, (ids[:, None] + ids.new_tensor([0, 3])).flatten())
    drift = maxima(soft_changes(bank.teacher, endpoints)).amax(-1)
    first, second = [d.harden(model.spec) for d in (bank.teacher, endpoints)]
    matches = torch.ones(2 * count, dtype=torch.bool, device=bank.points.device)
    for name in ("atoms", "charges", "bonds"):
        matches &= (getattr(first, name) == getattr(second, name)).flatten(1).all(-1)
    return dict(
        short_jump=describe(maxima(small).amax(-1).cpu().numpy()),
        endpoint_span=describe(maxima(span).amax(-1).cpu().numpy()),
        concentrated_change=describe(maxima(excess).amax(-1).cpu().numpy()),
        endpoint_probability_drift=describe(drift.cpu().numpy()),
        exact_endpoint_slots=int(matches.sum()),
        endpoints=len(matches),
    )


def independent_trajectory(path, device):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    points = torch.as_tensor([row["latent"] for row in rows], device=device)
    steps = (points[1:] - points[:-1]).norm(dim=-1)
    keep = (0 < steps) & (steps <= .10)
    if not keep.any():
        raise ValueError("Empty independent small-step panel")
    return points[:-1][keep], points[1:][keep]


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(exist_ok=False)
    parent, checkpoint = load_model(args.checkpoint, args.device)
    parent.eval()
    smiles = [r[2] for r in read_json(args.heldout)["rows"]]
    validation = Validation(graph_batch(smiles, parent.spec), smiles, file_sha256(args.heldout))
    if marker := os.environ.get("DBMOL_LAUNCH_READY"):
        write_json(Path(marker), dict(status="models_and_inputs_ready", job_id=os.environ["LSB_JOBID"],
                                     nonce=os.environ["DBMOL_LAUNCH_NONCE"]))
    generators = [torch.Generator().manual_seed(seed) for seed in (991831, 628112)]
    train_points = torch.randn(200, parent.config.latent, generator=generators[0]).to(args.device)
    bank = mine_chords(parent, train_points, seed=991832)
    print("training chords", len(bank.points), "median excess", float(bank.initial_excess.median()), flush=True)
    test_points = torch.randn(144, parent.config.latent, generator=torch.Generator().manual_seed(991834))
    heldout_chords = mine_chords(parent, test_points.to(args.device), seed=991835, minimum=12)
    evaluation = dict(prior=torch.randn(64, parent.config.latent, generator=generators[1]).to(args.device),
                      encoded=encoded_centers(parent, smiles[256:320]))
    cases = read_json(args.cases)["intervals"]
    use = [c for c in cases if c["group"] in ("uniform", "spike")]
    a = torch.tensor([c["left"] for c in use], device=args.device)
    b = torch.tensor([c["right"] for c in use], device=args.device)
    keep = (b-a).norm(dim=-1) <= .10
    trajectories = (a[keep], b[keep])
    independent = independent_trajectory(args.independent, args.device)
    result = dict(checkpoint=file_sha256(args.checkpoint), updates=args.updates, training_chords=len(bank.points),
                  small_span=2*INNER, outer_span=2*OUTER, evaluated_saved_steps=int(keep.sum()))
    result["parent"] = score(parent, validation, evaluation, trajectories, args.output / "parent")
    result["parent"]["independent_trajectory"] = trajectory_panel(parent, *independent)
    result["parent"]["heldout_chords"] = chord_panel(parent, heldout_chords)
    write_json(args.output / "pilot.json", result)
    for arm in ("interpolation", "slope"):
        model = deepcopy(parent)
        optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.rate, weight_decay=0.0)
        rng = torch.Generator().manual_seed(991833)
        for step in range(args.updates):
            idx = torch.randint(len(bank.points), (2,), generator=rng).to(args.device)
            teacher_rows = (2 * idx[:, None] + torch.arange(2, device=args.device)).flatten()
            student = model.decode(bank.points[idx].flatten(0, 1))
            loss = objective(student, output_row(bank.teacher, teacher_rows), bank.active[idx], arm)
            # Preserve unrelated parts of the prior with two draws outside the
            # chord bank. Keep the entire categorical distribution as an anchor.
            z = torch.randn(2, model.config.latent, generator=rng).to(args.device)
            with torch.no_grad():
                reference = parent.decode(z)
            difference = soft_changes(reference, model.decode(z))
            loss = loss + 8 * sum(tail(x) for x in difference.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if (step+1) % 12 == 0:
                print(arm, step+1, float(loss.detach()), flush=True)
        result[arm] = score(model, validation, evaluation, trajectories, args.output / arm)
        result[arm]["independent_trajectory"] = trajectory_panel(model, *independent)
        result[arm]["heldout_chords"] = chord_panel(model, heldout_chords)
        payload = {key: checkpoint[key] for key in ("format_version", "model_config", "graph_spec")}
        torch.save(dict(payload, model_state=model.state_dict()), args.output / arm / "model.pt")
        write_json(args.output / "pilot.json", result)
        del model, optimizer
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("checkpoint", "heldout", "cases", "independent", "output"):
        parser.add_argument("--" + param, required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", type=Path, help="Validated by the DTU CUDA launcher")
    parser.add_argument("--updates", type=int, default=36)
    parser.add_argument("--rate", type=float, default=3e-5)
    run(parser.parse_args())
