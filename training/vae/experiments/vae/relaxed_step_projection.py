"""Replay latent proposals with ray backtracking and decoder-Jacobian correction."""

import argparse
import json
from pathlib import Path

import torch
from rdkit import rdBase
from torch.nn import functional as F

from experiments.vae.relaxed_local_geometry import describe, maxima, output_row, read_json, soft_changes
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.training.occupancy_monitor import _inspect


def max_change(reference, proposal):
    return maxima(soft_changes(reference, proposal)).amax(-1)


@torch.no_grad()
def ray_guard(model, start, delta, reference, original_change, limit, refinements, *, measure=max_change):
    """Bracket a safe point with halvings and then refine its checked scale."""
    pending = ~original_change.isfinite() | (original_change > limit)
    best = (~pending).to(start.dtype)
    upper = torch.ones_like(best)
    attempts = torch.ones_like(best, dtype=torch.int64)
    scale = .5 * upper
    for _ in range(7):
        ids = pending.nonzero(as_tuple=True)[0]
        if not len(ids):
            break
        candidate = model.decode(start[ids] + scale[ids, None] * delta[ids])
        change = measure(output_row(reference, ids), candidate)
        ok = change <= limit
        attempts[ids] += 1
        best[ids[ok]] = scale[ids[ok]]
        upper[ids[~ok]] = scale[ids[~ok]]
        pending[ids[ok]] = False
        scale[ids[~ok]] *= .5
    halved = start + best[:, None] * delta, attempts.clone()
    for _ in range(refinements):
        ids = (best < 1).nonzero(as_tuple=True)[0]
        if not len(ids):
            break
        mid = .5 * (best[ids] + upper[ids])
        candidate = model.decode(start[ids] + mid[:, None] * delta[ids])
        change = measure(output_row(reference, ids), candidate)
        ok = change <= limit
        attempts[ids] += 1
        best[ids[ok]] = mid[ok]
        upper[ids[~ok]] = mid[~ok]
    return halved, (start + best[:, None] * delta, attempts)


def projected_guard(model, start, delta, reference, original, original_change, ray, limit, iterations=3,
                    *, measure=max_change):
    """Make a minimal corrective move locally, with a checked ray fallback."""
    result = original.detach().clone()
    active = ~original_change.isfinite() | (original_change > limit)
    tries = torch.zeros(len(start), device=start.device, dtype=torch.int64)
    accepted = torch.zeros_like(active)
    length = delta.norm(dim=-1, keepdim=True)
    for _ in range(iterations):
        ids = active.nonzero(as_tuple=True)[0]
        if not len(ids):
            break
        trial = result[ids].detach().requires_grad_(True)
        change = measure(output_row(reference, ids), model.decode(trial))
        gradient, = torch.autograd.grad(change.sum(), trial)
        with torch.no_grad():
            tries[ids] += 1
            local_finite = gradient.isfinite().all(dim=-1) & change.isfinite()
            magnitude = gradient.square().sum(-1).clamp_min(1e-12)
            correction = ((change - .90 * limit).clamp_min(0) / magnitude)[:, None] * gradient
            step = trial - correction - start[ids]
            step = step * (length[ids] / step.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1)
            progress = (step * delta[ids]).sum(-1)
            ray_progress = ((ray[ids] - start[ids]) * delta[ids]).sum(-1)
            acceptable = local_finite & (progress >= ray_progress)
            result[ids] = torch.where(acceptable[:, None], start[ids] + step, ray[ids])
            next_change = measure(output_row(reference, ids), model.decode(result[ids]))
            passed = next_change <= limit
            accepted[ids[acceptable & passed]] = True
            active[ids[passed | ~acceptable]] = False
    result[active] = ray[active]
    return result, tries, accepted


@torch.no_grad()
def candidate_stats(model, reference, final, start, nominal_delta, base_smiles):
    decoded = model.decode(final)
    change = max_change(reference, decoded)
    move = final - start
    length = nominal_delta.norm(dim=-1).clamp_min(1e-12)
    progress = (move * nominal_delta).sum(-1) / length.square()
    observations = _inspect(decoded.harden(model.spec), model.spec)
    smiles = [r.smiles for r in observations]
    valid_starts = sum(s is not None for s in base_smiles)
    edits = sum(a is not None and b is not None and a != b for a, b in zip(base_smiles, smiles, strict=True))
    unchanged = sum(a is not None and a == b for a, b in zip(base_smiles, smiles, strict=True))
    return dict(
        tv=change.tolist(), progress=progress.tolist(),
        step_fraction=(move.norm(dim=-1) / length).tolist(),
        valid=sum(s is not None for s in smiles), valid_starts=valid_starts,
        valid_edits=edits, unchanged_valid=unchanged,
    )


def evaluate(model, start, finish, limit=.10, batch=8):
    records = {key: [] for key in ("unguarded", "halved", "refined", "projected")}
    corrected = []
    for x, y in zip(start.split(batch), finish.split(batch), strict=True):
        with torch.no_grad(), rdBase.BlockLogs():
            reference = model.decode(x)
            delta = y - x
            base_smiles = [r.smiles for r in _inspect(reference.harden(model.spec), model.spec)]
            original_change = max_change(reference, model.decode(y))
            (half, half_attempts), (refine, ray_attempts) = ray_guard(
                model, x, delta, reference, original_change, limit, refinements=3
            )
        target, tries, accepted = projected_guard(model, x, delta, reference, y, original_change, refine, limit)
        corrected.extend(accepted.tolist())
        for key, candidate, attempts in (
            ("unguarded", y, torch.ones_like(tries)), ("halved", half, half_attempts),
            ("refined", refine, ray_attempts), ("projected", target, ray_attempts + 2 * tries),
        ):
            with rdBase.BlockLogs():
                stats = candidate_stats(model, reference, candidate, x, delta, base_smiles)
            stats["attempts"] = attempts.tolist()
            records[key].append(stats)
    combined = {}
    for key, chunks in records.items():
        detail = {name: [v for d in chunks for v in d[name]]
                  for name in ("tv", "progress", "step_fraction", "attempts")}
        numerical = {name: sum(d[name] for d in chunks)
                     for name in ("valid", "valid_edits", "valid_starts", "unchanged_valid")}
        combined[key] = dict(detail=detail, **numerical)
    outliers = torch.as_tensor(combined["unguarded"]["detail"]["tv"]) > limit
    for key, value in combined.items():
        detail = value["detail"]
        value.update(
            tv=describe(detail["tv"]),
            mean_forward_progress=float(torch.tensor(detail["progress"]).mean()),
            outlier_forward_progress=float(torch.tensor(detail["progress"])[outliers].mean()) if outliers.any() else None,
            total_trial_forwards=sum(detail["attempts"]),
        )
        if key != "unguarded" and value["tv"]["maximum"] > limit + 1e-5:
            raise AssertionError("A guarded proposal exceeded its verified probability budget")
    combined["n_outliers"] = int(outliers.sum())
    combined["accepted_projections"] = sum(corrected)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cases", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prior-count", type=int, default=48)
    parser.add_argument("--config", type=Path, help="Validated by the DTU CUDA launcher")
    parser.add_argument("--momentum-log", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_model(args.checkpoint, args.device)
    model.eval().requires_grad_(False)
    cases = read_json(args.cases)["intervals"]
    a = torch.tensor([x["left"] for x in cases], device=args.device)
    b = torch.tensor([x["right"] for x in cases], device=args.device)
    small = (a - b).norm(dim=-1).le(.10)
    saved = small & torch.tensor(
        [case["group"] == "uniform" for case in cases], device=args.device)
    stress = small & torch.tensor(
        [case["group"] == "spike" for case in cases], device=args.device)
    g = torch.Generator().manual_seed(903802)
    prior = torch.randn(args.prior_count, a.shape[-1], generator=g).to(a.device)
    directions = F.normalize(torch.randn(prior.shape, generator=g), dim=-1).to(a.device)
    result = dict(checkpoint_sha256=file_sha256(args.checkpoint), limit=.10, panels={})
    inputs = [
        ("saved_small", a[saved], b[saved]), ("selected_spikes", a[stress], b[stress]),
        ("prior_0.10", prior, prior + .10 * directions), ("prior_0.25", prior, prior + .25 * directions),
    ]
    if args.momentum_log:
        with args.momentum_log.open(encoding="utf-8") as log:
            events = [json.loads(line) for line in log]
        committed = torch.tensor([row["latent"] for row in events if row["committed"]], device=args.device)
        distance = (committed[1:] - committed[:-1]).norm(dim=-1)
        short = (distance > 0) & (distance <= .10)
        inputs.append(("heldout_saved_small", committed[:-1][short], committed[1:][short]))
    for name, start, finish in inputs:
        if not len(start):
            continue
        panel = evaluate(model, start, finish)
        result["panels"][name] = panel
        print(name, panel["n_outliers"], panel["accepted_projections"], flush=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
