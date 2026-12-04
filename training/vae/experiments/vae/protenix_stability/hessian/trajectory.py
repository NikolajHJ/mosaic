"""A fresh full Hessian at each iteration and a paired backtracked SGD control."""

import argparse
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch

from latentmol.design.latent_protenix import LatentDesignConfig, _model_identity, evaluate_point, hard_from_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import file_sha256, write_json
from latentmol.guidance.mosaic_protenix import MosaicProtenixScorer
from experiments.vae.protenix_stability.replay import _observe
from .one_update import BLOCK_SHA, FOUNDER, NO_REPAIR, SCALES, STEP, losses
from .curvature import PROPORTIONAL_EIGEN_FLOOR, alternative_direction, dense_hessian, newton_direction


ARMS = ("hessian", "gradient")
UPDATES = 500


def trial_ladder(z, direction, gradient, symmetric, center_loss, evaluate_trial, *, relaxed_only=False, rank_trial=None):
    trials = []
    eligible = []
    for scale in SCALES:
        point = (z + scale * direction).astype(np.float32)
        delta = point.astype(np.float64) - z
        if not np.any(delta):
            break
        candidate, obs, terms = evaluate_trial(point)
        change = terms["total"] - center_loss
        linear = float(gradient @ delta)
        prediction = linear if symmetric is None else float(linear + .5 * delta @ symmetric @ delta)
        accepted = change < -1e-7 and (relaxed_only or (obs["valid"] and prediction < 0.))
        trials.append(dict(scale=scale, step_norm=float(np.linalg.norm(delta)), actual=change,
                           linear=linear, predicted=prediction, accepted=accepted, **terms, **obs))
        if accepted:
            if rank_trial is None:
                return trials, point, candidate
            score = rank_trial(candidate) if obs["valid"] else None
            trials[-1].update(accepted=False, eligible=True, hard_trial=score)
            eligible.append((float("inf") if score is None else score, len(trials)-1, point, candidate))
        if eligible and len(trials) >= 4:
            break
    if eligible:
        _, index, point, candidate = min(eligible, key=lambda item: item[:2])
        trials[index]["accepted"] = True
        return trials, point, candidate
    return trials, z, None


def read_state(path):
    return json.loads(path.read_bytes())


def initial_state(model, design, scorer, z, active, saved_labels, indices, *, expected_smiles=FOUNDER):
    evaluation = evaluate_point(model, scorer, torch.from_numpy(z).reshape(1, 256), active, design, 0)
    hard = hard_from_graph(evaluation["graph"])
    reconstructed = (hard.atoms[0].numpy(), hard.charges[0].numpy(), hard.bonds[0].numpy()[indices])
    if not all(np.array_equal(a, b) for a, b in zip(reconstructed, saved_labels)):
        raise ValueError("Replayed founder labels differ")
    obs = _observe(evaluation["graph"], None, active, model.spec)
    if not obs["valid"] or obs["smiles"] != expected_smiles or losses(evaluation)["chemistry"] != 0.:
        raise ValueError("Invalid or changed founder")
    with torch.no_grad():
        hard_loss = float(scorer(hard.to_relaxed(model.spec))[0])
    return dict(step=0, **losses(evaluation), **obs, hard_contact=hard_loss, latent=z.tolist(),
                next_radius=design.max_step_norm, accepted_updates=0)


def check_model(model, expected):
    if _model_identity(model) != expected or any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise RuntimeError("Frozen VAE changed")


def one_iteration(name, previous, step, model, scorer, active, design, segment, *,
                  rates=None, krylov_rank=None, hessian_proposal="damped", batch_dense=False,
                  evaluate_trials=None, check_budget=None, save_matrix=True, batch_width=4, direction_provider=None,
                  evaluate_center=None, probe_transform=None, derivative_scale=1., evaluate_probe_batch=None, rank_trial=None):
    if evaluate_probe_batch is not None and (batch_width < 2 or probe_transform is not None):
        raise ValueError("Custom batched probes require an untransformed batch")
    if probe_transform is not None and (batch_width < 2 or hessian_proposal != "block-krylov16"):
        raise ValueError("Transformed probes require batched block Newton")
    if derivative_scale != 1. and (rates is None or hessian_proposal != "block-krylov16" or
                                   direction_provider is not None or not np.isfinite(derivative_scale)
                                   or derivative_scale <= 0):
        raise ValueError("Derivative scaling requires proportional block Newton or SGD")
    t0 = time.monotonic()
    calls = Counter()
    z = np.asarray(previous["latent"], dtype=np.float32)
    radius = previous["next_radius"]

    def evaluate(point, phase, target=None):
        if check_budget is not None:
            check_budget()
        calls[phase] += 1
        return evaluate_point(model, scorer, torch.from_numpy(point).reshape(1, 256), active,
                              design, step - 1, target_bundle=target)

    if evaluate_center is None:
        center = evaluate(z, "center", NO_REPAIR if rates is not None else None)
    else:
        calls["center"] += 1
        center = evaluate_center(z, step - 1)
    target = center["target_bundle"]
    if target[0] is not None or (rates is None and center["repair"]["status"] != "already_valid"):
        raise ValueError("A committed state lost hard validity")
    center_loss = losses(center)["total"]
    gradient = center["gradient"].flatten().numpy().astype(np.float64)
    norm = float(np.linalg.norm(gradient))
    if not np.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite latent gradient")
    build_start = time.monotonic()
    matrix = None
    diagnostics = {}

    def probe(point):
        value = evaluate(point, "probes", target)
        return value["gradient"].flatten().numpy(), losses(value)["total"]

    def probe_batch(points):
        if batch_width == 1:
            yield from map(probe, points)
            return

        from .approximate import batch_scorer

        for offset in range(0, len(points), batch_width):
            if check_budget is not None:
                check_budget()
            group = points[offset:offset + batch_width]
            calls["probes"] += len(group)
            if evaluate_probe_batch is not None:
                yield from evaluate_probe_batch(group)
                continue
            yield from batch_scorer(model, scorer, active, group, temperature=center["schedule"]["temperature"],
                                    transform=probe_transform)

    if direction_provider is not None:
        direction, matrix, diagnostics = direction_provider(z, gradient, probe_batch)
        solve_start = build_start + diagnostics.get("curvature_construction_seconds", 0.)
    elif name == "hessian":
        def progress(n):
            if n in (1, 128, 256) and (step < 3 or step % 25 == 0):
                print(f"step {step}, Hessian columns {n}/256", flush=True)

        if krylov_rank is not None or hessian_proposal == "block-krylov16":
            from .approximate import block_krylov16, finite_difference_subspace
            if hessian_proposal == "block-krylov16":
                basis, raw, probes = block_krylov16(z, gradient, probe_batch, STEP)
            else:
                basis, raw, probes = finite_difference_subspace(z, gradient, probe, STEP, krylov_rank)
            solve_start = time.monotonic()
            subgradient = basis.T @ gradient
            if basis.shape[1]:
                if rates is None:
                    step_in_basis, projected, spectrum, diagnostics = newton_direction(raw, subgradient, radius)
                else:
                    # A common scalar leaves the Krylov span unchanged. Apply it before damping,
                    # then return the prediction matrix to the line search's original loss units.
                    step_in_basis, projected, spectrum, diagnostics = newton_direction(
                        raw * derivative_scale, subgradient * derivative_scale, None,
                        minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)
                    projected = projected / derivative_scale
                direction = basis @ step_in_basis
                matrix = basis @ projected @ basis.T
            else:
                direction, spectrum = np.zeros_like(gradient), np.empty(0)
            diagnostics["krylov_rank"] = basis.shape[1]
            if hessian_proposal == "block-krylov16":
                diagnostics.update(block_restarts=probes["block_restarts"], probe_batches=calls["probes"] // batch_width)
            probes["basis"] = basis
            derivative = subgradient
            fd_name = "directional_loss_fd_relative_gradient_error"
        else:
            def batched_probes(points):
                while group := list(islice(points, batch_width)):
                    yield from probe_batch(group)

            raw, probes = dense_hessian(z, probe, STEP, progress, evaluate_many=batched_probes if batch_dense else None)
            solve_start = time.monotonic()
            if rates is None:
                direction, matrix, spectrum, diagnostics = newton_direction(raw, gradient, radius)
            elif hessian_proposal == "damped":
                direction, matrix, spectrum, diagnostics = newton_direction(
                    raw, gradient, radius=None, minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR)
            else:
                direction, matrix, spectrum, diagnostics = alternative_direction(raw, gradient, radius, hessian_proposal)
            derivative = gradient
            fd_name = "coordinate_loss_fd_relative_gradient_error"
        widths = np.diff(probes["offsets"], axis=1).ravel()
        fd_grad = np.diff(probes["probe_losses"], axis=1).ravel() / widths
        diagnostics[fd_name] = float(np.linalg.norm(fd_grad - derivative) / norm) if norm else None
    else:
        solve_start = time.monotonic()
        direction = -gradient * derivative_scale
        if rates is None and norm:
            direction *= min(design.learning_rate, radius / norm)
    if rates is not None:
        learning_rate = None if hessian_proposal == "trust-region" else rates[name]
        if learning_rate is not None:
            direction *= learning_rate
        proposal_norm = float(np.linalg.norm(direction))
        if not np.isfinite(proposal_norm):
            raise FloatingPointError("Nonfinite learning-rate-scaled proposal")
        if proposal_norm > radius:
            direction *= radius / proposal_norm
    trial_start = time.monotonic()

    def evaluate_trial(point):
        if evaluate_trials is None:
            value = evaluate(point, "trial", target)
        else:
            if check_budget is not None:
                check_budget()
            calls["trial"] += 1
            value = evaluate_trials(point, center["schedule"])
        return value, _observe(value["graph"], center["graph"], active, model.spec), losses(value)

    trials, point, selected = trial_ladder(
        z, direction, gradient, matrix, center_loss, evaluate_trial, relaxed_only=rates is not None, rank_trial=rank_trial)
    trial_end = time.monotonic()
    value = center if selected is None else selected
    obs = _observe(value["graph"], center["graph"], active, model.spec)
    hard_score = previous["hard_contact"] if rates is None else None
    if rates is None and any(obs["hard_changes_from_previous"].values()):
        with torch.no_grad():
            calls["hard"] += 1
            hard_score = float(scorer(hard_from_graph(value["graph"]).to_relaxed(model.spec))[0])
    # Both arms shorten the next solve after a fully rejected ladder. This can change
    # the Newton direction as well as its length. Successful moves regrow the radius.
    accepted = selected is not None
    next_radius = min(design.max_step_norm, 2 * radius) if accepted else max(1e-6, radius / 4)
    record = dict(arm=name, step=step, job=os.environ["LSB_JOBID"], accepted=accepted,
                  accepted_updates=previous["accepted_updates"] + int(accepted),
                  center_loss=center_loss, center_replay_delta=center_loss - previous["total"],
                  **losses(value), **obs, hard_contact=hard_score, latent=point.tolist(),
                  gradient_norm=norm, nominal_step_norm=float(np.linalg.norm(direction)),
                  radius=radius, next_radius=next_radius, trials=trials, calls=dict(calls),
                  diagnostics=diagnostics)
    if rates is not None:
        record.update(learning_rate=learning_rate, unclipped_step_norm=proposal_norm, clipped=proposal_norm > radius)
    if name == "hessian" and direction_provider is None:
        expected_probes = 2 * diagnostics.get("krylov_rank", len(z))
        if calls["probes"] != expected_probes:
            raise RuntimeError("Incomplete Hessian probing")
        if save_matrix:
            path = segment / f"hessian-{step:04d}.npz"
            with path.open("xb") as output:
                matrix_key = "projected_hessian_raw" if "krylov_rank" in diagnostics else "hessian_raw"
                np.savez_compressed(output, z=z, **{matrix_key: raw}, eigenvalues=spectrum,
                                    direction=direction, gradient=gradient, endpoint=point, **probes)
            record["matrix_file"] = str(path.relative_to(segment.parent.parent))
            record["matrix_sha256"] = file_sha256(path)
    if direction_provider is not None and "curvature_rebuilt" in diagnostics:
        expected_probes = 2 * diagnostics["krylov_rank"] if diagnostics["curvature_rebuilt"] else 0
        if calls["probes"] != expected_probes:
            raise RuntimeError("Unexpected reused-curvature probe count")
    record["seconds"] = dict(center=build_start-t0, construction=solve_start-build_start,
                             solve=trial_start-solve_start, trials=trial_end-trial_start,
                             total=time.monotonic()-t0)
    return record


def independent_steps(out, state, model, scorer, active, design, segment, before, *,
                      updates=UPDATES, rates=None, krylov_rank=None, hessian_proposal="damped", arms=ARMS):
    current = {}
    for arm in arms:
        directory = out / arm
        directory.mkdir(exist_ok=True)
        records = sorted(directory.glob("step-*.json"))
        if len(records) > updates or [p.name for p in records] != [f"step-{i:04d}.json" for i in range(1, len(records)+1)]:
            raise ValueError("Gap in committed history")
        current[arm] = read_state(records[-1]) if records else state
    for step in range(min(row["step"] for row in current.values()) + 1, updates + 1):
        for arm in arms:
            if current[arm]["step"] >= step:
                continue
            row = one_iteration(arm, current[arm], step, model, scorer, active, design, segment,
                                rates=rates, krylov_rank=krylov_rank, hessian_proposal=hessian_proposal)
            path = out / arm / f"step-{step:04d}.json"
            if path.exists():
                raise FileExistsError(path)
            write_json(path, row)
            current[arm] = row
            hard = f"hard={row['hard_contact']:.8f}, " if rates is None else ""
            print(f"{arm} {step}/{updates}, moved={row['accepted']}, "
                  f"moves={row['accepted_updates']}, loss={row['total']:.8f}, "
                  f"{hard}sec={row['seconds']['total']:.1f}", flush=True)
        if step % 50 == 0:
            check_model(model, before)
    return current


def run(args):
    out = args.output
    job = os.environ["LSB_JOBID"]
    block_sha, expected_smiles, start_seed = BLOCK_SHA, FOUNDER, 17
    panel_path = getattr(args, "initialization_panel", None)
    founder_index = getattr(args, "initialization_index", None)
    krylov_rank = getattr(args, "krylov_rank", None)
    batched_vjp = getattr(args, "batched_vjp", False)
    if krylov_rank is not None and (not panel_path or not 1 <= krylov_rank <= 256):
        raise ValueError("Select a valid Krylov rank for an independent initialization panel")
    if batched_vjp and krylov_rank is None:
        raise ValueError("The batched native gradient mode requires a Krylov panel")
    if bool(panel_path) != (founder_index is not None):
        raise ValueError("Select an index from the initialization panel")
    if panel_path:
        panel = read_state(panel_path)
        if (not 1 <= founder_index <= len(panel["cases"]) or panel["reference_block_sha256"] != BLOCK_SHA
                or type(panel["updates"]) is not int or panel["updates"] <= 0):
            raise ValueError("Unexpected initialization panel")
        case = panel["cases"][founder_index-1]
        if case["index"] != founder_index or case["block"] != args.block.name:
            raise ValueError("Unexpected initialization block")
        block_sha, expected_smiles, start_seed = case["block_sha256"], case["smiles"], case["seed"]
    if (not job.isdigit() or file_sha256(args.block) != block_sha or file_sha256(args.plan) != args.plan_sha256):
        raise ValueError("Unexpected job, plan or saved latent block")
    plan = read_state(args.plan)
    if file_sha256(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Unexpected checkpoint")
    if panel_path and panel["checkpoint_sha256"] != plan["checkpoint_sha256"]:
        raise ValueError("Initialization panel used a different checkpoint")
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, "cpu")
    model.eval().requires_grad_(False)
    if checkpoint["continuation"]["updates"] != 633116 or model.config.latent != 256:
        raise ValueError("Unexpected model or latent shape")
    before = _model_identity(model)
    design = LatentDesignConfig(**read_state(args.design)["design"])
    with np.load(args.block, allow_pickle=False) as data:
        z = data["latent"][0].copy()
        saved = [data[k][0].copy() for k in ("atoms", "charges", "bonds_upper")]
        indices = (data["upper_left"].copy(), data["upper_right"].copy())
        if data["steps"][0] != 0 or z.shape != (256,) or z.dtype != np.float32:
            raise ValueError("Unexpected saved state")
    active = torch.from_numpy(saved[0] != 0)
    if int(active.sum()) != 25 or (panel_path and active.nonzero().flatten().tolist() != case["active_slots"]):
        raise ValueError("Unexpected occupied slot count")
    segment = out / "segments" / job
    segment.mkdir(parents=True, exist_ok=False)
    matched = args.equal_length_panel is not None
    fixed = getattr(args, "fixed_length", None) is not None
    rate_plan_path = getattr(args, "rate_plan", None)
    backtracked_path = getattr(args, "backtracked_rate_plan", None)
    if panel_path and (matched or fixed or rate_plan_path):
        raise ValueError("The initialization panel requires independent backtracking")
    if backtracked_path and (matched or fixed or rate_plan_path or krylov_rank is not None):
        raise ValueError("Backtracked rate plan requires independent full-Hessian and SGD arms")
    backtracked = read_state(backtracked_path) if backtracked_path else None
    hessian_proposal = getattr(args, "hessian_proposal", "damped")
    gradient_only = getattr(args, "gradient_only_batch_four", False)
    pair_block_sgd = getattr(args, "pair_block_sgd", False)
    if gradient_only and (not backtracked or hessian_proposal != "damped" or batched_vjp):
        raise ValueError("The width-four SGD baseline requires an independent backtracked plan")
    if pair_block_sgd and (not backtracked or not panel_path or hessian_proposal != "block-krylov16"):
        raise ValueError("The paired rank-16 baseline requires a backtracked plan and saved founder")
    arms = ARMS
    if gradient_only:
        arms = ("gradient",)
    elif hessian_proposal != "damped" and not pair_block_sgd:
        arms = ("hessian",)
    if hessian_proposal != "damped" and (not backtracked or (not panel_path and hessian_proposal != "block-krylov16")):
        raise ValueError("Alternative Hessian proposals require a backtracked plan and a saved founder")
    rates = None
    if backtracked_path:
        lr = backtracked["learning_rates"]
        if (type(backtracked["updates"]) is not int or backtracked["updates"] <= 0
                or set(lr) != set(ARMS) or not all(np.isfinite(v) and v > 0 for v in lr.values())
                or design.max_step_norm != backtracked["maximum_step_norm"]):
            raise ValueError("Unexpected backtracked rate plan")
    if fixed or rate_plan_path:
        from . import fixed_length
        if matched or (fixed and (rate_plan_path or args.fixed_length not in fixed_length.LENGTHS)):
            raise ValueError("Unexpected fixed-length sweep configuration")
    if rate_plan_path:
        rate_plan = read_state(rate_plan_path)
        index = int(os.environ["LSB_JOBINDEX"])
        if (not 1 <= index <= len(rate_plan["rates"]) or type(rate_plan["updates"]) is not int
                or rate_plan["updates"] <= 0
                or rate_plan["fd_step"] != STEP or rate_plan["trust_radius"] is not None
                or rate_plan["minimum_eigenvalue"] != fixed_length.PROPORTIONAL_EIGEN_FLOOR):
            raise ValueError("Learning-rate calibration differs from worker configuration")
        rates = rate_plan["rates"][index-1]
        if set(rates) != set(ARMS) or not all(np.isfinite(v) and v>0 for v in rates.values()):
            raise ValueError("Invalid calibrated pair")
    if matched != (args.panel_matrices is not None):
        raise ValueError("Specify both the paired study panel and its saved matrix directory")
    worker_args = ([__package__ + ".batch_native", "--batched-scalar"] if batched_vjp
                   else ["latentmol.guidance.mosaic_protenix_worker"])
    if hessian_proposal == "block-krylov16" or gradient_only:
        worker_args = [__package__ + ".batch_native", "--batched-scalar-four"]
    with MosaicProtenixScorer(model.spec, active, command=[plan["mosaic_python"], "-m", *worker_args],
            config=read_state(args.native),
            stderr_path=segment / "native.log", startup_timeout=480, timeout=300) as scorer:
        identity = dict(archive="3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc",
                        source=args.source_sha256, block=block_sha, plan=args.plan_sha256,
                        checkpoint=plan["checkpoint_sha256"], vae=before, native=scorer.identity,
                        design=read_state(args.design)["design"], method="fresh-centered-fd-with-valid-backtracking",
                        coordinate_step=STEP, scales=SCALES, updates=UPDATES)
        if panel_path:
            identity.update(updates=panel["updates"], initialization_panel_sha256=file_sha256(panel_path),
                            initialization_seed=start_seed, initialization_case=founder_index)
        if krylov_rank is not None:
            identity.update(method="fresh-krylov-with-valid-backtracking", krylov_rank=krylov_rank)
        if batched_vjp:
            identity.update(native_gradient_mode="batch2-duplicate", native_batch_width=2)
        if matched:
            from . import paired
            identity.update(method="joint-equal-displacement-backtracking", updates=paired.UPDATES,
                            relative_length_tolerance=paired.REL_TOL,
                            panel=file_sha256(args.equal_length_panel))
        if fixed:
            identity.update(method="fixed-length-relaxed-contact", updates=fixed_length.UPDATES,
                            requested_length=args.fixed_length, direction_solve_radius=design.max_step_norm,
                            relative_length_tolerance=fixed_length.REL_TOL, objective="relaxed_contact_only",
                            scales=[1.], backtracking=False, validity_gate=False, repair_target=False)
        if rates:
            identity.update(method=rate_plan["method"], updates=rate_plan["updates"], learning_rates=rates,
                            calibration_sha256=file_sha256(rate_plan_path), objective="relaxed_contact_only",
                            minimum_eigenvalue=rate_plan["minimum_eigenvalue"], trust_radius=None, scales=[1.],
                            backtracking=False, validity_gate=False, repair_target=False)
        if backtracked:
            identity.update(method="proportional-clipped-backtracking", updates=backtracked["updates"],
                            learning_rates=backtracked["learning_rates"], objective="relaxed_contact_only",
                            rate_plan_sha256=file_sha256(backtracked_path), trust_radius=design.max_step_norm,
                            minimum_eigenvalue=PROPORTIONAL_EIGEN_FLOOR, backtracking=True,
                            validity_gate=False, repair_target=False)
        if hessian_proposal != "damped":
            identity.update(hessian_proposal=hessian_proposal, arms=list(arms),
                            hessian_step_scale=1. if hessian_proposal == "trust-region" else lr["hessian"])
        if hessian_proposal == "block-krylov16":
            from .approximate import BLOCK_SEED
            identity.update(krylov_rank=16, krylov_block_size=4, starting_block_rng=BLOCK_SEED,
                            native_batch_width=4, native_gradient_mode="distinct-probes-duplicated-center-and-trials")
        if gradient_only:
            identity.update(arms=list(arms), native_batch_width=4, native_gradient_mode="batch4-duplicate")
        contract = out / "contract.json"
        if contract.exists() and read_state(contract) != identity:
            raise ValueError("Run inputs differ from saved contract")
        if not contract.exists():
            write_json(contract, identity)
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,memory.total,compute_mode",
                                       "--format=csv,noheader"], text=True).splitlines()
        write_json(segment / "hardware.json", dict(host=socket.gethostname(), devices=scorer.devices, gpu=gpu))
        state = initial_state(model, design, scorer, z, active, saved, indices, expected_smiles=expected_smiles)
        write_json(segment / "founder.json", dict(state, native_calls=2))
        if not (out / "founder.json").exists():
            write_json(out / "founder.json", state)
        if fixed or rates:
            current = fixed_length.run_fixed(args, state, model, scorer, active, design, segment,
                                             lambda: check_model(model, before), rates=rates, updates=identity["updates"])
        elif matched:
            current = paired.run_pairs(args, state, model, scorer, active, design, segment,
                                       lambda: check_model(model, before))
        else:
            current = independent_steps(
                out, state, model, scorer, active, design, segment, before, updates=identity["updates"],
                rates=backtracked["learning_rates"] if backtracked else None, krylov_rank=krylov_rank,
                hessian_proposal=hessian_proposal, arms=arms)
        check_model(model, before)
    write_json(segment / "finished.json", dict(native_shutdown=scorer.shutdown_status,
               updates={k:v["step"] for k,v in current.items()}))
    if fixed or rates or backtracked:
        return
    candidates = []
    paired_rows = [read_state(p)["arms"] for p in sorted((out / "pairs").glob("step-*.json"))] if matched else []
    for arm in ARMS:
        rows = ([row[arm] for row in paired_rows] if matched else
                [read_state(path) for path in sorted((out / arm).glob("step-*.json"))])
        best = min([state, *rows], key=lambda r: r["hard_contact"])
        for role, row in (("initial", state), ("endpoint", rows[-1]), ("best_hard", best)):
            candidates.append(dict(start=f"seed{start_seed}", arm=arm, role=role, smiles=row["smiles"], step=row["step"]))
    write_json(segment / "fresh-candidates.json", dict(candidates=candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "block", "checkpoint", "native", "design", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--equal-length-panel", type=Path)
    parser.add_argument("--panel-matrices", type=Path)
    parser.add_argument("--fixed-length", type=float)
    parser.add_argument("--rate-plan", type=Path)
    parser.add_argument("--backtracked-rate-plan", type=Path)
    parser.add_argument("--initialization-panel", type=Path)
    parser.add_argument("--initialization-index", type=int)
    parser.add_argument("--hessian-proposal", choices=("damped", "saddle-free", "trust-region", "block-krylov16"),
                        default="damped")
    parser.add_argument("--krylov-rank", type=int)
    parser.add_argument("--batched-vjp", action="store_true")
    parser.add_argument("--gradient-only-batch-four", action="store_true")
    parser.add_argument("--pair-block-sgd", action="store_true")
    run(parser.parse_args())
