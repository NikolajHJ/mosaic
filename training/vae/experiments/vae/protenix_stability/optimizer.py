"""Compare four update rules at a matched budget of native scorer calls."""

import json
import math
import statistics

import torch

from latentmol.chemistry import inspect_graph
from latentmol.design.latent_protenix import evaluate_point, hard_from_graph
from latentmol.representation import RelaxedGraph
from .scaling import LatentStepPolicy, SCALED_MODES


MODES = ("fixed", "checked", "momentum", "averaged")
MOMENTUM = 0.8
PROBE_RADIUS = 0.025
TRIAL_SCALES = (1.0, 0.5, 0.25, 0.125)
MINIMUM_IMPROVEMENT = 1e-7
MINIMUM_DISPLACEMENT = 1e-6


def graph_changes(center, trial, active):
    """Compare the relaxed probabilities and argmax on the same occupied slots."""
    left, right = torch.triu_indices(active.numel(), active.numel(), 1, device=active.device)
    occupied = active[left] & active[right]
    left, right = left[occupied], right[occupied]
    result = {}
    for name in ("atoms", "charges", "bonds"):
        before, after = getattr(center, name)[0], getattr(trial, name)[0]
        if name == "bonds":
            before, after = before[left, right], after[left, right]
        else:
            before, after = before[active], after[active]
        variation = 0.5 * (after - before).abs().sum(-1)
        result[name] = dict(
            mean_tv=float(variation.mean()) if variation.numel() else 0.,
            max_tv=float(variation.max()) if variation.numel() else 0.,
            argmax_edits=int((before.argmax(-1) != after.argmax(-1)).sum()),
        )
    return result


def _summary_changes(values):
    changes = [b - a for a, b in zip(values, values[1:])]
    if not changes:
        return dict(net=0., uphill_fraction=None, largest_increase=None, p95_abs_change=None)
    return dict(net=values[-1] - values[0],
                uphill_fraction=sum(change > MINIMUM_IMPROVEMENT for change in changes) / len(changes),
                largest_increase=max(0., max(changes)),
                p95_abs_change=sorted(map(abs, changes))[int(.95 * (len(changes) - 1))])


def _displacement(gradient, design):
    scaled = -design.learning_rate * gradient
    norm = float(scaled.norm())
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite latent displacement")
    factor = min(1., design.max_step_norm / norm) if norm else 1.
    return scaled * factor, factor


def run_arm(model, scorer, design, start, mode, *, budget, seed, log, scaling=None, step_guard=None):
    """Count every scored point, including probes and rejected trials.

    Momentum averages past gradients. Nearby averaging combines the center
    gradient with an antithetic pair under one repair target. Checked steps
    backtrack under the center's target and protect valid centers. Acceptance
    from an invalid center refreshes the repair target before the next step.
    """
    if (mode not in MODES + SCALED_MODES + ("feature_guard",) or (mode in SCALED_MODES and scaling is None)
            or type(budget) is not int or budget < 4
            or design.noise_initial != 0 or design.temperature_initial != design.temperature_final
            or design.chemistry_initial != design.chemistry_final
            or design.exchange_guidance is not None or design.preservation_guidance is not None
            or (step_guard is not None and mode != "fixed")):
        raise ValueError("Require a named policy, at least four calls, and fixed noise-free objectives")
    point = start["latent"].detach().clone()
    active = start["active"]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    attempts = calls = proposals = capped = 0
    committed = []
    velocity = None
    policy = None
    if mode in SCALED_MODES:
        policy = LatentStepPolicy(mode, scaling, learning_rate=design.learning_rate,
                                  max_step_norm=design.max_step_norm)
    pending = None
    guard_info = None
    guard_checks = shortened = 0
    corrected = guard_vjps = 0
    search_scale = 1.
    termination = "budget_exhausted"

    def evaluate(z, target_bundle=None):
        nonlocal calls
        if calls >= budget:
            raise RuntimeError("Native scorer budget exhausted")
        calls += 1
        result = evaluate_point(model, scorer, z, active, design, attempts, target_bundle=target_bundle)
        result["target_held"] = target_bundle is not None
        graph = result["graph"]
        result["graph"] = RelaxedGraph(graph.atoms.detach(), graph.charges.detach(), graph.bonds.detach())
        hard = hard_from_graph(graph)
        observed = inspect_graph(hard.atoms[0], hard.charges[0], hard.bonds[0], model.spec)
        result["observed"] = dict(valid=observed.smiles is not None, smiles=observed.smiles,
                                  failure=observed.failure_reason)
        contact, chemistry = float(result["binding"]), float(result["chemistry"])
        result["losses"] = dict(contact=contact, chemistry=chemistry,
                                total=contact + result["schedule"]["chemistry_weight"] * chemistry)
        return result

    def record(value, phase, *, center=None, selected=False, scale=None, bound_factor=None):
        delta = None if center is None else {
            key: val - center["losses"][key] for key, val in value["losses"].items()
        }
        row = dict(
            call=calls,
            attempt=attempts,
            phase=phase,
            committed=selected,
            **value["losses"],
            **value["observed"],
            gradient_norms=value["gradient_norms"],
            target_sha256=value["repair_detail"].get("target_sha256"),
            target_held=value["target_held"],
            repair_status=value["repair"].get("status"),
            displacement=0. if center is None else float((value["point"] - center["point"]).norm()),
            graph_change=None if center is None else graph_changes(center["graph"], value["graph"], active),
            loss_change=delta,
            scale=scale,
            bound_factor=bound_factor,
            latent=value["point"].flatten().cpu().tolist(),
        )
        if scaling is not None and center is not None:
            move = value["point"] - center["point"]
            predictions = {key: float((grad * move).sum()) for key, grad in
                           (("contact", center["binding_gradient"]), ("total", center["gradient"]))}
            row["predicted_change"] = predictions
            row["actual_minus_predicted"] = {key: delta[key] - pred for key, pred in predictions.items()}
            row["center_target_sha256"] = center["repair_detail"].get("target_sha256")
            row["target_changed"] = row["center_target_sha256"] != row["target_sha256"]
            row["optimizer"] = pending.diagnostics if pending is not None else None
        if mode == "feature_guard" and guard_info is not None:
            row["feature_guard"] = guard_info
        if step_guard is not None and guard_info is not None:
            row["probability_guard"] = guard_info
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        if selected:
            committed.append(row)

    center = evaluate(point)
    record(center, "initial", selected=True)
    while calls < budget:
        attempts += 1
        gradient = center["gradient"]
        if mode == "momentum":
            velocity = gradient if velocity is None else MOMENTUM * velocity + (1. - MOMENTUM) * gradient
            gradient = velocity
        elif mode == "averaged":
            perturbation = torch.randn(point.shape, generator=generator, dtype=point.dtype).to(point)
            perturbation *= PROBE_RADIUS / perturbation.norm().clamp_min(1e-12)
            estimates = [gradient]
            for sign in (1, -1):
                if calls == budget:
                    break
                nearby = evaluate(center["point"] + sign * perturbation, center["target_bundle"])
                estimates.append(nearby["gradient"])
                record(nearby, "neighbor_plus" if sign == 1 else "neighbor_minus", center=center)
            if calls == budget:
                break
            gradient = torch.stack(estimates).mean(0)
        if policy is not None:
            pending = policy.propose(gradient)
            displacement = pending.displacement
            bound = pending.diagnostics["displacement_cap_factor"]
        else:
            displacement, bound = _displacement(gradient, design)

        if mode not in ("checked", "checked_adam"):
            trial_scale = 1.
            if step_guard is not None:
                displacement, guard_info = step_guard(
                    model, center, displacement, active, center["schedule"]["temperature"])
                guard_checks += guard_info["decoder_forwards"]
                shortened += int(guard_info["exceeded"])
                corrected += int(guard_info["correction_accepted"])
                guard_vjps += guard_info["correction_vjps"]
                if float(displacement.norm()) < MINIMUM_DISPLACEMENT:
                    termination = "probability_guard_stalled"
                    break
            if mode == "feature_guard":
                from .feature_guard import restrict_feature_change
                displacement, guard_info = restrict_feature_change(
                    model, center, displacement, active, center["schedule"]["temperature"])
                guard_checks += guard_info["decoder_evaluations"]
                if displacement is None:
                    termination = "feature_guard_stalled"
                    break
                trial_scale = guard_info["scale"]
                shortened += int(trial_scale < 1.)
            proposals += 1
            capped += int(bound < 1.)
            next_state = evaluate(center["point"] + displacement)
            record(next_state, "proposal", center=center, selected=True, scale=trial_scale, bound_factor=bound)
            if policy is not None:
                policy.commit(pending)
            center = next_state
            continue

        if search_scale * float(displacement.norm()) < MINIMUM_DISPLACEMENT:
            termination = "stalled_no_resolvable_displacement"
            break
        accepted = False
        for multiplier in TRIAL_SCALES:
            # Reserve one call to refresh a target after leaving an invalid center.
            if calls >= budget - int(not center["observed"]["valid"]):
                break
            scale = search_scale * multiplier
            proposals += 1
            capped += int(bound < 1.)
            trial = evaluate(center["point"] + scale * displacement, center["target_bundle"])
            improved = trial["losses"]["total"] < center["losses"]["total"] - MINIMUM_IMPROVEMENT
            acceptable = improved and (trial["observed"]["valid"] or not center["observed"]["valid"])
            refresh = acceptable and not center["observed"]["valid"]
            record(trial, "trial", center=center, selected=acceptable and not refresh,
                   scale=scale, bound_factor=bound)
            if acceptable:
                accepted = True
                if policy is not None:
                    policy.commit(pending)
                search_scale = min(1., 1.5 * scale)
                if refresh:
                    refreshed = evaluate(trial["point"])
                    record(refreshed, "accepted_refresh", center=center, selected=True,
                           scale=scale, bound_factor=bound)
                    center = refreshed
                else:
                    center = trial
                break
        if not accepted:
            # A deterministic retry at the same point would otherwise replay
            # the exact rejected ladder. Probe strictly smaller steps instead.
            search_scale *= .5 * TRIAL_SCALES[-1]
        if not center["observed"]["valid"] and calls == budget - 1:
            scale = search_scale * TRIAL_SCALES[-1]
            final_trial = evaluate(center["point"] + scale * displacement, center["target_bundle"])
            proposals += 1
            capped += int(bound < 1.)
            record(final_trial, "budget_final_trial", center=center, scale=scale, bound_factor=bound)

    valid = [row for row in committed if row["valid"]]
    identities = {row["smiles"] for row in valid}
    initial_smiles = committed[0]["smiles"]
    step_sizes = [row["displacement"] for row in committed[1:]]
    best = min(valid, key=lambda row: row["contact"], default=None)
    result = dict(mode=mode, calls=calls, budget=budget, termination=termination, attempts=attempts,
                proposals=proposals, capped_proposals=capped,
                committed_updates=len(committed) - 1, valid_states=len(valid),
                distinct_valid_committed=len(identities),
                distinct_valid_edits=len(identities - {initial_smiles}),
                initial={k: committed[0][k] for k in ("contact", "total", "valid", "smiles")},
                endpoint={k: committed[-1][k] for k in ("call", "contact", "total", "valid", "smiles")},
                best_valid_contact=None if best is None else best["contact"],
                best_valid_state=None if best is None else {k: best[k] for k in ("call", "smiles", "contact")},
                contact=_summary_changes([row["contact"] for row in committed]),
                total=_summary_changes([row["total"] for row in committed]),
                median_displacement=statistics.median(step_sizes) if step_sizes else None)
    if policy is not None:
        proposed = [row["optimizer"] for row in committed[1:]]
        result["optimizer"] = dict(committed_moment_updates=policy.step if mode != "clipped" else 0,
                                   effective_lr=policy.learning_rate,
                                   committed_input_clips=sum(row["clip_factor"] < 1 for row in proposed))
    if mode == "feature_guard":
        result["feature_guard"] = dict(decoder_evaluations=guard_checks, shortened_proposals=shortened,
                                       last_check=guard_info)
    if step_guard is not None:
        result["probability_guard"] = dict(decoder_forwards=guard_checks, outliers=shortened,
                                           accepted_corrections=corrected, decoder_vjps=guard_vjps)
    return result
