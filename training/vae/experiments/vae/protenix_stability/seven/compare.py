"""Compare subsets of the seven native scores on the same saved movements."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .records import MODELS, key, panel_points
from .balance import LOCAL_RELATIVE_FLOOR, fixed_weights, local_weights, norms_report


def weighted_change(weights, individual_deltas):
    """Use one set of weights across the two endpoints of each saved step."""
    weights = np.asarray(weights)
    if weights.ndim == 1:
        return weights @ individual_deltas
    if weights.shape != individual_deltas.shape:
        raise ValueError("Require one left-anchored weight per model and step")
    return (weights * individual_deltas).sum(axis=0)


def summary(delta, prediction, *, fixed_objective=True):
    stats = dict(n=len(delta), p95_abs=float(np.quantile(abs(delta), .95)),
                 max_uphill=float(max(0., delta.max())), uphill=int((delta > 1e-6).sum()),
                 p95_first_order_error=float(np.quantile(abs(delta - prediction), .95)))
    if fixed_objective:
        stats["sum_delta"] = float(delta.sum())
    return stats


def step_comparison(norms, calibration_medians, fixed, deltas, slopes, groups):
    """Compare locally balanced steps with an equal-budget, scale-only control."""
    weights, resolved = local_weights(norms, calibration_medians, fixed)
    used = resolved.all(axis=0)
    balanced_norms = weights * norms
    if used.any() and not np.allclose(balanced_norms[:, used], balanced_norms[:1, used], rtol=1e-10, atol=0):
        raise ArithmeticError("Per-step latent-gradient balance failed")
    fixed_norms = fixed[:, None] * norms
    gross = fixed_norms.sum(axis=0)
    # Give the fixed mixture the same total individual gradient budget as the
    # locally balanced one. This isolates the effect of redistributing weights.
    control_scale = np.divide(balanced_norms.sum(axis=0), gross, out=np.zeros_like(gross), where=gross > 0)
    change, prediction = weighted_change(weights, deltas), weighted_change(weights, slopes)
    control_change = control_scale * weighted_change(fixed, deltas)
    control_prediction = control_scale * weighted_change(fixed, slopes)
    report = {}
    for group in np.unique(groups):
        mask = (groups == group) & used
        report[str(group)] = dict(n_total=int((groups == group).sum()), n_evaluable=int(mask.sum()),
            balanced=summary(change[mask], prediction[mask], fixed_objective=False) if mask.any() else None,
            scale_only_control=summary(control_change[mask], control_prediction[mask], fixed_objective=False) if mask.any() else None)
    return report, weights, used, change


def read_outputs(folder, cases, checkpoint, case_sha, paired):
    points = list(panel_points(cases))
    scores, gradients = [], []
    for name in MODELS:
        parent = paired if name in ("tiny", "nesso") else folder / name
        meta = json.loads((parent / "summary.json").read_bytes())
        if meta["status"] != "completed":
            raise ValueError(f"Incomplete run for {name}")
        with np.load(parent / (name + ".npz"), allow_pickle=False) as data:
            if (str(data["model"]) != name or str(data["checkpoint_sha"]) != checkpoint or
                    str(data["cases_sha"]) != case_sha or set(data["ids"]) != set(points)
                    or len(data["ids"]) != len(points)):
                raise ValueError(f"Panel or model identity differs for {name}")
            idx = {k: i for i, k in enumerate(data["ids"])}
            order = [idx[k] for k in points]
            values = data["scores"][order]
            vectors = data["gradients"][order].astype("float64")
            if (values.shape != (len(points),) or vectors.shape != (len(points), 256)
                    or not np.isfinite(values).all() or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid native values or gradients for {name}")
            scores.append(values)
            gradients.append(vectors)
    return points, np.stack(scores), np.stack(gradients)


def rank_edits(values, edges, state_keys, hard, fresh, fresh_protenix):
    """Rank distinct changed, valid endpoints by mixture delta; use independent fresh features."""
    edits = {}
    for change, (a, b) in zip(values, edges):
        left, right = (hard["states"][state_keys[i]] for i in (a, b))
        if not (left["valid"] and right["valid"]) or left["smiles"] == right["smiles"]:
            continue
        e = (left["smiles"], right["smiles"])
        edits[e] = min(float(change), edits.get(e, float("inf")))
    ranked = []
    for (left, right), change in sorted(edits.items(), key=lambda item: (item[1], item[0])):
        n0, n1 = fresh[left], fresh[right]
        p0, p1 = fresh_protenix[left], fresh_protenix[right]
        dn = (n1["affinity_pred_value"] - n0["affinity_pred_value"]
              if all(r.get("status") == "scored" and r.get("has_interface", True) for r in (n0, n1)) else None)
        dp = p1["loss"] - p0["loss"] if all(r["status"] == "scored" for r in (p0, p1)) else None
        ranked.append(dict(left=left, right=right, relaxed_delta=change, fresh_affinity_delta=dn,
                           fresh_contact_delta=dp, improves_both=bool(dn < 0 and dp < 0) if dn is not None and dp is not None else None))
    return dict(n_distinct_transitions=len(ranked), top_five=ranked[:5],
                top_five_fresh_comparable=sum(r["improves_both"] is not None for r in ranked[:5]),
                top_five_fresh_joint_improvements=sum(r["improves_both"] is True for r in ranked[:5]))


def compare(args):
    cases_raw = args.cases.read_bytes()
    cases = json.loads(cases_raw)
    hard = json.loads(args.hard.read_bytes())
    fresh_n = json.loads((args.paired / "fresh-nesso.json").read_bytes())
    fresh_result = json.loads((args.fresh / "summary.json").read_bytes())
    if fresh_result["status"] != "completed":
        raise ValueError("Fresh Protenix evaluations are incomplete")
    fresh_p_rows = fresh_result["candidates"]
    fresh_p = {r["smiles"]: r for r in fresh_p_rows}
    expected = {r["smiles"] for r in hard["candidates"]}
    if set(fresh_n) != expected or set(fresh_p) != expected:
        raise ValueError("Independent hard-scoring panel does not match the saved endpoint identities")
    ids, scores, gradients = read_outputs(args.runs, cases, args.checkpoint_sha,
                                          hashlib.sha256(cases_raw).hexdigest(), args.paired)
    idx = {k: i for i, k in enumerate(ids)}
    edges = np.asarray([[idx[key(row[k])] for k in ("left", "right")] for row in cases["intervals"]])
    a, b = edges.T
    dx = np.array([np.array(row["right"]) - row["left"] for row in cases["intervals"]])
    groups = np.array([row["group"] for row in cases["intervals"]])
    learning_rates = np.array([float(row["lr"]) for row in cases["intervals"]])
    names = list(MODELS)
    ncal = len(cases["calibration"])
    ref = float(np.median(np.linalg.norm(gradients[0, :ncal], axis=1)))
    raw_norms = np.linalg.norm(gradients, axis=-1)
    cal_medians = np.median(raw_norms[:, :ncal], axis=1)
    deltas = scores[:, b] - scores[:, a]
    slopes = np.einsum("med,ed->me", gradients[:, a], dx)
    results = []
    step_details = []
    for count in (1, 5, 6, 7):
        for sub in combinations(range(len(names)), count):
            chosen = [names[i] for i in sub]
            ix = list(sub)
            try:
                w = fixed_weights(chosen, gradients[ix], ncal, ref)
            except ValueError as exc:
                results.append(dict(models=chosen, status="unresolved_calibration", reason=str(exc)))
                continue
            medians = cal_medians[ix]
            if not np.allclose(w * medians, w[0] * medians[0], rtol=1e-10, atol=0):
                raise ArithmeticError("Unequal weighted median latent-gradient contributions")
            left_norms = raw_norms[ix][:, a]
            fixed_norms = w[:, None] * left_norms
            d, pred = weighted_change(w, deltas[ix]), weighted_change(w, slopes[ix])
            local_groups, local_w, used, local_d = step_comparison(
                left_norms, medians, w, deltas[ix], slopes[ix], groups)
            if count == len(names):
                # Persist individual contributions and failed members, including on the spike-enriched steps.
                for j, row in enumerate(cases["intervals"]):
                    step_details.append(dict(id=row["id"], group=row["group"],
                        raw_norm=left_norms[:, j].tolist(), fixed_norm=fixed_norms[:, j].tolist(),
                        local_weights=local_w[:, j].tolist(), local_norm=(local_w[:, j] * left_norms[:, j]).tolist(),
                        unresolved=[n for i, n in enumerate(chosen) if local_w[i, j] == 0]))
            results.append(dict(models=chosen, status="completed", weights=w.tolist(),
                raw_calibration_medians=medians.tolist(), weighted_calibration_medians=(w * medians).tolist(),
                fixed_balance={str(group): norms_report(fixed_norms[:, groups == group]) for group in np.unique(groups)},
                local_equal_norm=dict(groups=local_groups, fresh_edits=rank_edits(
                    local_d[used], edges[used], ids, hard, fresh_n, fresh_p)),
                groups={str(group): summary(d[groups == group], pred[groups == group]) for group in np.unique(groups)},
                uniform_by_source_lr={
                    str(lr): summary(d[mask], pred[mask]) for lr in np.unique(learning_rates)
                    if np.any(mask := ((groups == "uniform") & (learning_rates == lr)))},
                fresh_edits=rank_edits(d, edges, ids, hard, fresh_n, fresh_p)))
    pairs = []
    for i, j in combinations(range(len(names)), 2):
        use = groups == "uniform"
        si, sj = (scores[k, b[use]] - scores[k, a[use]] for k in (i, j))
        gi, gj = gradients[i, a[use]], gradients[j, a[use]]
        norm = np.linalg.norm(gi, axis=1) * np.linalg.norm(gj, axis=1)
        ok = norm > 0
        sims = np.einsum("sd,sd->s", gi[ok], gj[ok]) / norm[ok]
        pairs.append(dict(models=[names[i], names[j]], signed_delta_correlation=(
            float(np.corrcoef(si, sj)[0, 1]) if si.std() > 0 and sj.std() > 0 else None),
            median_latent_gradient_cosine=float(np.median(sims)) if len(sims) else None))
    complete = sum(r["status"] == "completed" for r in results)
    artifact = dict(status="completed" if complete == len(results) else "partial", unique_states=len(ids), ncal=ncal,
                    completed_subsets=complete, combinations=results, pairs=pairs, model_order=names,
                    seven_model_left_state_norms=step_details, local_relative_floor=LOCAL_RELATIVE_FLOOR,
                    interpretation="Fixed weights match median per-scorer latent L2 norms on calibration states. "
                    "Local weights match norms on each resolved left endpoint and are held fixed to its right "
                    "endpoint. Local deltas are step comparisons and cannot be accumulated as one loss trajectory.")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(artifact, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("cases", "hard", "paired", "runs", "fresh", "output"):
        parser.add_argument("--" + opt, required=True, type=Path)
    parser.add_argument("--checkpoint-sha", required=True)
    compare(parser.parse_args())
