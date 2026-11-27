"""Summarize a matched prefix of the two trajectories and the saved fixed-step reference."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_bytes())


def load_rows(root, arm):
    rows = [read_json(p) for p in sorted((root / arm).glob("step-*.json"))]
    if any(r["step"] != i or r["arm"] != arm for i, r in enumerate(rows, 1)):
        raise ValueError(f"Out-of-order history for {arm}")
    return rows


def changes(values):
    deltas = np.diff(np.array(values, dtype=float))
    if not np.isfinite(deltas).all() or not len(deltas):
        raise ValueError("Expected a finite, nonempty trajectory")
    return dict(net=float(sum(deltas)), uphill=int(sum(deltas > 1e-7)),
                largest_uphill=max(0., float(max(deltas))),
                p95_absolute=float(np.quantile(np.abs(deltas), .95)),
                total_variation=float(np.abs(deltas).sum()))


def summarize(founder, rows):
    states = [founder, *rows]
    all_trials = [t for row in rows for t in row["trials"]]
    first = [row["trials"][0] for row in rows if row["trials"]]
    moves = [r for r in rows if r["accepted"]]
    if not all(r["valid"] for r in states) or any(r["trials"][-1]["actual"] >= -1e-7 for r in moves):
        raise ValueError("Committed trajectory violates the checked-update policy")
    if len(moves) != rows[-1]["accepted_updates"]:
        raise ValueError("Acceptance counter differs from history")
    calls = sum((Counter(row["calls"]) for row in rows), Counter())
    if rows[0]["arm"] == "hessian" and calls["probes"] != 512 * len(rows):
        raise ValueError("Expected a fresh full Hessian at every iteration")
    return dict(iterations=len(rows), accepted=len(moves), stalls=len(rows)-len(moves),
                accepted_full_scale=sum(r["trials"][-1]["scale"] == 1 for r in moves),
                trial_count=len(all_trials), rejected_trials=sum(not t["accepted"] for t in all_trials),
                first_trial_count=len(first), first_trial_uphill=sum(t["actual"] > 1e-7 for t in first),
                first_trial_invalid=sum(not t["valid"] for t in first),
                worst_first_trial_increase=max([0., *(t["actual"] for t in first)]),
                p95_absolute_first_trial_change=float(np.quantile([abs(t["actual"]) for t in first], .95)) if first else None,
                distinct_valid_smiles=len({r["smiles"] for r in states}),
                hard_identity_transitions=sum(a["smiles"] != b["smiles"] for a, b in zip(states, states[1:])),
                last_accepted_step=moves[-1]["step"] if moves else None,
                last_smiles=rows[-1]["smiles"], last_contact=rows[-1]["contact"],
                last_hard_contact=rows[-1]["hard_contact"],
                best_hard_contact=min(r["hard_contact"] for r in states),
                committed_contact=changes([r["contact"] for r in states]),
                committed_hard_contact=changes([r["hard_contact"] for r in states]),
                native_calls=dict(calls), iteration_seconds=sum(r["seconds"]["total"] for r in rows))


def historical_sgd(arm, count, founder):
    history = arm / "arms" / "latent"
    metrics, candidates = [[json.loads(line) for line in (history / f"{k}.jsonl").read_bytes().splitlines()]
                           for k in ("metrics", "candidates")]
    scores, observations = metrics[:count+1], candidates[:count+1]
    if ([r["step"] for r in scores] != list(range(count+1)) or
            [r["step"] for r in observations] != list(range(count+1)) or
            observations[0]["smiles"] != founder["smiles"]):
        raise ValueError("Archived baseline start or step count differs")
    score = [r["score"]["binding_loss"] for r in scores]
    settings = read_json(arm / "run.json")["config"]
    return dict(iterations=count, learning_rate=settings["learning_rate"], radius=settings["max_step_norm"],
                cap_comparison="Original sweep cap differs from the two checked arms",
                valid_endpoints=sum(r["valid"] for r in observations[1:]),
                valid_unique=len({r["smiles"] for r in observations if r["valid"]}),
                last_contact=score[-1], last_smiles=observations[-1]["smiles"],
                committed_contact=changes(score))


def analyze(root, baseline=None):
    founder = read_json(root / "founder.json")
    arms = {k:load_rows(root, k) for k in ("hessian", "gradient")}
    n = min(map(len, arms.values()))
    if not n:
        raise ValueError("No complete matched iteration yet")
    result = dict(matched_iterations=n, requested_iterations=500, full_trajectory=n == 500,
                  founder={k: founder[k] for k in ("smiles", "contact", "hard_contact")},
                  arms={k:summarize(founder, rows[:n]) for k, rows in arms.items()})
    if baseline is not None:
        result["historical_fixed_sgd"] = historical_sgd(baseline, n, founder)
    if n == 500:
        fresh = sorted((root / "segments").glob("*/fresh/summary.json"))
        if fresh:
            result["fresh"] = read_json(fresh[-1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--saved-sgd-arm", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.saved_sgd_arm), indent=2, allow_nan=False))
