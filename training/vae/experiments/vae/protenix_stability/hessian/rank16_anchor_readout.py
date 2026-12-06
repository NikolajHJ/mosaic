"""Summarize rank-16 Newton trajectories and a discrete rescoring budget."""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def gaps(rows):
    x = [r["hard_contact"] - r["contact"] for r in rows if r["valid"]]
    return dict(mean=mean(x), absolute=mean(map(abs, x)), optimism=mean(max(0.0, v) for v in x))


def archived_shortlist(history):
    starts = []
    for slot in range(1, 31):
        with gzip.open(history / f"slot-{slot:03d}/triplet.json.gz", "rt") as file:
            run = json.load(file)
        rows = [run["founder"], *run["arms"]["newton"]]
        if not run["finished"] or len(rows) != 61:
            raise ValueError(f"Incomplete archived Newton trajectory at slot {slot}")
        valid = [r for r in rows if r["valid"]]
        if not valid or not rows[0]["valid"]:
            raise ValueError(f"Missing valid founder in slot {slot}")
        # A graph can appear in more than one decoder state. Choose its
        # representative using relaxed score only and expose the lost opportunity.
        distinct = {}
        for r in sorted(valid, key=lambda x: (x["soft"], x["step"])):
            distinct.setdefault(r["smiles"], r)
        ranked = list(distinct.values())
        exact = min(valid, key=lambda r: r["hard"])
        best_rep = min(ranked, key=lambda r: r["hard"])
        trials = {}
        for k in (1, 3, 5, 10):
            candidates = ranked[:k]
            best = min(candidates, key=lambda r: r["hard"])
            trials[k] = dict(
                scored=len(candidates),
                regret=best["hard"] - exact["hard"],
                found_best=best["smiles"] == exact["smiles"],
                hard_gain=rows[0]["hard"] - best["hard"],
            )
        transitions = {"unchanged_graph": [], "changed_valid_graph": [], "invalid": []}
        for before, after in zip(rows, rows[1:]):
            if not after["accepted"]:
                continue
            if not before["valid"] or not after["valid"]:
                group = "invalid"
            elif before["smiles"] == after["smiles"]:
                group = "unchanged_graph"
            else:
                group = "changed_valid_graph"
            transitions[group].append(
                dict(soft=before["soft"] - after["soft"], hard=before["hard"] - after["hard"])
            )
        transition_stats = {
            name: dict(
                count=len(seq),
                relaxed_gain=sum(x["soft"] for x in seq),
                hard_improvements=sum(x["hard"] > 1e-7 for x in seq) if name != "invalid" else None,
                hard_regressions=sum(x["hard"] < -1e-7 for x in seq) if name != "invalid" else None,
            )
            for name, seq in transitions.items()
        }
        starts.append(
            dict(
                slot=slot,
                transitions=transition_stats,
                seed=run["seed"],
                distinct=len(ranked),
                best_gain=rows[0]["hard"] - exact["hard"],
                representative_regret=best_rep["hard"] - exact["hard"],
                trials=trials,
            )
        )
    summary = {}
    for k in (1, 3, 5, 10):
        per_start = [r["trials"][k] for r in starts]
        summary[k] = dict(
            mean_scored=mean(r["scored"] for r in per_start),
            regret=mean(r["regret"] for r in per_start),
            worst_regret=max(r["regret"] for r in per_start),
            found_best=sum(r["found_best"] for r in per_start),
            recovered=mean(r["hard_gain"] for r in per_start),
        )
    gain_five_vs_one = np.array(
        [s["trials"][1]["regret"] - s["trials"][5]["regret"] for s in starts]
    )
    rng = np.random.default_rng(20261206)
    means = rng.choice(gain_five_vs_one, (10000, len(starts)), replace=True).mean(axis=1)
    comparison = dict(
        mean=float(gain_five_vs_one.mean()),
        interval=np.quantile(means, (0.025, 0.975)).tolist(),
        better=int(np.sum(gain_five_vs_one > 1e-7)),
    )
    return dict(
        starts=starts,
        five_vs_one=comparison,
        shortlist=summary,
        optimum_on_path=mean(r["best_gain"] for r in starts),
        median_distinct=median(r["distinct"] for r in starts),
        representative_regret=mean(r["representative_regret"] for r in starts),
    )


def archived_blend(path):
    samples = read(path)
    rows = [r for r in samples["rows"] if r["valid"] and r["panel"] == "soft"]
    pairs = [
        (a, b)
        for a, b in combinations(rows, 2)
        if a["seed"] == b["seed"] and abs(a["argmax"] - b["argmax"]) > 1e-5
    ]
    return dict(
        valid=len(rows),
        informative_within_seed_pairs=len(pairs),
        weights=[
            dict(
                weight=alpha,
                absolute_gap=mean(abs(r["losses"][i] - r["argmax"]) for r in rows),
                correct=int(
                    sum(
                        np.sign(a["losses"][i] - b["losses"][i])
                        == np.sign(a["argmax"] - b["argmax"])
                        for a, b in pairs
                    )
                ),
            )
            for i, alpha in enumerate(samples["fractions"])
        ],
    )


def summarize_seed(path):
    contract = read(path / "contract.json")
    finish = read(path / "finished.json") if (path / "finished.json").is_file() else None
    heldout = read(path / "heldout.json") if finish else {}
    output = dict(contract=contract, finish=finish, arms={})
    starts = []
    for arm, weight in contract["weights"].items():
        if not (path / f"{arm}.json").is_file():
            continue
        rows = read(path / f"{arm}.json")
        starts.append(rows[0])
        base = rows[0]
        if finish and len(rows) != contract["attempts"] + 1:
            raise ValueError("Completed run has missing attempts")
        if not all(r["valid"] for r in rows) or np.any(
            np.diff([r["hard_contact"] for r in rows]) > 1e-7
        ):
            raise ValueError("Newton hard-acceptance invariant failed")
        for r in rows[1:]:
            if r["curvature"] and r["curvature"]["rank"] != 16:
                raise ValueError("Unexpected Newton subspace size")
            if r["step_norm"] > r["radius"] + 2e-6 or r["center_hard_fraction"] != weight:
                raise ValueError("Unexpected radius or blend weight")
        points = []
        for r in rows:
            h, s = heldout.get(base["smiles"], {}), heldout.get(r["smiles"], {})
            delta = np.subtract(h["values"], s["values"]) if "values" in h and "values" in s else []
            points.append(
                dict(
                    step=r["step"],
                    relaxed=r["contact"],
                    hard=r["hard_contact"],
                    hard_gain=base["hard_contact"] - r["hard_contact"],
                    fresh_gain=float(np.mean(delta)) if len(delta) else None,
                    fresh_wins=int(np.sum(delta > 1e-7)) if len(delta) else None,
                    smiles=r["smiles"],
                )
            )
        output["arms"][arm] = dict(
            points=points,
            **gaps(rows[1:]),
            center_input_gap=mean(abs(r["center_scored_gap"]) for r in rows[1:]),
            moves=sum(r["accepted"] for r in rows[1:]),
            graph_improvements=sum(r["improved"] for r in rows[1:]),
            calls={
                k: sum(r["calls"].get(k, 0) for r in rows[1:])
                for k in ("center", "probes", "hard", "trial", "calibration")
            },
            seconds=sum(r["seconds"] for r in rows[1:]),
            slope_error=median(
                [r["curvature"]["slope_error"] for r in rows[1:] if r["calls"].get("probes")]
            )
            if any(r["calls"].get("probes") for r in rows[1:])
            else None,
        )
    if starts and any(value != starts[0] for value in starts[1:]):
        raise ValueError("Mismatched paired starts")
    if finish:
        a = output["arms"]["anchor"]["points"][-1]
        r = output["arms"]["relaxed"]["points"][-1]
        left, right = heldout.get(a["smiles"], {}), heldout.get(r["smiles"], {})
        if "values" in left and "values" in right:
            shift = np.subtract(right["values"], left["values"])
            if len(shift) != 12:
                raise ValueError("Incomplete paired held-out assignments")
            output["fresh_comparison"] = dict(
                mean=float(shift.mean()),
                min=float(shift.min()),
                max=float(shift.max()),
                anchor_wins=int(np.sum(shift > 1e-7)),
                ties=int(np.sum(np.abs(shift) <= 1e-7)),
            )
    return output


def summarize_screen(path):
    rows = read(path / "proposals.json")
    finish = read(path / "finished.json") if (path / "finished.json").is_file() else None
    if finish and len(rows) != 9:
        raise ValueError("Completed direction screen has missing cases")
    for row in rows:
        trials = row.get("trials", [])
        valid = [t for t in trials if t["valid"]]
        row.update(n_valid=len(valid), best_gain=max([0.0, *(t["hard_gain"] for t in valid)]))
    return dict(rows=rows, finish=finish, contract=read(path / "contract.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    base = args.root / "results"
    replay = archived_blend(args.root / "tiny-blend-replay.json")
    result = dict(archive=archived_shortlist(args.root / "history"), blend_replay=replay, pilots={})
    for seed in (17, 18, 29):
        d = base / f"rank16-anchor-{seed}"
        if d.is_dir():
            result["pilots"][seed] = summarize_seed(d)
    result["replication"] = {}
    for slot in (31, 32):
        d = base / f"rank16-anchor-slot-{slot:03d}"
        if d.is_dir():
            result["replication"][slot] = summarize_seed(d)
    screen = base / "rank16-anchor-screen"
    if (screen / "proposals.json").is_file():
        result["screen"] = summarize_screen(screen)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
