"""Compare the saved relaxed-loss trajectories for one backtracked founder."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def compare(baseline, variants):
    reference = read(baseline / "contract.json")
    founder = read(baseline / "founder.json")
    target = reference["updates"]
    same_settings = ("archive", "block", "checkpoint", "vae", "design", "objective", "learning_rates",
                     "rate_plan_sha256", "initialization_seed", "initialization_panel_sha256", "updates",
                     "coordinate_step", "scales", "trust_radius", "backtracking", "validity_gate")
    native_keys = ("context_digest", "model_digest", "pocket_sha256")
    histories = {}
    runs = {}
    for method, root, arm in (
        ("damped", baseline, "hessian"), ("sgd", baseline, "gradient"),
        ("saddle-free", variants / "saddle-free", "hessian"),
        ("trust-region", variants / "trust-region", "hessian"),
    ):
        if not (root / "founder.json").is_file():
            histories[method] = []
            runs[method] = dict(updates=0)
            continue
        contract = read(root / "contract.json")
        start = read(root / "founder.json")
        if (any(contract[k] != reference[k] for k in same_settings)
                or any(contract["native"][k] != reference["native"][k] for k in native_keys)
                or start["latent"] != founder["latent"] or start["smiles"] != founder["smiles"]
                or contract.get("hessian_proposal", "damped") != ("damped" if method == "sgd" else method)):
            raise ValueError(f"Founder or protocol differs for {method}")
        files = sorted((root / arm).glob("step-*.json"))
        if len(files) > target or [p.name for p in files] != [f"step-{i:04d}.json" for i in range(1, len(files) + 1)]:
            raise ValueError(f"Unexpected history for {method}")
        rows = [read(p) for p in files]
        probes = 512 if arm == "hessian" else 0
        if any(r["arm"] != arm or r["step"] != i or r["calls"].get("probes", 0) != probes
               or (r["accepted"] and r["trials"][-1]["actual"] >= -1e-7)
               or not math.isfinite(r["contact"]) for i, r in enumerate(rows, 1)):
            raise ValueError(f"Invalid update record for {method}")
        history = [start["contact"], *(r["contact"] for r in rows)]
        histories[method] = history
        accepted = [r["trials"][-1] for r in rows if r["accepted"]]
        latest_hardware = sorted((root / "segments").glob("*/hardware.json"))[-1]
        runs[method] = dict(
            updates=len(rows), accepted=len(accepted), stalled=len(rows) - len(accepted),
            initial_loss=history[0], latest_loss=history[-1], best_loss=min(history),
            best_update=history.index(min(history)),
            median_accepted_l2=median(t["step_norm"] for t in accepted) if accepted else None,
            uphill_first_trials=sum(bool(r["trials"]) and r["trials"][0]["actual"] > 0 for r in rows),
            scorer_calls=sum(sum(r["calls"].values()) for r in rows),
            optimizer_seconds=sum(r["seconds"]["total"] for r in rows),
            hardware=read(latest_hardware)["devices"][0]["kind"],
        )
    common = min(r["updates"] for r in runs.values())
    for method, history in histories.items():
        runs[method]["loss_at_common_update"] = history[common] if history else None
    return dict(captured=datetime.now(timezone.utc).isoformat(), seed=reference["initialization_seed"],
                target_updates=target, common_updates=common, complete=common == target,
                runs=runs, relaxed_contact_loss=histories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.variants)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        histories = result["relaxed_contact_loss"]
        with args.output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["update", *histories])
            for step in range(max(map(len, histories.values()))):
                writer.writerow([step, *(h[step] if step < len(h) else None for h in histories.values())])
        with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
