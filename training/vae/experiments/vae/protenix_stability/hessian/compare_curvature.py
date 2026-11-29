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


def compare(baseline, variants, block_krylov=False):
    reference = read(baseline / "contract.json")
    founder = read(baseline / "founder.json")
    target = reference["updates"]
    same_settings = ("archive", "block", "checkpoint", "vae", "design", "objective", "learning_rates",
                     "rate_plan_sha256", "initialization_seed", "initialization_panel_sha256", "updates",
                     "coordinate_step", "scales", "trust_radius", "backtracking", "validity_gate",
                     "minimum_eigenvalue", "repair_target")
    native_keys = ("context_digest", "model_digest", "pocket_sha256")
    histories = {}
    time_histories = {}
    runs = {}
    methods = [("damped", baseline, "hessian"), ("sgd", baseline, "gradient")]
    if block_krylov:
        methods.append(("block-krylov16", variants, "hessian"))
    else:
        methods.extend((name, variants / name, "hessian") for name in ("saddle-free", "trust-region"))
    for method, root, arm in methods:
        if not (root / "founder.json").is_file():
            histories[method] = []
            runs[method] = dict(updates=0)
            continue
        contract = read(root / "contract.json")
        start = read(root / "founder.json")
        optional = {"initialization_seed", "initialization_panel_sha256"}
        if (any(contract[k] != reference[k] for k in same_settings if k not in optional)
                or any(contract.get(k) != reference.get(k) for k in optional)
                or any(contract["native"][k] != reference["native"][k] for k in native_keys)
                or start["latent"] != founder["latent"] or start["smiles"] != founder["smiles"]
                or contract.get("hessian_proposal", "damped") != ("damped" if method == "sgd" else method)):
            raise ValueError(f"Founder or protocol differs for {method}")
        files = sorted((root / arm).glob("step-*.json"))
        if len(files) > target or [p.name for p in files] != [f"step-{i:04d}.json" for i in range(1, len(files) + 1)]:
            raise ValueError(f"Unexpected history for {method}")
        rows = [read(p) for p in files]
        probes = 512 if arm == "hessian" else 0
        if method == "block-krylov16" and (contract.get("krylov_rank"), contract.get("native_batch_width")) != (16, 4):
            raise ValueError("Unexpected block Krylov configuration")
        def expected_probes(row):
            return (32 if row["gradient_norm"] else 0) if method == "block-krylov16" else probes
        if any(r["arm"] != arm or r["step"] != i or r["calls"].get("probes", 0) != expected_probes(r)
               or (r["accepted"] and r["trials"][-1]["actual"] >= -1e-7)
               or not math.isfinite(r["contact"]) for i, r in enumerate(rows, 1)):
            raise ValueError(f"Invalid update record for {method}")
        history = [start["contact"], *(r["contact"] for r in rows)]
        histories[method] = history
        times = [0.]
        for row in rows:
            times.append(times[-1] + row["seconds"]["total"])
        time_histories[method] = times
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
        if method == "block-krylov16":
            batches = sum(r["diagnostics"]["probe_batches"] for r in rows)
            extra = sum(r["calls"]["center"] + r["calls"].get("trial", 0) for r in rows)
            runs[method].update(probe_batches=batches, optimizer_native_requests=batches+extra,
                                optimizer_native_lanes=4*(batches+extra))
    common = min(r["updates"] for r in runs.values())
    for method, history in histories.items():
        runs[method]["loss_at_common_update"] = history[common] if history else None
    if block_krylov and common:
        import numpy as np

        def first_direction(root):
            row = read(root / "hessian" / "step-0001.json")
            with np.load(root / row["matrix_file"], allow_pickle=False) as saved:
                if not np.array_equal(saved["z"], founder["latent"]):
                    raise ValueError("First curvature probe has a different starting latent")
                return saved["direction"].astype(float)
        full, approx = first_direction(baseline), first_direction(variants)
        norm_product = np.linalg.norm(full) * np.linalg.norm(approx)
        runs["block-krylov16"]["founder_direction_cosine_to_dense"] = (
            float(full @ approx / norm_product) if norm_product else None)
        budget = runs["block-krylov16"]["optimizer_seconds"]
        for method, times in time_histories.items():
            step = max(i for i, seconds in enumerate(times) if seconds <= budget)
            runs[method].update(step_within_krylov_time=step, loss_within_krylov_time=histories[method][step])
    return dict(captured=datetime.now(timezone.utc).isoformat(), seed=reference.get("initialization_seed", 17),
                target_updates=target, common_updates=common, complete=common == target,
                runs=runs, relaxed_contact_loss=histories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--block-krylov", action="store_true", help="Compare a single batched rank-16 directory")
    args = parser.parse_args()
    result = compare(args.baseline, args.variants, block_krylov=args.block_krylov)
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
