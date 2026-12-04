"""Summarize paired prior-start cooling trajectories from their completed step records."""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def best_valid(rows):
    return min((r for r in rows if r["valid"]), key=lambda r: r["hard_contact"], default=None)


def compare_seed(root):
    contract = read(root / "contract.json")
    finished = read(root / "finished.json")
    founder = read(root / "founder.json")
    updates, prefix = contract["updates"], contract["shared_prefix"]
    if finished["physical_updates"] != 4*updates-2*prefix or finished["logical_updates"] != 4*updates:
        raise ValueError(f"Incomplete physical or logical update count at {root}")
    result = []
    blend = "hard_fractions" in contract
    policy_name = "blended" if blend else "cooled"
    setting = "hard_fraction" if blend else "temperature"
    schedule = contract["hard_fractions" if blend else "cooling"]
    for method in ("gradient", "hessian"):
        fixed = root / f"{method}-fixed"
        for policy in ("fixed", policy_name):
            directory = root / f"{method}-{policy}"
            rows = [founder]
            for step in range(1, updates+1):
                name = f"step-{step:04d}.json"
                row = read(directory / name)
                expected = schedule[0] if policy == "fixed" else schedule[step-1]
                if row["step"] != step or row["arm"] != method or row[setting] != expected:
                    raise ValueError(f"Unexpected step record at {directory / name}")
                if policy == policy_name and step <= prefix and (directory / name).read_bytes() != (fixed / name).read_bytes():
                    raise ValueError(f"Different shared prefix at {directory / name}")
                rows.append(row)
            warm_molecules = {r["smiles"] for r in rows[:prefix+1] if r["valid"]}
            best = best_valid(rows)
            new = best_valid(r for r in rows[prefix+1:] if r["smiles"] not in warm_molecules)
            end = rows[-1]
            result.append(dict(seed=contract["initialization_seed"], method=method, policy=policy,
                founder_valid=founder["valid"], founder_argmax=founder["hard_contact"],
                founder_relaxed=founder["scheduled_contact"], best_valid_argmax=best["hard_contact"] if best else None,
                best_valid_update=best["step"] if best else None,
                best_new_valid_argmax_after_30=new["hard_contact"] if new else None,
                valid_updates=sum(r["valid"] for r in rows[1:]),
                distinct_valid_molecules=len({r["smiles"] for r in rows if r["valid"]}),
                accepted_updates=end["accepted_updates"], endpoint_valid=end["valid"],
                endpoint_argmax=end["hard_contact"], endpoint_relaxed=end["scheduled_contact"],
                endpoint_relaxed_at_T1=end["warm_contact"], endpoint_abs_gap=abs(end["gap"])))
            if blend:
                result[-1].update(best_valid_smiles=best["smiles"] if best else None,
                                  endpoint_soft_abs_gap=abs(end["warm_gap"]),
                                  best_new_valid_update=new["step"] if new else None,
                                  best_new_valid_smiles=new["smiles"] if new else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for seed in args.seeds for row in compare_seed(seed)]
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
