"""Render saved prior readouts with available scores and the Hessian overlay."""
import csv
import json
import math
import sys
from pathlib import Path

from build_score_matrix import VARIABLES, plot


def read(path):
    return json.loads(path.read_text())


def run(previous, hessian, scratch, out):
    with previous.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames + ["draw_seed"]
        rows = list(reader)
    rows.append(read(hessian))
    missing = []
    draws = []
    for shard in range(51, 501):
        base = scratch / f"shard-{shard:03d}" / "scores"
        complete = base / "scores.json"
        if complete.is_file():
            group = read(complete)
        else:
            group = read(base / "protenix.json")
            for row in group:
                key = row.pop("boltz_id")
                affinity = base / "boltz/boltz_results_inputs/predictions" / key / f"affinity_{key}.json"
                if affinity.is_file():
                    values = read(affinity)
                    row["boltz_affinity_log10_ic50_um"] = values["affinity_pred_value"]
                    row["boltz_binder_probability"] = values["affinity_probability_binary"]
                else:
                    missing.append(row["sample_id"])
        if len(group) != 20 or any(not row["sample_id"].startswith(f"{shard:03d}/") for row in group):
            raise ValueError(f"Incomplete or mismatched shard {shard}")
        draws.extend(group)
    if len({row["draw_seed"] for row in draws}) != 9000:
        raise ValueError("The added draws are incomplete or have duplicate seeds")
    rows.extend(draws)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample ID")
    counts = {key: 0 for key, _ in VARIABLES}
    for row in rows:
        for key in counts:
            value = row.get(key)
            if value is not None and value != "" and math.isfinite(float(value)):
                counts[key] += row["kind"] == "prior"
            else:
                row[key] = None
    with (out / "all-scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        for key in counts:
            row[key] = float(row[key]) if row[key] is not None else math.nan
    plot(rows, out / "score-matrix.png", expected_prior=10_000)
    summary = {"random": 10_000, "added": 9000, "overlays": len(rows) - 10000,
               "random_scores_per_metric": counts, "missing_boltz_sample_ids": missing}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
