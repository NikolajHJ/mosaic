"""Render every saved loss observation and signed update in one portable report."""

import argparse
import json
from pathlib import Path
import statistics


def rows(path):
    if not path.is_file():
        return []
    # A live snapshot may end while the writer is still writing a JSON object.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.endswith("\n")]


def changes(values):
    delta = [right - left for left, right in zip(values, values[1:])]
    if not delta:
        return {}
    magnitudes = sorted(abs(change) for change in delta)
    drops = sorted((-change for change in delta if change < -1e-7), reverse=True)
    return dict(
        net=values[-1] - values[0],
        best=min(values),
        best_step=values.index(min(values)),
        uphill=sum(change > 1e-7 for change in delta) / len(delta),
        p95=magnitudes[int(.95 * (len(magnitudes) - 1))],
        largest_uphill=max(0, max(delta)),
        top_five_share=sum(drops[:5]) / sum(drops) if drops else None,
    )


def collect(root):
    plan = json.loads((root / "sweep.json").read_text())
    start = None
    for arm in plan["arms"]:
        folder = root / arm["path"] / "arms" / "latent"
        metrics = rows(folder / "metrics.jsonl")
        updates = {row["step"]: row for row in rows(folder / "updates.jsonl")}
        if [row["step"] for row in metrics] != list(range(len(metrics))):
            raise ValueError(f"Noncontiguous loss history for {arm['path']}")
        if metrics:
            initial = metrics[0]
            identity = (initial["selection"]["active_slots"], initial["score"]["binding_loss"],
                        initial["score"]["loss"])
            if start is not None and (identity[0] != start[0] or
                                     max(abs(a-b) for a, b in zip(identity[1:], start[1:])) > 1e-5):
                raise ValueError(f"Initial loss or occupied slots differ for {arm['path']}")
            start = identity if start is None else start
        target_id = [row["score"]["repair_guidance"].get("target_sha256") for row in metrics]
        total = [row["score"]["loss"] for row in metrics]
        contact = [row["score"]["binding_loss"] for row in metrics]
        applied = [updates[step] for step in range(max(0, len(metrics) - 1)) if step in updates]
        arm.update(
            total=total,
            contact=contact,
            changed_target=[False] + [a != b for a, b in zip(target_id, target_id[1:])] if metrics else [],
            target_change_count=sum(a != b for a, b in zip(target_id, target_id[1:])),
            evaluated_updates=max(0, len(metrics) - 1),
            statistics=dict(total=changes(total), contact=changes(contact)),
            capped=sum(row["bound_factor"] < 1 for row in applied) / len(applied) if applied else None,
            median_step=statistics.median(row["displacement_norm"] for row in applied) if applied else None,
            valid_states=sum(row["raw_valid"] for row in metrics),
        )
        if arm["status"] == "completed" and (len(metrics) != 501 or len(applied) != 500):
            raise ValueError(f"Incomplete metrics for finished arm {arm['path']}")
    return plan


def render(root, output, *, molecules=False):
    data = collect(root)
    if molecules:
        from .molecules import add_molecules

        add_molecules(root, data)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__SWEEP_DATA__", payload), encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--molecules", action="store_true", help="Include all saved raw molecular graphs")
    args = parser.parse_args()
    render(args.run, args.output, molecules=args.molecules)
