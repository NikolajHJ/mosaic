"""Read completed sweep arms and compare fresh paired argmax outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.vae.submit_coordinated_validity_sweep import ARMS


def read(path):
    return json.loads(path.read_bytes())


def report(root):
    arms, pending = {}, []
    start = None
    for arm in ARMS:
        path = root / arm
        summary = path / "summary.json"
        if not summary.is_file() or read(summary)["segment_updates"] != 512:
            pending.append(arm)
            continue
        fresh = path / "motif-panel" / "fresh"
        event = json.loads((fresh / "quality-panel.jsonl").read_text().splitlines()[-1])
        draws = read(fresh / "draws.json")
        motifs = read(fresh / "argmax-yield.json")["all"]["motifs"]
        counts = Counter(draws["argmax_failure_detail"])
        if counts.pop(None, 0) != event["prior_valid"] or sum(counts.values()) + event["prior_valid"] != event["prior_points"]:
            raise ValueError(f"Inconsistent validity counts in {arm}")
        arms[arm] = (draws, dict(
            points=event["prior_points"], valid=event["prior_valid"],
            failures=dict(counts), unique=event["prior_unique_valid"],
            at_capacity=event["prior_at_capacity"], mean_atoms=event["prior_hard_count_mean"],
            reconstruction_exact=event["reconstruction_exact"], reconstruction_valid=event["reconstruction_valid"],
            reconstruction_points=event["validation_points"],
            aromatic=motifs["aromatic"], amide=motifs["amide"],
            seconds=read(summary)["elapsed_seconds"]))
        initial = json.loads((path / "motif-panel" / "quality-panel.jsonl").read_text().splitlines()[0])
        baseline = (initial["prior_valid"], initial["prior_points"], initial["prior_failure_details"])
        if start is not None and baseline != start:
            raise ValueError("Arms do not share the same starting panel")
        start = baseline
    if "control" in arms:
        control, _ = arms["control"]
        for arm, (trial, stats) in arms.items():
            if (trial["seed"], trial["validation_rows"]) != (control["seed"], control["validation_rows"]):
                raise ValueError(f"Unmatched endpoint panel for {arm}")
            paired = Counter(("valid" if before is None else before, "valid" if after is None else after)
                             for before, after in zip(control["argmax_failure_detail"],
                                                      trial["argmax_failure_detail"], strict=True))
            stats["gained"] = sum(n for (before, after), n in paired.items() if before != "valid" and after == "valid")
            stats["regressed"] = sum(n for (before, after), n in paired.items() if before == "valid" and after != "valid")
            stats["transitions_vs_control"] = [{"from": a, "to": b, "count": n}
                                               for (a, b), n in paired.most_common()]
    return dict(start=start, completed={arm: stats for arm, (_, stats) in arms.items()}, pending=pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
