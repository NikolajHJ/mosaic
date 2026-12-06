"""Paired single-decoder comparison. Uses saved holdout predictions only."""
from collections import Counter
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_bytes())


def effect(values):
    delta = statistics.mean(values)
    radius = 1.96 * statistics.stdev(values) / len(values)**.5
    return dict(difference=delta, paired95=[delta-radius, delta+radius])


def arm_path(root, arm, recovery=None):
    """Authenticate both segments before joining the control endpoint to its baseline."""
    path = root/arm
    expected = 1500
    if arm == "base_full" and recovery is not None:
        original = read(path/"latest.json")
        resume = read(recovery/"recovery.json")
        if (Path(resume["original"]).resolve() != path.resolve()
                or resume["sha256"] != original["sha256"]
                or resume["previous_updates"] != original["updates"]-650422
                or resume["completed_updates"] != 1500
                or read(recovery/"summary.json")["updates"] != 651922):
            raise ValueError("Inconsistent recovery")
        path = recovery
        expected -= resume["previous_updates"]
    if (read(path.parent/(path.name+".launch.json"))["returncode"] != 0
            or read(path/"summary.json")["segment_updates"] != expected):
        raise ValueError("Incomplete arm " + arm)
    return path


def report(root, recovery=None):
    results, outcomes = {}, {}
    for name in ("parent", "base_full", "base_quarter", "replay_full", "replay_quarter"):
        parent = name == "parent"
        arm = "base_full" if parent else name
        endpoint = arm_path(root, arm, recovery)
        path = (root/arm if parent else endpoint)/"motif-panel"/("holdout-parent" if parent else "holdout")
        draws, summary = read(path/"draws.json"), read(path/"summary.json")
        panel = read(path/"quality-panel.jsonl")
        if parent:
            validation = draws["validation_rows"]
        if draws["seed"] != 26120571 or draws["validation_rows"] != validation:
            raise ValueError("Unmatched panel")
        good = [int(x is not None) for x in draws["argmax"]]
        if len(good) != 50000 or sum(good) != summary["valid"]:
            raise ValueError("Incomplete or inconsistent holdout")
        outcomes[name] = good
        results[name] = dict(summary, unique=panel["prior_unique_valid"],
                             mean_atoms=panel["prior_hard_count_mean"], capacity=panel["prior_at_capacity"],
                             reconstruction_exact=panel["reconstruction_exact"],
                             reconstruction_valid=panel["reconstruction_valid"],
                             reconstruction_points=panel["validation_points"])
    pairs = {}
    comparisons = [("parent", arm) for arm in outcomes if arm != "parent"]
    comparisons += [("base_full","replay_full"), ("base_quarter","replay_quarter"),
                    ("base_full","base_quarter"), ("replay_full","replay_quarter")]
    for before, after in comparisons:
        diff = [b-a for a,b in zip(outcomes[before], outcomes[after])]
        counts = Counter(diff)
        pairs[after+" vs "+before] = dict(effect(diff), gained=counts[1], regressed=counts[-1])
    interaction = effect([rq-bq-rf+bf for rq,bq,rf,bf in zip(
        outcomes["replay_quarter"], outcomes["base_quarter"], outcomes["replay_full"], outcomes["base_full"])])
    return dict(draws=50000, results=results, pairs=pairs, interaction=interaction)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    recovery = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    (root/"comparison.json").write_text(json.dumps(report(root,recovery), indent=2))
