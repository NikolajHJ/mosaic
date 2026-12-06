"""Audit a locked follow-up experiment from saved results, including test disjointness."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.vae.research_registry import read, sha256
from experiments.vae.research_report import interval, records


def strict_counts(path, count):
    """Track motif and scaffold coverage before trusting a validity headline."""
    totals = defaultdict(Counter)
    n = 0
    for record in records(path):
        if record["index"] != n:
            raise ValueError("Missing, reordered or duplicate prior draw")
        n += 1
        for key, row in record["outputs"].items():
            c = totals[key]
            if row["smiles"] is None:
                continue
            c["valid"] += 1
            c["acyclic"] += int(row["cycles"] == 0)
            if row["normalization"]:
                continue
            c["unchanged"] += 1
            c["strict_aromatic"] += int(row["rings"] > 0)
            c["strict_amide"] += int(row["amide"])
    if n != count:
        raise ValueError("Incomplete prior panel")
    return dict(totals)


def validate(root, name):
    run = root / name
    plan = read(root / f"locked-{name}.json")
    ctx = plan["context"]
    previous = read(root / "confirm-a" / "inputs.json")
    cfg = read(run / "inputs.json")
    sub = read(root / f"{name}.submission.json")
    if (
        cfg["config"] != previous["config"]
        or ctx != read(run / "context.json")
        or cfg["config"]["data_sha256"] != plan["data_sha256"]
        or sub["sha256"] != plan["release_sha256"]
        or sha256(root / (sub["version"] + ".tar.gz")) != plan["release_sha256"]
        or any(cfg["args"][key] != val for key, val in plan["flags"].items())
    ):
        raise ValueError("Arguments, data, source or model differ from the locked plan")
    old_seed = int(previous["args"]["seed"])
    if old_seed == ctx["seed"] or old_seed != ctx["reference_seed"]:
        raise ValueError("Invalid seed for confirmation")
    out = {"context": ctx}
    for which in ctx["sets"]:
        current = read(run / (which + ".json"))
        if current["seed"] != ctx["seed"]:
            raise ValueError("Inconsistent saved seed")
        n = ctx["points"]
        metrics = current["results"]["candidate"]
        paired = current["pairs"]["candidate vs AAA"]
        if metrics["points"] != n:
            raise ValueError("Wrong panel size")
        if which == "prior":
            wilson = interval(metrics["valid"], n, plan["alpha"])
            out.update(
                validity=wilson,
                strict_counts=strict_counts(run / "prior.jsonl.gz", n),
                above_goal=wilson[0] > 0.99,
                normalized_labels=metrics["normalization"],
                motifs={k: paired[k] for k in ["aromatic", "amide"]},
            )
        if which == "test":
            a = {r["index"] for r in records(root / "confirm-a" / "test.jsonl.gz")}
            b = {r["index"] for r in records(run / "test.jsonl.gz")}
            if a & b or len(a) != 50000 or len(b) != n:
                raise ValueError("Test panels overlap or contain repeated indices")
            change = paired["exact"]
            ci = change["ci95_pp"]
            # Zero discordances give no normal interval. A two-sided
            # exact binomial upper bound on discordance bounds losses too.
            low = ci[0] if ci else -100 * (1 - 0.025 ** (1 / n))
            out.update(
                test_union=len(a | b),
                exact=change,
                reconstruction_noninferior=low > -plan["margin_pp"],
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    args = p.parse_args()
    path = args.root / (args.name + "-decision.json")
    path.write_text(json.dumps(validate(args.root, args.name), indent=2))
