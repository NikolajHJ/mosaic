"""Audit the chosen reconstruction candidate against its frozen confirmation plan."""

import argparse
import gzip
import json
from pathlib import Path

from experiments.vae.reconstruction_registry import read, verify_cohorts, verify_panel
from experiments.vae.research_panel import paired_diff
from experiments.vae.research_report import interval
from latentmol.experiments import file_sha256, write_json


def exact_pairs(path):
    groups = {}
    with gzip.open(path, "rt") as source:
        for record in map(json.loads, source):
            n = int(record["target_atoms"])
            benchmark = record["target"]
            a, b, c = (
                int(record["outputs"][k]["smiles"] == benchmark)
                for k in ("parent", "calibration", "1.0")
            )
            for k in (
                "all",
                str(((n - 1) // 10 + 1) * 10),
                "large" if n > 30 else "small",
            ):
                groups.setdefault(k, []).append((a, b, c))
    outcomes = {}
    for k, data in groups.items():
        a, b, c = zip(*data, strict=True)
        outcomes[k] = {
            "points": len(a),
            "exact_parent": sum(a),
            "exact_calibrated": sum(b),
            "exact_degree": sum(c),
            "degree_vs_parent": paired_diff(a, c),
            "degree_vs_calibrated": paired_diff(b, c),
        }
    return outcomes


def audit(root, earlier):
    cohort_ids = verify_cohorts(root, earlier)
    assignment = read(root / "degree-locked.json")
    plan = assignment["plan"]
    job = read(root / "degree-confirm.submission.json")
    result = root / "degree-confirm"
    if (
        read(result / "configuration.json") != plan
        or plan["cohorts"] != cohort_ids
        or assignment["bundle_sha256"] != job["source_sha256"]
        or file_sha256(root / (job["tag"] + ".tar.gz")) != assignment["bundle_sha256"]
        or file_sha256(root / "fit-degree" / "degree.pt") != plan["adapter_sha256"]
    ):
        raise ValueError("Frozen plan mismatch")
    test_path = result / "test.jsonl.gz"
    targets = {
        x["index"]: x["smiles"] for x in read(root / "cohorts" / "test.json")["rows"]
    }
    actual = verify_panel(test_path, read(result / "test.json"), targets)
    if actual["parent"]["points"] != len(targets) or len(targets) != 11200:
        raise ValueError("Did not evaluate every selected independent test row")
    test = exact_pairs(test_path)
    prior_path = result / "prior.jsonl.gz"
    prior_summary = read(result / "prior.json")
    prior = verify_panel(prior_path, prior_summary)
    n = plan["prior"]
    if prior["1.0"]["points"] != n:
        raise ValueError("Incomplete prior confirmation")
    candidate = prior_summary["results"]["1.0"]
    bounds = interval(candidate["valid"], n)
    checks = assignment["criteria"]
    p = prior_summary["pairs"]["1.0 vs parent"]
    motifs = {}
    for k in ("aromatic", "amide"):
        # All rows agreeing implies zero observed difference. Report a
        # conservative upper bound on a population difference.
        lo = p[k]["ci95_pp"][0] if p[k]["ci95_pp"] else -100 * (1 - 0.025 ** (1 / n))
        motifs[k] = lo > 100 * checks["min_motif_relative"] * prior["parent"][k] / n
    return {
        "size": test,
        "prior": prior,
        "valid_interval95": bounds,
        "validity_pass": bounds[0] > checks["valid_argmax_lower_wilson_95"],
        "motif_pass": motifs,
        "exact_pass": bool(
            test["all"]["degree_vs_parent"]["ci95_pp"][0]
            > checks["exact_gain_lower_ci"]
        ),
        "large_pass": bool(
            test["large"]["degree_vs_parent"]["ci95_pp"][0]
            > checks["large_exact_gain_lower_ci"]
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--earlier-test", type=Path, required=True)
    args = p.parse_args()
    write_json(
        args.archive / "degree-decision.json", audit(args.archive, args.earlier_test)
    )
