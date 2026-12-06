"""Audit the two frozen confirmation panels, including matched reference agreement."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
from experiments.vae.research_panel import FLAGS, flags, paired_diff


def interval(k, n, alpha=0.05):
    z = NormalDist().inv_cdf(1 - alpha / 2)
    mid = (k + z * z / 2) / (n + z * z)
    width = z * math.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return [mid - width, mid + width]


def records(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def compare(root, which):
    names = ["Bggggg", "AAA"]
    folders = ["confirm", "confirm-a"]
    plans = ["locked.json", "locked-competition.json"]
    inputs = [json.loads((root / f / "inputs.json").read_text()) for f in folders]
    assert inputs[0]["config"] == inputs[1]["config"]
    summaries = {}
    for folder, name, plan in zip(folders, names, plans):
        locked = json.loads((root / plan).read_text())
        weights = json.loads((root / folder / "weights.json").read_text())
        result = json.loads((root / folder / (which + ".json")).read_text())
        assert locked["weights"] == weights and locked["target"] == name
        assert locked["points"] == result["results"][name]["points"]
        assert locked["seed"] == result["seed"]
        ref = result["results"]["global"]
        summary = result["results"][name]
        n = summary["points"]
        paired = result["pairs"][name + " vs global"]
        summaries[name] = {"result": summary, "reference": ref, "paired": paired}
        if which == "prior":
            bounds = interval(summary["valid"], n, 0.025)
            summaries[name]["simultaneous_wilson"] = bounds
            summaries[name]["meets_99_simultaneous"] = bounds[0] > 0.99
            summaries[name]["meets_99_single"] = interval(summary["valid"], n)[0] > 0.99
            summaries[name]["motifs_noninferior"] = {
                k: paired[k]["ci95_pp"] is not None
                and paired[k]["ci95_pp"][0] > -5 * ref[k] / n
                for k in ["aromatic", "amide"]
            }
        else:
            ci = paired["exact"]["ci95_pp"]
            summaries[name]["recon_noninferior"] = ci is not None and ci[0] > -0.10
    indexes = set()
    values = [[], []]
    fail = Counter()
    disagree = Counter()
    aroms = Counter()
    overlap = Counter()
    it = [records(root / f / (which + ".jsonl.gz")) for f in folders]
    for x, y in zip(*it, strict=True):
        i = x["index"]
        assert i not in indexes and i == y["index"] and x["target"] == y["target"]
        indexes.add(i)
        if x["outputs"]["global"] != y["outputs"]["global"]:
            disagree["rows"] += 1
            if x["outputs"]["global"]["smiles"] != y["outputs"]["global"]["smiles"]:
                disagree["identities"] += 1
        for arr, w, k in zip(values, (x, y), names):
            r = w["outputs"][k]
            base = w["outputs"]["global"]
            arr.append(flags(r, w["target"]))
            if not r["smiles"]:
                fail[k + " / " + r["reason"]] += 1
            if base["rings"] and not r["rings"]:
                aroms[k + "/lost"] += 1
            if not base["rings"] and r["rings"]:
                aroms[
                    k
                    + ("/new_from_invalid" if not base["smiles"] else "/new_from_valid")
                ] += 1
        overlap[tuple(bool(v[-1][0]) for v in values)] += 1
    assert len(indexes) == 50000
    a, b = map(np.asarray, values)
    return {
        "arm_results": summaries,
        "matched_rows": len(indexes),
        "reference_differences": disagree,
        "competition_vs_gated": {
            k: paired_diff(a[:, i], b[:, i]) for i, k in enumerate(FLAGS)
        },
        "validity_overlap": {str(k): v for k, v in overlap.items()},
        "aromatic_changes": aroms,
        "failures": fail,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    data = {s: compare(args.root, s) for s in ("prior", "test")}
    (args.root / "comparison.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
