"""Compare matched motif training trajectories and report where original motifs went."""

import json
from pathlib import Path
from statistics import mean
import sys

from experiments.vae.motif_fade_audit import transitions


def read(path):
    return json.loads(path.read_bytes())


def compare(root, *, teacher_only=False):
    offsets = (0, 512, 1000, 2000)
    panels, draws, timing, identities = {}, {}, {}, {}
    arms = ("fixed", "teacher_mask") if teacher_only else ("base", "fixed", "refresh", "refresh_amide")
    for arm in arms:
        directory = root / arm
        report = read(directory / "summary.json")
        fork = read(directory / "fork.json")
        if (report["segment_updates"] != 2000 or report["updates"] != 649862
                or report["stop_reason"] != "update_budget_reached"):
            raise ValueError(f"Incomplete arm: {arm}")
        identities[arm] = (fork["expanded_resume"], report["dataset_sha256"], report["row"],
                           report["batch_size"], report["microbatch_size"])
        rows = [json.loads(line) for line in (directory / "training.jsonl").read_text().splitlines()]
        if len(rows) != 2000:
            raise ValueError(f"Missing training rows: {arm}")
        timing[arm] = mean(r["seconds"] for r in rows[8:])
        panel_dir = directory / "motif-panel"
        panels[arm] = {p["updates"] - 647862: p for line in (panel_dir / "quality-panel.jsonl").read_text().splitlines()
                       if (p := json.loads(line))}
        draws[arm] = {}
        for n in offsets:
            if not read(panel_dir / f"decision-{n}.json")["passed"]:
                raise ValueError(f"{arm} failed production quality at {n}")
            draws[arm][n] = read(panel_dir / f"draws-{n}.json")
        if draws[arm][0] != draws[arms[0]][0] or identities[arm] != identities[arms[0]]:
            raise ValueError(f"Different initial panel, parent, data cursor, or training batch: {arm}")
    def metrics(p):
        cat = p["prior_categorical_motifs"]
        return dict(aromatic=cat["distinct_valid_aromatic"], amide=cat["distinct_valid_amide"],
                    sampled_valid=cat["valid"], argmax_valid=p["prior_valid"],
                    exact=p["reconstruction_exact"], scaffolds=cat["distinct_nonempty_scaffolds"])
    result = {}
    pairs = (("fixed", "teacher_mask"),) if teacher_only else (
        ("base", "fixed"), ("fixed", "refresh"), ("refresh", "refresh_amide"),
        ("fixed", "refresh_amide"), ("base", "refresh_amide"))
    for control, arm in pairs:
        points = {}
        for offset in offsets[1:]:
            a, b = metrics(panels[control][offset]), metrics(panels[arm][offset])
            points[offset] = dict(delta={k: b[k] - a[k] for k in a},
                                  transitions=transitions(draws[control][offset], draws[arm][offset]))
        d = points[2000]["delta"]
        result[f"{arm}_vs_{control}"] = dict(panels=points, runtime_ratio=timing[arm] / timing[control],
            endpoint_checks=dict(both_motifs=d["aromatic"] > 0 and d["amide"] > 0,
                sampled_validity=d["sampled_valid"] / 16384 >= -0.02,
                argmax_validity=d["argmax_valid"] / 16384 >= -0.02, reconstruction=d["exact"] / 2048 >= -0.005,
                scaffolds_preserved=d["scaffolds"] >= 0))
    output = dict(arms={arm: {n: metrics(panels[arm][n]) for n in offsets} for arm in panels},
                  differences=result, seconds_per_update=timing,
                  prefix_identical={a: draws[a][512] == draws["fixed"][512] for a in arms if a not in ("base", "fixed")})
    filename = "teacher-comparison.json" if teacher_only else "comparison.json"
    (root / filename).write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), teacher_only="--teacher-only" in sys.argv[2:])
