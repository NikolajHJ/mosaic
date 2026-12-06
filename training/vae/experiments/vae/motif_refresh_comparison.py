"""Compare matched motif training trajectories and report where original motifs went."""

import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.vae.motif_fade_audit import transitions


def read(path):
    return json.loads(path.read_bytes())


def compare(root, *, teacher_only=False, output_path=None):
    offsets = (0, 512, 1000, 2000)
    panels, draws, timing, identities, status = {}, {}, {}, {}, {}
    arms = ("fixed", "teacher_mask") if teacher_only else ("base", "fixed", "refresh", "refresh_amide")
    for arm in arms:
        directory = root / arm
        report = read(directory / "summary.json")
        fork = read(directory / "fork.json")
        last, reason = report["segment_updates"], report["stop_reason"]
        if (last not in offsets[1:] or report["updates"] != 647862 + last
                or reason not in ("update_budget_reached", "quality_guard_failed")
                or (reason == "update_budget_reached" and last != 2000)):
            raise ValueError(f"Unrecognized termination: {arm}")
        rows = [json.loads(line) for line in (directory / "training.jsonl").read_text().splitlines()]
        if len(rows) != last:
            raise ValueError(f"Missing training rows: {arm}")
        timing[arm] = mean(r["seconds"] for r in rows[8:])
        panel_dir = directory / "motif-panel"
        panels[arm] = {p["updates"] - 647862: p for line in (panel_dir / "quality-panel.jsonl").read_text().splitlines()
                       if (p := json.loads(line))}
        expected = [n for n in offsets if n <= last]
        if sorted(panels[arm]) != expected or panels[arm][last]["row"] != report["row"]:
            raise ValueError(f"Missing panel or mismatched terminal cursor: {arm}")
        identities[arm] = (fork["expanded_resume"], report["dataset_sha256"], panels[arm][0]["row"],
                           report["batch_size"], report["microbatch_size"])
        status[arm] = dict(last_offset=last, stop_reason=reason, passed_all_guards=reason == "update_budget_reached")
        draws[arm] = {}
        for n in expected:
            passed = read(panel_dir / f"decision-{n}.json")["passed"]
            if passed != (n != last or reason == "update_budget_reached"):
                raise ValueError(f"Recorded guard disagrees with termination: {arm} at {n}")
            draws[arm][n] = read(panel_dir / f"draws-{n}.json")
        if draws[arm][0] != draws[arms[0]][0] or identities[arm] != identities[arms[0]]:
            raise ValueError(f"Different initial panel, parent, data cursor, or training batch: {arm}")
    def metrics(p):
        cat = p["prior_categorical_motifs"]
        arg = p["prior_argmax_motifs"]
        return dict(aromatic=cat["distinct_valid_aromatic"], amide=cat["distinct_valid_amide"],
                    argmax_aromatic=arg["distinct_valid_aromatic"], argmax_amide=arg["distinct_valid_amide"],
                    sampled_valid=cat["valid"], argmax_valid=p["prior_valid"],
                    exact=p["reconstruction_exact"], scaffolds=cat["distinct_nonempty_scaffolds"])
    result = {}
    pairs = (("fixed", "teacher_mask"),) if teacher_only else (
        ("base", "fixed"), ("fixed", "refresh"), ("refresh", "refresh_amide"),
        ("fixed", "refresh_amide"), ("base", "refresh_amide"))
    for control, arm in pairs:
        points = {}
        for offset in offsets[1:]:
            if offset not in panels[control] or offset not in panels[arm]:
                continue
            left, right = panels[control][offset], panels[arm][offset]
            if any(left[k] != right[k] for k in ("row", "categorical_seed", "prior_points", "validation_points")):
                raise ValueError(f"Unmatched panel: {arm} vs {control} at {offset}")
            a, b = metrics(panels[control][offset]), metrics(panels[arm][offset])
            points[offset] = dict(delta={k: b[k] - a[k] for k in a},
                                  transitions=transitions(draws[control][offset], draws[arm][offset]))
        checks = None
        if 2000 in points:
            d = points[2000]["delta"]
            n_prior, n_val = panels[arm][2000]["prior_points"], panels[arm][2000]["validation_points"]
            checks = dict(both_arms_passed_all_guards=all(status[a]["passed_all_guards"] for a in (arm, control)),
                          both_motifs=d["aromatic"] > 0 and d["amide"] > 0,
                          sampled_validity=d["sampled_valid"] / n_prior >= -0.02,
                          argmax_validity=d["argmax_valid"] / n_prior >= -0.02,
                          reconstruction=d["exact"] / n_val >= -0.005,
                          scaffolds_preserved=d["scaffolds"] >= 0)
        result[f"{arm}_vs_{control}"] = dict(panels=points, runtime_ratio=timing[arm] / timing[control],
            endpoint_checks=checks, last_common_offset=max(points))
    output = dict(arms={arm: {n: metrics(p) for n, p in arm_panels.items()} for arm, arm_panels in panels.items()},
                  status=status, target_offset=2000,
                  differences=result, seconds_per_update=timing,
                  prefix_identical={a: draws[a][512] == draws["fixed"][512] for a in arms if a not in ("base", "fixed")})
    filename = "teacher-comparison.json" if teacher_only else "comparison.json"
    if not all(output["prefix_identical"].values()):
        raise ValueError("Treatment diverged before the common-prefix checkpoint")
    destination = output_path or root / filename
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2))
    temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--teacher-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    compare(args.root, teacher_only=args.teacher_only, output_path=args.output)
