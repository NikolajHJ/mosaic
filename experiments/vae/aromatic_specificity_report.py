"""Report matched aromatic yield and guard outcomes, including stopped arms."""

import json
from pathlib import Path
import sys

from experiments.vae.motif_fade_audit import transitions


def read(path):
    return json.loads(path.read_bytes())


def compare(control, trial, output):
    dirs = [control, trial]
    forks = [read(d / "fork.json") for d in dirs]
    if forks[0]["expanded_resume"] != forks[1]["expanded_resume"]:
        raise ValueError("Different parent checkpoints")
    reports = [read(d / "summary.json") for d in dirs]
    for k in ("dataset_sha256", "batch_size", "microbatch_size"):
        if reports[0][k] != reports[1][k]:
            raise ValueError(f"Different {k}")
    panels = [{p["updates"] - 647862: p for l in (d / "motif-panel/quality-panel.jsonl").read_text().splitlines()
               if (p := json.loads(l))} for d in dirs]
    result = {}
    for n in sorted(panels[0].keys() & panels[1].keys()):
        a, b = [p[n] for p in panels]
        if a["row"] != b["row"] or a["categorical_seed"] != b["categorical_seed"]:
            raise ValueError("Different data cursor or sampling seed")
        draws = [read(d / f"motif-panel/draws-{n}.json") for d in dirs]
        if n <= 512 and draws[0] != draws[1]:
            raise ValueError("Common-prefix draws differ")
        comparisons = transitions(*draws)
        def metrics(p):
            c = p["prior_categorical_motifs"]
            return dict(aromatic=c["distinct_valid_aromatic"], amide=c["distinct_valid_amide"],
                        valid=c["valid"], argmax=p["prior_valid"], exact=p["reconstruction_exact"],
                        scaffolds=c["distinct_nonempty_scaffolds"], failures=p["prior_failures"])
        m, t = metrics(a), metrics(b)
        gates = dict(aromatic=t["aromatic"] > m["aromatic"],
                     sampled=(t["valid"]-m["valid"])/b["prior_points"] >= -0.02,
                     argmax=(t["argmax"]-m["argmax"])/b["prior_points"] >= -0.02,
                     reconstruction=(t["exact"]-m["exact"])/b["validation_points"] >= -0.005,
                     parent_quality=read(trial / f"motif-panel/decision-{n}.json")["passed"])
        result[n] = dict(fixed=m, trial=t, paired=comparisons, checks=gates)
    passed = 2000 in result and all(result[2000]["checks"].values())
    output.write_text(json.dumps(dict(passed=passed, last_update=max(result), panels=result), indent=2))


if __name__ == "__main__":
    compare(*(Path(a) for a in sys.argv[1:]))
