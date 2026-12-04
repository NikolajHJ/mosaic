"""Print per-scorer ablation and visited-state summaries from a DTU output root."""
from itertools import permutations
import json
from pathlib import Path
from statistics import mean, median
import sys


def contributions(scores):
    """Average the marginal loss change over all six channel orders."""
    phi = [0.] * 3
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            nxt = mask | (1 << i)
            phi[i] += (scores[nxt] - scores[mask]) / 6
            mask = nxt
    return phi


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    for file in sorted(root.glob("*/finished.json")):
        case = file.parent
        done = read(file)
        if done["native_shutdown"] != "graceful":
            raise ValueError(f"Check worker shutdown for {case}")
        if case.name.endswith("screen"):
            panel = read(case / "ablation.json")
            for valid in (True, False):
                rows = [r for r in panel["rows"] if r["valid"] == valid]
                if not rows:
                    continue
                effects = list(zip(*(contributions(r["losses"]) for r in rows)))
                yield dict(case=case.name, valid=valid, states=len(rows),
                           median_abs_gap=median(abs(r["losses"][7]-r["losses"][0]) for r in rows),
                           aligned_median_abs_gap=median(abs(r["losses"][7]-r["aligned"]) for r in rows),
                           signed_mean=dict(zip(panel["bits"], map(mean, effects))),
                           mean_abs={k: mean(map(abs, v)) for k,v in zip(panel["bits"], effects)})
        else:
            for arm, summary in done["arms"].items():
                rows = [read(p) for p in sorted((case/arm).glob("step-*.json"))]
                if [r["step"] for r in rows] != list(range(31)):
                    raise ValueError(f"Incomplete arm {case}/{arm}")
                yield dict(case=case.name, arm=arm, **summary,
                           improvement=rows[0]["hard_contact"]-summary["best_valid_hard"],
                           valid_median_abs_gap=median(abs(r["gap"]) for r in rows if r["valid"]),
                           update_seconds=sum(r["elapsed_seconds"] for r in rows[1:]),
                           update_calls=sum(sum(r["calls"].values()) for r in rows[1:]))


if __name__ == "__main__":
    for record in summarize(Path(sys.argv[1])):
        print(json.dumps(record, allow_nan=False))
