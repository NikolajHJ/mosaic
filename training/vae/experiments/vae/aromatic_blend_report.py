"""Paired uncertainty on the independent confirmation panel for a selected blend."""

import json
import math
from pathlib import Path
import sys

from experiments.vae.motif_fade_audit import transitions


def difference(gained, lost, n):
    net = gained-lost
    # Paired normal interval over eval rows, conditional on this training run.
    se = math.sqrt(max(0, gained+lost-net*net/n) / (n*(n-1)))
    return dict(gained=gained, lost=lost, difference=net/n,
                interval=[net/n-1.96*se, net/n+1.96*se])


def compare(root):
    ds = [root / f"confirm-{a}" for a in ("0", "0.25")]
    panels = [json.loads((d / "quality-panel.jsonl").read_bytes()) for d in ds]
    draws = [json.loads((d / "draws.json").read_bytes()) for d in ds]
    before, after = draws
    changes = transitions(before, after)
    metrics = {}
    for field in ("prior_points","validation_points","seed","categorical_seed","validation_rows","dataset_sha256"):
        if panels[0][field] != panels[1][field]:
            raise ValueError(f"Different confirmation panels: {field}")
    for a,p in zip(("fixed","quarter"),panels):
        cat = p["prior_categorical_motifs"]
        metrics[a] = dict(aromatic=cat["distinct_valid_aromatic"], amide=cat["distinct_valid_amide"],
                          sampled=cat["valid"], argmax=p["prior_valid"], exact=p["reconstruction_exact"],
                          scaffolds=cat["distinct_nonempty_scaffolds"], argmax_failures=p["prior_failures"])
    from experiments.vae.motif_fade_audit import labels
    from rdkit import rdBase
    intervals = {}
    for field in ("argmax", "categorical", "reconstruction"):
        with rdBase.BlockLogs():
            if field == "reconstruction":
                pairs = [(a == t, b == t) for a,b,t in zip(before[field],after[field],before["targets"],strict=True)]
            elif field == "argmax":
                pairs = [(bool(a), bool(b)) for a,b in zip(before[field],after[field],strict=True)]
            else:
                pairs = [(labels(a)[0],labels(b)[0]) for a,b in zip(before[field],after[field],strict=True)]
        intervals[field] = difference(sum(not a and b for a,b in pairs),sum(a and not b for a,b in pairs),len(pairs))
    c = changes["categorical"]["aromatic"]
    intervals["sampled_aromatic_presence"] = difference(sum(v for k,v in c.items() if k.startswith("gained")),
        sum(v for k,v in c.items() if k.startswith("lost")),panels[0]["prior_points"])
    result = dict(metrics=metrics, paired=intervals, transitions=changes)
    (root/"blend-confirmation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
