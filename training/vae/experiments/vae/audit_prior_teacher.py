"""Replay the saved invalid sweep draws and measure label-level teacher conflicts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from experiments.vae.submit_bridge_confirmation import PARENTS
from latentmol.chemistry import inspect_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.guidance.prior_validity import failure_family, hard_arrays, over_budget
from latentmol.guidance.verified_validity import repair_target
from latentmol.training.prior_repair import parent_prior_targets


@torch.inference_mode()
def audit(folder, name, teacher):
    import hashlib
    path = folder / (name + "-checkpoint-000650422.pt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PARENTS[name]
    model, _ = load_model(path, "cpu", teacher.spec)
    draws = json.loads((folder / (name + "-draws.json")).read_bytes())
    z = torch.randn(len(draws["argmax"]), model.config.latent,
                    generator=torch.Generator().manual_seed(draws["seed"]))
    invalid = [i for i, s in enumerate(draws["argmax"]) if s is None]
    groups, costs = defaultdict(Counter), defaultdict(list)
    for start in range(0, len(invalid), 16):
        ids = invalid[start:start+16]
        out = model.decode(z[ids])
        _, old, eligible = parent_prior_targets(teacher, z[ids])
        scores = out.symmetric_bond_logits.numpy()
        for k, (a,c,b) in enumerate(hard_arrays(out, model.spec)):
            verdict = inspect_graph(a,c,b,model.spec)
            family = failure_family(verdict)
            counts = groups[family]
            if (verdict.detail or verdict.failure_reason) != draws["argmax_failure_detail"][ids[k]]:
                counts["replay_mismatch"] += 1
                continue
            counts["rows"] += 1
            counts["excess_neighbors"] += int(bool(len(over_budget(a,c,b,model.spec,False)[0])))
            counts["isolated_atom"] += int(np.any((a != 0) & ~(b != 0).any(-1)))
            _, edits, kind = repair_target(a,c,b,scores[k],model.spec,"joint",observed=verdict)
            counts[kind or "unresolved"] += 1
            counts["one_edit"] += int(len(edits)==1)
            for i,j,label in edits:
                costs[family].append(float(scores[k,i,j,b[i,j]]-scores[k,i,j,label]))
                if eligible[k] and old.atoms[k,i] and old.atoms[k,j]:
                    counts["teacher_edges"] += 1
                    counts["teacher_disagrees"] += int(old.bonds[k,i,j] != label)
                    counts["teacher_favors_original"] += int(old.bonds[k,i,j] == int(b[i,j]))
    return {key: dict(counts, median_edit_logit_gap=float(np.median(costs[key])) if costs[key] else None)
            for key, counts in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    torch.set_num_threads(4)
    teacher, _ = load_model(folder/"teacher.pt", "cpu")
    teacher.requires_grad_(False)
    results = {}
    for name in ("control", "wide64"):
        results[name] = audit(folder, name, teacher)
        print(name, results[name], flush=True)
    (folder/"teacher-audit.json").write_text(json.dumps(results, indent=2))
