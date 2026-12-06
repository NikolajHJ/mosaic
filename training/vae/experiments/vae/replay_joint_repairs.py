"""Verify proposed repair targets on saved invalid argmax draws without training."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from rdkit import rdBase
import torch

from latentmol.chemistry import inspect_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.experiments import write_json
from latentmol.guidance.verified_validity import repair_target


@torch.inference_mode()
def replay(args):
    source = json.loads(args.audit.read_bytes())
    draws = json.loads(args.draws.read_bytes())
    model, state = load_model(args.checkpoint, args.device)
    if (source["seed"] != draws["seed"] or source["panel"] != len(draws["argmax"])
            or source["updates"] != state["continuation"]["updates"]):
        raise ValueError("The audit does not match the saved evaluation checkpoint")
    groups = defaultdict(list)
    for row, failure in source["rows"].items():
        key = failure["detail"] or failure["reason"]
        groups[key].append(int(row))
    rng = random.Random(26120315)
    selected = sorted(row for key in sorted(groups)
                      for row in rng.sample(groups[key], min(args.per_failure, len(groups[key]))))
    bank = torch.randn(source["panel"], model.config.latent,
                       generator=torch.Generator().manual_seed(draws["seed"]))
    counts = defaultdict(Counter)
    details = []
    with rdBase.BlockLogs():
        for start in range(0,len(selected),16):
            batch = selected[start:start+16]
            output = model.decode(bank[batch].to(args.device))
            hard = output.harden(model.spec).to("cpu")
            logits = output.symmetric_bond_logits.cpu().numpy()
            for idx, row in enumerate(batch):
                atoms,charges,bonds = (v[idx].numpy() for v in (hard.atoms,hard.charges,hard.bonds))
                observed = inspect_graph(atoms,charges,bonds,model.spec)
                expected = source["rows"][str(row)]
                if observed.failure_reason != expected["reason"] or observed.detail != expected["detail"]:
                    raise ValueError(f"Replay differs from the original audit at row {row}")
                key = observed.detail or observed.failure_reason
                counts[key]["attempts"] += 1
                entry = dict(row=row, failure=key, modes={})
                for mode in ("combined","valence","joint"):
                    _,edits,kind = repair_target(atoms,charges,bonds,logits[idx],model.spec,mode)
                    entry["modes"][mode] = kind
                    if not edits:
                        continue
                    target = bonds.copy()
                    for i,j,label in edits:
                        target[i,j] = target[j,i] = label
                    if not inspect_graph(atoms,charges,target,model.spec).smiles:
                        raise RuntimeError(f"Unverified target from {mode} at row {row}")
                    counts[key][mode] += 1
                    counts[key][f"{mode}_{kind}"] += 1
                details.append(entry)
    write_json(args.output, dict(updates=source["updates"], seed=draws["seed"], counts=counts, rows=details))
    print(json.dumps(counts,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit","draws","checkpoint","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-failure", type=int, default=32)
    parser.add_argument("--threads", type=int, default=3)
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    replay(arguments)
