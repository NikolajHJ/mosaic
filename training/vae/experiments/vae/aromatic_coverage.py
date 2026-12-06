"""Measure the ceiling of bounded aromatic edits on raw prior graphs."""

import argparse
from collections import Counter
import json
import time

import numpy as np
from rdkit import rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from latentmol.chemistry import _label_molecule
from latentmol.evaluation.evaluate import load_model
from latentmol.guidance.aromatic_sites import aromatic_candidates, verify_aromatic_assignment
from latentmol.guidance.motif_completion import _completion_targets, _valid


@torch.inference_mode()
def run(model, *, draws, seed, batch_size):
    device = next(model.parameters()).device
    spec = model.spec
    aromatic = spec.bond_names.index("AROMATIC")
    generator = torch.Generator().manual_seed(seed)
    counts = Counter(draws=draws)
    tally = Counter()
    for chunk in torch.randn(draws, model.config.latent, generator=generator).split(batch_size):
        out = model.decode(chunk.to(device))
        hard = out.harden(spec).to("cpu")
        logits = out.symmetric_bond_logits.cpu().numpy()
        with rdBase.BlockLogs():
            for atoms, charges, bonds, logits_row in zip(hard.atoms.numpy(), hard.charges.numpy(),
                                                        hard.bonds.numpy(), logits, strict=True):
                slots = np.flatnonzero(atoms)
                if not len(slots):
                    continue
                mol = _label_molecule(atoms, charges, bonds[np.ix_(slots, slots)], spec, slots)
                if not _valid(mol):
                    continue
                counts["valid"] += 1
                if rdMolDescriptors.CalcNumAromaticRings(mol):
                    counts["already_aromatic"] += 1
                    continue
                started = time.perf_counter()
                current, _ = _completion_targets(atoms, charges, bonds, spec, True, False,
                    max_candidates=1, preserve_ring_environment=True)
                counts["online_sites"] += bool(current)
                tally["online_seconds"] += time.perf_counter() - started
                for closures, key in ((False, "broad_existing"), (True, "one_closure")):
                    started = time.perf_counter()
                    candidates = aromatic_candidates(mol, slots, logits_row, aromatic, closures=closures)
                    counts[key + "_candidates"] += bool(candidates)
                    for _, edges in candidates:
                        edited = bonds.copy()
                        for i, j, label in edges:
                            edited[i, j] = edited[j, i] = label
                        if verify_aromatic_assignment(atoms, charges, edited, spec, edges):
                            counts[key + "_verified"] += 1
                            if not current:
                                counts[key + "_new_vs_online"] += 1
                            counts[key + f"_length_{len(edges)}"] += 1
                            break
                    tally[key + "_seconds"] += time.perf_counter() - started
    return dict(counts=counts, search_seconds=tally, draw_seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026112643)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, _ = load_model(args.checkpoint, args.device)
    report = run(model.eval(), draws=args.draws, seed=args.seed, batch_size=args.batch_size)
    with open(args.output, "x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report))
