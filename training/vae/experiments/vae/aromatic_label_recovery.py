"""Bounded inference diagnostic for invalid raw aromatic labels on existing bonds."""

from collections import Counter
from itertools import combinations, product
import heapq
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch

from experiments.vae.aromatic_blend import endpoint, interpolate
from latentmol.chemistry import inspect_graph
from latentmol.sampling import sample_hard_graph


def verified_smiles(result):
    if result.smiles and Chem.MolFromSmiles(result.smiles) is not None:
        return result.smiles
    return None


def recover(a, c, b, logits, spec, *, budget=32):
    original = inspect_graph(a, c, b, spec)
    raw = verified_smiles(original)
    if raw or original.failure_reason != "sanitization":
        return raw, raw, 0, 0
    aromatic = spec.bond_names.index("AROMATIC")
    alternatives = [spec.bond_names.index(k) for k in ("SINGLE", "DOUBLE")]
    choices = []
    for i, j in zip(*np.where(np.triu(b == aromatic, 1))):
        opts = [(float(logits[i,j,aromatic] - logits[i,j,k]), int(i), int(j), k) for k in alternatives]
        choices.append(sorted(opts))
    # Prefer few edits, then least loss of decoder support. Bound the search even
    # for very dense invalid graphs. No changes to occupancy, elements or topology.
    choices = sorted(choices)[:8]
    tries = 0
    for depth in range(1, min(3, len(choices))+1):
        paths = (path for group in combinations(choices, depth) for path in product(*group))
        for path in heapq.nsmallest(budget-tries, paths, key=lambda p: sum(e[0] for e in p)):
            trial = b.copy()
            for _, i, j, k in path:
                trial[i,j] = trial[j,i] = k
            tries += 1
            smiles = verified_smiles(inspect_graph(a,c,trial,spec))
            if smiles:
                return None, smiles, depth, tries
        if tries >= budget:
            break
    return None, None, 0, tries


@torch.inference_mode()
def evaluate(study, arm, output, draws=1024, seed=29112638):
    model = endpoint(study, "fixed" if arm == "half" else arm)
    if arm == "half":
        interpolate(model, endpoint(study, "refresh"), 0.5)
    z = torch.randn(draws,model.config.latent,generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator().manual_seed(seed + 1)
    rows = {"argmax": [], "categorical": []}
    with rdBase.BlockLogs():
        for points in z.split(16):
            out = model.decode(points)
            logits = out.symmetric_bond_logits.numpy()
            for key, hard in (("argmax", out.harden(model.spec)),
                              ("categorical", sample_hard_graph(out,model.spec,generator=rng))):
                for i, (a,c,b) in enumerate(zip(hard.atoms,hard.charges,hard.bonds)):
                    rows[key].append(recover(a.numpy(),c.numpy(),b.numpy(),logits[i],model.spec))
    by_policy = {}
    for key, attempts in rows.items():
        def summarize(index):
            valid = [r[index] for r in attempts if r[index]]
            aromatic = {s for s in set(valid) if rdMolDescriptors.CalcNumAromaticRings(Chem.MolFromSmiles(s))}
            return dict(valid=len(valid), distinct_valid_aromatic=len(aromatic))
        by_policy[key] = dict(raw=summarize(0), recovered=summarize(1), edits=Counter(r[2] for r in attempts))
    output.write_text(json.dumps(dict(draws=draws,seed=seed,arm=arm,results=by_policy,rows=rows)))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), *map(int, sys.argv[4:]))
