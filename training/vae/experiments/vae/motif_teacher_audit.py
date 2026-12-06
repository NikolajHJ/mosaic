"""Does the frozen prior teacher support the parental amide carbonyl on held-out sites?"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from rdkit import rdBase

from experiments.vae.motif_fade_audit import AMIDE, labels
from experiments.vae.whole_ring import molecule
from latentmol.chemistry import inspect_graph
from latentmol.evaluation.evaluate import load_model
from latentmol.training.prior_repair import parent_prior_targets


def verified(path, digest):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint digest mismatch")
    model, _ = load_model(path, "cpu")
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def audit(root):
    production = root / "vae-aromatic-continuation-20261127a/segment/aromatic-panel"
    data = [json.loads((production / f"draws-{n}.json").read_bytes()) for n in (0, 2000)]
    before, after = data
    if before["seed"] != after["seed"] or before["validation_rows"] != after["validation_rows"]:
        raise ValueError("Panel mismatch")
    receipt = json.loads((root / "vae-e48-attention-20261126a/segment/latest.json").read_bytes())
    parent = verified(Path(receipt["checkpoint"]), receipt["sha256"])
    config = json.loads(Path("experiments/vae/epoch48-seven-round-generated-roundtrip.json").read_bytes())
    ref = config["prior_only"]["guidance"]["reference"]
    teacher = verified(Path(ref["path"]), ref["sha256"])
    z = torch.randn(len(before["argmax"]), parent.config.latent, generator=torch.Generator().manual_seed(before["seed"]))
    groups = {"lost_to_valid": [], "retained": []}
    with rdBase.BlockLogs():
        for i, (old, new) in enumerate(zip(before["argmax"], after["argmax"], strict=True)):
            if labels(old)[2] and labels(new)[0]:
                groups["retained" if labels(new)[2] else "lost_to_valid"].append(i)
        result = {}
        for name, rows in groups.items():
            stats = Counter(population=len(rows))
            selected = random.Random(943).sample(rows, min(192, len(rows)))
            for start in range(0, len(selected), 16):
                ids = selected[start:start + 16]
                hard = parent.decode(z[ids]).harden(parent.spec)
                _, targets, valid = parent_prior_targets(teacher, z[ids])
                for row, idx in enumerate(ids):
                    a, c, b = (f[row] for f in (hard.atoms, hard.charges, hard.bonds))
                    if inspect_graph(a, c, b, parent.spec).smiles != before["argmax"][idx]:
                        stats["cpu_decode_differs"] += 1
                        continue
                    if not valid[row]:
                        stats["teacher_invalid_no_ce"] += 1
                        continue
                    mol = molecule(a.numpy(), c.numpy(), b.numpy(), parent.spec)
                    carbon, oxygen, _ = mol.GetSubstructMatch(AMIDE)
                    i, j = a.nonzero().flatten()[[carbon, oxygen]].tolist()
                    if not (targets.atoms[row, i] and targets.atoms[row, j]):
                        stats["teacher_slot_absent_no_bond_ce"] += 1
                        continue
                    label = parent.spec.bond_names[int(targets.bonds[row, i, j])]
                    stats["teacher_bond_" + label] += 1
                    if a[i] != targets.atoms[row, i] or a[j] != targets.atoms[row, j]:
                        stats["occupied_pair_different_elements"] += 1
            result[name] = dict(stats, sampled=len(selected))
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])), indent=2))
