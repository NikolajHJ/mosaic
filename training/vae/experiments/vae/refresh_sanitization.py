"""Paired raw-graph forensics at the matched fixed and refreshed endpoints."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from latentmol.chemistry import _label_molecule, inspect_graph
from latentmol.evaluation.evaluate import load_model


def signature(a, c, b, spec):
    slots = np.flatnonzero(a)
    if not len(slots):
        return "empty", False, []
    raw = _label_molecule(a, c, b[np.ix_(slots, slots)], spec, slots)
    Chem.GetSymmSSSR(raw)
    bridges = [(slots[e.GetBeginAtomIdx()], slots[e.GetEndAtomIdx()]) for e in raw.GetBonds()
               if e.GetIsAromatic() and not e.IsInRing()]
    with rdBase.BlockLogs():
        try:
            Chem.SanitizeMol(raw)
        except (RuntimeError, ValueError) as exc:
            return type(exc).__name__, False, bridges
    valid = inspect_graph(a, c, b, spec).smiles is not None
    return ("valid" if valid else "other"), bool(valid and rdMolDescriptors.CalcNumAromaticRings(raw)), bridges


@torch.inference_mode()
def run(study, output, draws):
    models = []
    for arm in ("fixed", "refresh"):
        receipt = json.loads((study / arm / "latest.json").read_bytes())
        path = Path(receipt["checkpoint"])
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == receipt["sha256"]
        models.append(load_model(path, "cpu")[0].eval())
    spec = models[0].spec
    z = torch.randn(16384, models[0].config.latent, generator=torch.Generator().manual_seed(26112701))
    z = z[:draws]
    counts = Counter()
    for chunk in z.split(16):
        logits = [m.decode(chunk) for m in models]
        hard = [o.harden(spec) for o in logits]
        ar = spec.bond_names.index("AROMATIC")
        for row in range(len(chunk)):
            graphs = [[f[row].numpy() for f in (h.atoms, h.charges, h.bonds)] for h in hard]
            results = [signature(*g, spec) for g in graphs]
            for name, (reason, arom, bridges) in zip(("fixed", "refresh"), results):
                counts[f"{name}_{reason}"] += 1
                counts[f"{name}_valid_aromatic"] += arom
                counts[f"{name}_aromatic_off_ring"] += bool(bridges)
            if results[0][0] != "valid" or results[1][0] in ("valid", "other", "empty"):
                continue
            counts["new_sanitization"] += 1
            counts["new_" + results[1][0]] += 1
            a, c, b = graphs[1]
            orig = graphs[0][2]
            # Change only newly aromatic edge labels, first off-ring, then anywhere.
            # Restrict replacements to pre-existing bonds and identical endpoint chemistry.
            for scope in ("off_ring", "any"):
                trial = b.copy()
                edges = results[1][2] if scope == "off_ring" else zip(*np.where(np.triu(b == ar, 1)))
                for i, j in edges:
                    if (orig[i,j] not in (0, ar) and np.array_equal(graphs[0][0][[i,j]], a[[i,j]])
                            and np.array_equal(graphs[0][1][[i,j]], c[[i,j]])):
                        trial[i,j] = trial[j,i] = orig[i,j]
                counts["valid_after_" + scope] += signature(a,c,trial,spec)[0] == "valid"
    output.write_text(json.dumps(dict(draws=len(z), counts=counts), indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
