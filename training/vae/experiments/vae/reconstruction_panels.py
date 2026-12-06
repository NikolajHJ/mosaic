"""Evaluate named decoder arms on identical graph inputs and retain every outcome."""

import gzip
import json
from collections import Counter

import torch
from experiments.vae.reconstruction_study import size_bin
from experiments.vae.research_panel import score, summarize


@torch.no_grad()
def matched_panel(path, rows, spec, predict, *, batch_size=16):
    """Call predict(batch, offset) for each block of ordered source rows.

    The return item contains matched overall and input-size counts.
    Save one entry per input even when every arm fails sanitization.
    """
    sizes = {}
    with gzip.open(path, "wt", compresslevel=1) as stream:
        for i in range(0, len(rows), batch_size):
            block = rows[i : i + batch_size]
            results = [
                {
                    "index": r["index"],
                    "target": r["smiles"],
                    "target_atoms": r["atoms"],
                    "outputs": {},
                }
                for r in block
            ]
            identities = {}
            for name, logits in predict(block, i).items():
                hard = logits.harden(spec).to("cpu")
                for row, sample in zip(
                    results, zip(hard.atoms, hard.charges, hard.bonds), strict=True
                ):
                    a, c, b = (x.numpy() for x in sample)
                    key = (a.tobytes(), c.tobytes(), b.tobytes())
                    if key not in identities:
                        identities[key] = score((a, c, b), spec)
                    value = identities[key]
                    row["outputs"][name] = value
                    if row["target"] is not None:
                        stats = sizes.setdefault(
                            size_bin(row["target_atoms"]), {}
                        ).setdefault(name, Counter())
                        stats["points"] += 1
                        stats["valid"] += int(value["smiles"] is not None)
                        stats["exact"] += int(value["smiles"] == row["target"])
            for row in results:
                print(json.dumps(row, separators=(",", ":")), file=stream)
            if i % 4096 == 0:
                print(path.name, i + len(block), len(rows), flush=True)
    return {"target_size": sizes, **summarize(path)}
