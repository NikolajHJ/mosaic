"""Log validity for 1,000 unconditional draws from the published compact VAE."""

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from rdkit import RDLogger
import torch


COUNT = 1000
SEED = 2026121001


def run(loader, out):
    if not (os.environ.get("PBS_JOBID") or os.environ.get("LSB_JOBID")):
        raise RuntimeError("Run in an allocated DTU HPC session")
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.error")
    spec = importlib.util.spec_from_file_location("compact_dec10", loader)
    sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    sampler.ASSETS = Path(os.environ["COMPACT_ASSETS"])
    model, decode = sampler.load("cpu")
    latents = sampler.random_points(COUNT, SEED)
    valid = []
    failures = Counter()
    with torch.no_grad(), (out / "validity.jsonl").open("x", encoding="utf-8") as stream:
        for batch in latents.split(16):
            output = decode(batch).harden(model.spec)
            for record in sampler.inspect_batch(output, model.spec):
                passes = bool(record.smiles)
                row = {"draw": len(valid), "valid": passes,
                       "smiles": record.smiles, "failure": record.failure_reason}
                stream.write(json.dumps(row) + "\n")
                valid.append(passes)
                if not passes:
                    failures[record.failure_reason or "unspecified"] += 1
            if len(valid) % 160 == 0:
                print(f"Decoded {len(valid)}/{COUNT}", flush=True)

    if len(valid) != COUNT:
        raise ValueError(f"Expected {COUNT} draws, got {len(valid)}")
    np.savez_compressed(out / "latent-draws.npz", z=latents.numpy(), valid=valid, seed=SEED)
    summary = {"draws": COUNT, "seed": SEED, "latent_dimensions": latents.shape[1],
               "valid": sum(valid), "invalid": COUNT - sum(valid),
               "valid_fraction": sum(valid) / COUNT, "failures": dict(failures)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
