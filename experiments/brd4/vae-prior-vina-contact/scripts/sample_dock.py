"""Sample the fixed-size DBMol prior and retain draws with usable Vina scores."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np
from rdkit import RDLogger
import torch

from mosaic.small_molecule.core.state import RelaxedGraph
from mosaic.small_molecule.Stage1.diagnostics import raw_readout
from mosaic.small_molecule.VAE.provider import load_provider
from score_vina import dock


SLOTS = 25
SAMPLES_PER_SHARD = 20
MAX_DRAWS = 50_000


@torch.inference_mode()
def run(shard, checkpoint, pocket, output):
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.error")
    output.mkdir(parents=True, exist_ok=True)
    records = sorted(output.glob("sample-*.npz"))
    accepted, prior_draw = len(records), 0
    if records:
        with np.load(records[-1], allow_pickle=False) as latest:
            prior_draw = int(latest["draw"])
    if accepted == SAMPLES_PER_SHARD:
        return
    provider = load_provider(checkpoint)
    generator = torch.Generator()
    box = json.loads((pocket / "box.json").read_text())
    receptor = pocket / "receptor.pdbqt"
    counts = Counter()

    with TemporaryDirectory(prefix="mosaic-prior-vina-") as work:
        for draw in range(prior_draw + 1, MAX_DRAWS + 1):
            # Each draw has its own seed so an interrupted shard can resume.
            seed = 17 + (shard - 1) * MAX_DRAWS + draw
            z = torch.randn((1, provider.latent_dim), generator=generator.manual_seed(seed))
            atoms, bonds = provider.decode_logits(z)
            slots = provider.occupancy_log_odds(atoms).argsort(
                descending=True, stable=True
            )[:SLOTS].sort().values
            x, e = (value.numpy() for value in provider.decode_slots(atoms, bonds, slots))
            _, readout = raw_readout(RelaxedGraph(jnp.asarray(x), jnp.asarray(e)))
            smiles = readout["canonical_smiles"]
            if not smiles or readout["fragment_count"] != 1:
                counts["invalid_or_disconnected"] += 1
                continue
            with TemporaryDirectory(dir=work) as dock_dir:
                try:
                    score = dock(smiles, receptor, box, Path(dock_dir) / "pose.pdbqt")
                except (ValueError, RuntimeError, TypeError, IndexError):
                    counts["docking_failed"] += 1
                    continue
            if not math.isfinite(score):
                counts["nonfinite_vina"] += 1
                continue

            accepted += 1
            path = output / f"sample-{accepted:03d}.npz"
            with path.with_suffix(".tmp").open("wb") as file:
                np.savez_compressed(file, X=x, E_upper=e, z=z.numpy()[0],
                                    slots=slots.numpy(), smiles=smiles, draw=draw,
                                    seed=seed, vina_kcal_mol=score)
            path.with_suffix(".tmp").replace(path)
            print(f"shard={shard} accepted={accepted} draw={draw}", flush=True)
            if accepted == SAMPLES_PER_SHARD:
                break
    print(json.dumps({"accepted": accepted, "last_draw": draw, "rejected_this_job": counts}), flush=True)
    if accepted != SAMPLES_PER_SHARD:
        raise RuntimeError(f"Shard {shard} reached {MAX_DRAWS} draws with only {accepted} Vina scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True)
    for name in ("checkpoint", "pocket", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    run(options.shard, options.checkpoint, options.pocket, options.output)

