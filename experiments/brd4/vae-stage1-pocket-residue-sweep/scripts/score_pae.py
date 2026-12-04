"""Read protein-frame to ligand PAE for each saved hard graph."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from mosaic.small_molecule.core.experiment import pocket_token_indices
from mosaic.small_molecule.core.features import prepare_context
from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
from mosaic.small_molecule.core.state import graph_from_hard
from protein_frame_pae import build_pae_loss


def main(args):
    with (args.stage / "hard_readouts.jsonl").open() as stream:
        readouts = [json.loads(line) for line in stream][:args.limit]
    target = json.loads((args.stage / "target.json").read_text())
    first = readouts[0]
    count = len(first["element_indices"])
    context, _ = prepare_context(
        "C" * count, protein_chains=(target["protein_sequence"],),
        cache_dir=args.cache, input_name="stage1_residue_pae",
    )
    model = FrozenProtenixTiny.load(cache_dir=args.cache)
    frames = pocket_token_indices(context, target)
    expected_bins = np.asarray(context.base_features["has_frame"])[list(frames)]
    frames = tuple(i for i, present in zip(frames, expected_bins, strict=True) if present)
    score = build_pae_loss(model, context, sampling_steps=20, weighted=False, protein_tokens=frames)
    key = jax.random.key(1717)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps({
        "method": "Protenix-Tiny geometry-off raw-argmax diagnostic",
        "alignment": "valid BRD4 pocket protein frames only",
        "sampling_steps": 20, "seed": 1717, "protein_tokens": frames,
        "ligand_tokens": context.ligand_token_indices, "model": model.identities,
    }, indent=2) + "\n")
    cache = {}
    with (args.output / "pae.jsonl").open("x", buffering=1) as stream:
        for record in readouts:
            identity = (tuple(record["element_indices"]), tuple(record["bond_upper_indices"]))
            if identity not in cache:
                graph = graph_from_hard(*identity)
                value, aux = score(graph, key=key)
                slots = np.asarray(aux["per_slot_pae"])
                pairs = np.asarray(aux["protein_frame_pair_pae"])
                if not np.isfinite(slots).all() or not np.isfinite(pairs).all():
                    cache[identity] = {"pocket_to_ligand_pae_angstrom": None, "pae_status": "nonfinite"}
                else:
                    cache[identity] = {
                        "pocket_to_ligand_pae_angstrom": float(value), "pae_status": "ok",
                        "per_slot_pae_angstrom": slots.tolist(),
                        "protein_frame_pair_pae_angstrom": pairs.tolist(),
                        "evaluated_state": record["state"],
                    }
            stream.write(json.dumps({"state": record["state"]} | cache[identity], allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())

