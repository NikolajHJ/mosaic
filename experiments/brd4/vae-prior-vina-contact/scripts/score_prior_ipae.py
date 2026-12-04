"""Predict protein-pocket-frame iPAE for the exact molecules docked by Vina."""

import argparse
import json
import math
from pathlib import Path

import jax
import numpy as np

from mosaic.small_molecule.core.experiment import pocket_token_indices
from mosaic.small_molecule.core.features import prepare_context
from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
from mosaic.small_molecule.core.state import graph_from_hard
from protein_frame_pae import build_pae_loss


def read_graph(row):
    with np.load(row["archive"], allow_pickle=False) as archive:
        atoms, bonds = archive["X"], archive["E_upper"]
        if row["kind"] == "optimized":
            atoms, bonds = atoms[row["state"]], bonds[row["state"]]
    return graph_from_hard(atoms.argmax(axis=-1), bonds.argmax(axis=-1))


def run(args):
    jax.config.update("jax_default_matmul_precision", "highest")
    inputs = json.loads((args.attempt / "score-inputs.json").read_text())
    target = json.loads(args.target.read_text())
    if target["protein_sequence"] != inputs["protein_sequence"]:
        raise ValueError("iPAE and Boltz inputs refer to different target sequences")
    rows = [row for row in inputs["samples"] if row["group"] == args.group]
    if not rows:
        raise ValueError(f"Unknown group {args.group}")

    chains = (target["protein_sequence"],)
    model = FrozenProtenixTiny.load(cache_dir=args.cache)
    key = jax.random.key(1717)
    scorers = {}
    out = args.attempt / "ipae"
    out.mkdir(exist_ok=True)
    interim = out / f"group-{args.group:02d}.partial.jsonl"
    finished = out / f"group-{args.group:02d}.jsonl"
    with interim.open("w", buffering=1) as stream:
        for row in rows:
            if row["kind"] == "jq1":
                context, graph = prepare_context(
                    row["smiles"], protein_chains=chains, cache_dir=args.cache, input_name="jq1-ipae",
                )
            else:
                graph = read_graph(row)
                context = None
            if graph.n_atoms not in scorers:
                if context is None:
                    context, _ = prepare_context(
                        "C" * graph.n_atoms, protein_chains=chains, cache_dir=args.cache, input_name="stage1_residue_pae",
                    )
                frames = pocket_token_indices(context, target)
                scorers[graph.n_atoms] = build_pae_loss(
                    model, context, sampling_steps=20, weighted=False, protein_tokens=frames,
                )
            value, _ = scorers[graph.n_atoms](graph, key=key)
            score = float(value)
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite iPAE for {row['sample_id']}")
            stream.write(json.dumps({"sample_id": row["sample_id"], "protenix_ipae_angstrom": score}) + "\n")
            print(f"{row['sample_id']} {score:.3f}", flush=True)
    interim.replace(finished)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, type=int)
    for name in ("attempt", "target", "cache"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
