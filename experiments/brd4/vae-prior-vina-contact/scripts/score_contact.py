"""Score both contact directions for the retained relaxed graphs in one GPU pass."""

import argparse
import json
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mosaic.small_molecule.core.experiment import pocket_token_indices, resolve_configured_target
from mosaic.small_molecule.core.features import prepare_context
from mosaic.small_molecule.core.losses import NativeContactLoss
from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
from mosaic.small_molecule.core.state import RelaxedGraph


@eqx.filter_jit
def contact_components(loss, graph, key):
    _, metrics = loss(graph, key=key)
    return metrics["atom_contact_score"], metrics["residue_contact_score"]


def run(args):
    jax.config.update("jax_default_matmul_precision", "highest")
    import yaml

    settings = yaml.safe_load(args.config.read_text())
    target = resolve_configured_target(
        args.structure, settings["protein"]["chain"], settings["pocket"]
    )
    n_atoms = settings["n_atoms"]
    pocket = args.cache
    context, _ = prepare_context(
        "C" * n_atoms, protein_chains=(target["protein_sequence"],),
        cache_dir=pocket, input_name="stage1",
    )
    model = FrozenProtenixTiny.load(cache_dir=pocket)
    tokens = pocket_token_indices(context, target)
    loss = model.build_loss(
        context=context,
        loss=NativeContactLoss(cutoff_angstrom=8, pocket_token_indices=tokens, residue_percent=50),
    )
    _, key = jax.random.split(jax.random.key(17))
    group_size = 10
    first = (args.group - 1) * group_size + 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    interim = args.output.with_suffix(".partial.jsonl")
    with interim.open("w", buffering=1) as stream:
        for shard in range(first, first + group_size):
            sources = sorted((args.samples / f"shard-{shard:02d}").glob("sample-*.npz"))
            if len(sources) != 20:
                raise ValueError(f"Expected 20 samples for shard {shard}")
            for path in sources:
                with np.load(path, allow_pickle=False) as data:
                    graph = RelaxedGraph(jnp.asarray(data["X"]), jnp.asarray(data["E_upper"]))
                    atom, residue = map(float, contact_components(loss, graph, key))
                    if not (math.isfinite(atom) and math.isfinite(residue)):
                        raise ValueError(f"Nonfinite contact score for {path}")
                    row = {
                        "sample_id": f"{shard:02d}/{path.stem}",
                        "smiles": str(data["smiles"]), "draw_seed": int(data["seed"]),
                        "vina_kcal_mol": float(data["vina_kcal_mol"]),
                        "atom_contact": atom, "residue_contact": residue,
                        "atom_contact_loss": -atom, "residue_contact_loss": -residue,
                    }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"Scored shard {shard}", flush=True)
    interim.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, required=True)
    for name in ("config", "cache", "structure", "samples", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

