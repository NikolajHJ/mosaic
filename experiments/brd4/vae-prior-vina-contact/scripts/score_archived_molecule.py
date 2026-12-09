"""Score one archived candidate and include it in the five-metric matrix."""

import csv
import json
import math
import sys
from pathlib import Path


def select(out, docked, stage, target):
    with docked.open(newline="") as stream:
        match, = [row for row in csv.DictReader(stream)
                  if row["source"] == str(stage) and int(row["state"]) == 16]
    row = {
        "sample_id": "optimized-fixed-seed-41-state-16", "kind": "optimized",
        "smiles": match["smiles"], "vina_kcal_mol": float(match["vina_kcal_mol"]),
        "logged_atom_contact": float(match["contact"]), "source": str(stage),
        "archive": str(stage / "trajectory.npz"), "state": int(match["state"]),
    }
    sequence = json.loads(target.read_text())["protein_sequence"]
    (out / "candidate.json").write_text(json.dumps(row, indent=2) + "\n")
    folder = out / "inputs"
    folder.mkdir()
    (folder / "seed41.yaml").write_text(json.dumps({
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}},
            {"ligand": {"id": "B", "smiles": row["smiles"]}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }, indent=2) + "\n")


def protenix(out, target_path, cache):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from mosaic.small_molecule.core.experiment import pocket_token_indices
    from mosaic.small_molecule.core.features import prepare_context
    from mosaic.small_molecule.core.losses import NativeContactLoss
    from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
    from mosaic.small_molecule.core.state import RelaxedGraph, graph_from_hard
    from protein_frame_pae import build_pae_loss
    from score_contact import contact_components

    jax.config.update("jax_default_matmul_precision", "highest")
    row = json.loads((out / "candidate.json").read_text())
    target = json.loads(target_path.read_text())
    with np.load(row["archive"], allow_pickle=False) as data:
        atoms, bonds = data["X"][row["state"]], data["E_upper"][row["state"]]
    relaxed = RelaxedGraph(jnp.asarray(atoms), jnp.asarray(bonds))
    hard = graph_from_hard(atoms.argmax(axis=-1), bonds.argmax(axis=-1))
    model = FrozenProtenixTiny.load(cache_dir=cache)
    chains = (target["protein_sequence"],)
    smiles = "C" * relaxed.n_atoms
    contact_context, _ = prepare_context(
        smiles, protein_chains=chains, cache_dir=cache, input_name="stage1",
    )
    tokens = pocket_token_indices(contact_context, target)
    contact_loss = model.build_loss(
        context=contact_context,
        loss=NativeContactLoss(cutoff_angstrom=8, pocket_token_indices=tokens, residue_percent=50),
    )
    _, key = jax.random.split(jax.random.key(17))
    atom, residue = map(float, contact_components(contact_loss, relaxed, key))
    pae_context, _ = prepare_context(
        smiles, protein_chains=chains, cache_dir=cache, input_name="stage1_residue_pae",
    )
    frames = pocket_token_indices(pae_context, target)
    pae_loss = build_pae_loss(model, pae_context, sampling_steps=20, weighted=False, protein_tokens=frames)
    ipae, _ = pae_loss(hard, key=jax.random.key(1717))
    result = {"atom_contact": atom, "residue_contact": residue, "protenix_ipae_angstrom": float(ipae)}
    if not all(map(math.isfinite, result.values())):
        raise ValueError(f"Nonfinite Protenix score for {row['sample_id']}")
    (out / "protenix.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def collect(out, original):
    from build_score_matrix import VARIABLES, plot

    row = json.loads((out / "candidate.json").read_text())
    row.update(json.loads((out / "protenix.json").read_text()))
    affinity = out / "boltz/boltz_results_inputs/predictions/seed41/affinity_seed41.json"
    values = json.loads(affinity.read_text())
    row["boltz_affinity_log10_ic50_um"] = values["affinity_pred_value"]
    row["boltz_binder_probability"] = values["affinity_probability_binary"]
    if not all(math.isfinite(row[key]) for key, _ in VARIABLES):
        raise ValueError("Nonfinite score while collecting the seed 41 result")
    (out / "seed41-scores.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")

    with original.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if row["sample_id"] in {record["sample_id"] for record in rows}:
        raise ValueError("The candidate is already plotted")
    rows.append(row)
    for record in rows:
        for key, _ in VARIABLES:
            record[key] = float(record[key])
    with (out / "all-scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out / "score-matrix.png")
    print(f"Rendered {len(rows)} matched molecules")


if __name__ == "__main__":
    action, *paths = sys.argv[1:]
    {"select": select, "protenix": protenix, "collect": collect}[action](*map(Path, paths))
