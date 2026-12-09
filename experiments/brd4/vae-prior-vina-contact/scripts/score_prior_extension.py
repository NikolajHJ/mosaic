"""Prepare and score one shard of the extended VAE prior study."""

import json
import math
import sys
from pathlib import Path


def dump(path, payload):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def score_protenix(shard, result, target_file, cache):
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
    files = sorted((shard / "samples").glob("sample-*.npz"))
    if len(files) != 20:
        raise ValueError(f"{shard}: expected 20 saved molecules, found {len(files)}")
    target = json.loads(target_file.read_text())
    sequence = target["protein_sequence"]
    model = FrozenProtenixTiny.load(cache_dir=cache)
    chains = (sequence,)
    context, _ = prepare_context("C" * 25, protein_chains=chains, cache_dir=cache, input_name="stage1")
    tokens = pocket_token_indices(context, target)
    contact_loss = model.build_loss(
        context=context,
        loss=NativeContactLoss(cutoff_angstrom=8, pocket_token_indices=tokens, residue_percent=50),
    )
    _, contact_key = jax.random.split(jax.random.key(17))
    pae_context, _ = prepare_context(
        "C" * 25, protein_chains=chains, cache_dir=cache, input_name="stage1_residue_pae",
    )
    frames = pocket_token_indices(pae_context, target)
    pae_loss = build_pae_loss(model, pae_context, sampling_steps=20, weighted=False, protein_tokens=frames)
    pae_key = jax.random.key(1717)
    inputs = result / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            atoms, bonds = data["X"], data["E_upper"]
            smiles = str(data["smiles"])
            vina = float(data["vina_kcal_mol"])
            draw_seed = int(data["seed"])
        soft = RelaxedGraph(jnp.asarray(atoms), jnp.asarray(bonds))
        hard = graph_from_hard(atoms.argmax(axis=-1), bonds.argmax(axis=-1))
        atom, residue = map(float, contact_components(contact_loss, soft, contact_key))
        ipae = float(pae_loss(hard, key=pae_key)[0])
        if not all(map(math.isfinite, (vina, atom, residue, ipae))):
            raise ValueError(f"Nonfinite score for {path}")
        dump(inputs / f"{path.stem}.yaml", {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": smiles}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        })
        rows.append({
            "sample_id": f"{shard.name.removeprefix('shard-')}/{path.stem}", "kind": "prior",
            "boltz_id": path.stem, "smiles": smiles, "draw_seed": draw_seed, "vina_kcal_mol": vina,
            "atom_contact": atom, "residue_contact": residue, "protenix_ipae_angstrom": ipae,
        })
    dump(result / "protenix.json", rows)
    print(f"{shard.name}: completed Protenix and prepared Boltz for {len(rows)} molecules", flush=True)


def collect_shard(result):
    rows = json.loads((result / "protenix.json").read_text())
    if len(rows) != 20:
        raise ValueError(f"{result}: incomplete Protenix results")
    predictions = result / "boltz" / "boltz_results_inputs" / "predictions"
    for row in rows:
        key = row.pop("boltz_id")
        data = json.loads((predictions / key / f"affinity_{key}.json").read_text())
        row["boltz_affinity_log10_ic50_um"] = data["affinity_pred_value"]
        row["boltz_binder_probability"] = data["affinity_probability_binary"]
        if not all(math.isfinite(row[name]) for name in ("boltz_affinity_log10_ic50_um", "boltz_binder_probability")):
            raise ValueError(f"Nonfinite Boltz score for {row['sample_id']}")
    dump(result / "scores.json", rows)
    print(f"{result.name}: {len(rows)} fully scored molecules", flush=True)


def collect_study(work, out, original):
    import csv

    from build_score_matrix import VARIABLES, plot

    with original.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames + ["draw_seed"]
        rows = list(reader)
    if sum(row["kind"] == "prior" for row in rows) != 1000:
        raise ValueError("The previous matrix must contain the 1,000 original prior samples")
    extra = []
    for shard in range(51, 501):
        path = work / f"shard-{shard:03d}" / "scores" / "scores.json"
        group = json.loads(path.read_text())
        if len(group) != 20 or any(not row["sample_id"].startswith(f"{shard:03d}/") for row in group):
            raise ValueError(f"Unexpected score identities for shard {shard}")
        extra.extend(group)
    if len(extra) != 9000 or len({row["draw_seed"] for row in extra}) != 9000:
        raise ValueError("The extension requires exactly 9,000 independent accepted draws")
    rows.extend(extra)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Sample IDs overlap")
    for row in rows:
        for key, _ in VARIABLES:
            row[key] = float(row[key])
    with (out / "all-scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out / "score-matrix.png", expected_prior=10_000)
    dump(out / "summary.json", {
        "prior_samples": 10_000,
        "distinct_prior_smiles": len({row["smiles"] for row in rows if row["kind"] == "prior"}),
        "new_prior_samples": 9000,
        "highlighted_rows": sum(row["kind"] != "prior" for row in rows),
    })
    print(f"Plotted {len(rows)} molecules")


if __name__ == "__main__":
    action, *paths = sys.argv[1:]
    {"protenix": score_protenix, "shard": collect_shard, "matrix": collect_study}[action](*map(Path, paths))
