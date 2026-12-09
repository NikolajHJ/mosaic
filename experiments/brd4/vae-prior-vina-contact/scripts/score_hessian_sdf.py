"""Score the supplied Hessian molecule and overlay it on the BRD4 matrix."""

import csv
import json
import math
import sys
from pathlib import Path


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def molecule(out):
    from rdkit import Chem

    mols = list(Chem.SDMolSupplier(str(out / "candidate.sdf"), removeHs=True))
    if len(mols) != 1 or mols[0] is None or len(Chem.GetMolFrags(mols[0])) != 1:
        raise ValueError("Expected one connected, sanitized SDF molecule")
    return mols[0]


def dock_candidate(out, target_path, pocket):
    from rdkit import Chem
    from score_vina import dock

    mol = molecule(out)
    smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    sequence = json.loads(target_path.read_text())["protein_sequence"]
    folder = out / "inputs"
    folder.mkdir(exist_ok=True)
    save(folder / "hessian17.yaml", {
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}},
            {"ligand": {"id": "B", "smiles": smiles}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    })
    box = json.loads((pocket / "box.json").read_text())
    row = {"sample_id": "hessian-seed17-update11", "kind": "hessian", "smiles": smiles}
    try:
        score = dock(smiles, pocket / "receptor.pdbqt", box, out / "docked.pdbqt")
        if not math.isfinite(score):
            raise ValueError("Nonfinite Vina score")
    except (ValueError, RuntimeError, TypeError, IndexError) as error:
        row.update(vina_kcal_mol=None, vina_status=str(error))
    else:
        row.update(vina_kcal_mol=score, vina_status="ok")
    save(out / "candidate.json", row)
    print(row, flush=True)


def protenix(out, target_path, cache):
    import jax

    from mosaic.small_molecule.core.experiment import pocket_token_indices
    from mosaic.small_molecule.core.features import _paired_hard_graph, prepare_context
    from mosaic.small_molecule.core.losses import NativeContactLoss
    from mosaic.small_molecule.core.protenix import FrozenProtenixTiny
    from protein_frame_pae import build_pae_loss
    from score_contact import contact_components

    jax.config.update("jax_default_matmul_precision", "highest")
    graph = _paired_hard_graph(molecule(out))
    target = json.loads(target_path.read_text())
    chains = (target["protein_sequence"],)
    model = FrozenProtenixTiny.load(cache_dir=cache)
    smiles = "C" * graph.n_atoms
    context, _ = prepare_context(smiles, protein_chains=chains, cache_dir=cache, input_name="stage1")
    tokens = pocket_token_indices(context, target)
    loss = model.build_loss(
        context=context,
        loss=NativeContactLoss(cutoff_angstrom=8, pocket_token_indices=tokens, residue_percent=50),
    )
    _, key = jax.random.split(jax.random.key(17))
    atom, residue = map(float, contact_components(loss, graph, key))
    save(out / "contacts.json", {"atom_contact": atom, "residue_contact": residue})
    print(f"Contact scores {atom:.5f} and {residue:.5f}", flush=True)

    context, _ = prepare_context(
        smiles, protein_chains=chains, cache_dir=cache, input_name="stage1_residue_pae",
    )
    frames = pocket_token_indices(context, target)
    ipae, _ = build_pae_loss(model, context, sampling_steps=20, weighted=False, protein_tokens=frames)(
        graph, key=jax.random.key(1717),
    )
    save(out / "ipae.json", {"protenix_ipae_angstrom": float(ipae)})


def collect(out, original):
    from build_score_matrix import VARIABLES, plot

    row = json.loads((out / "candidate.json").read_text())
    for name in ("contacts.json", "ipae.json"):
        path = out / name
        if path.exists():
            row.update(json.loads(path.read_text()))
    affinity = out / "boltz/boltz_results_inputs/predictions/hessian17/affinity_hessian17.json"
    if affinity.exists():
        values = json.loads(affinity.read_text())
        row["boltz_affinity_log10_ic50_um"] = values["affinity_pred_value"]
        row["boltz_binder_probability"] = values["affinity_probability_binary"]
    save(out / "hessian-scores.json", row)
    with original.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    rows.append(row)
    with (out / "all-scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for record in rows:
        for key, _ in VARIABLES:
            value = record.get(key)
            record[key] = float(value) if value is not None and value != "" else math.nan
    plot(rows, out / "score-matrix.png")


if __name__ == "__main__":
    action, *paths = sys.argv[1:]
    {"dock": dock_candidate, "protenix": protenix, "collect": collect}[action](*map(Path, paths))
