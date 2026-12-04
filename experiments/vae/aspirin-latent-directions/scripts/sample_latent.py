"""Sample frozen VAE decodes at specified L2 distances from an encoded molecule."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Draw, rdFingerprintGenerator, rdMolDescriptors
import torch

from mosaic.small_molecule.VAE.provider import load_provider


BOND_TYPES = {
    "SINGLE": Chem.BondType.SINGLE,
    "DOUBLE": Chem.BondType.DOUBLE,
    "TRIPLE": Chem.BondType.TRIPLE,
    "AROMATIC": Chem.BondType.AROMATIC,
}


def decoder_logits(vae, latent, pairs):
    atoms, bonds = vae.module.decode(latent)
    if not torch.isfinite(atoms).all() or not torch.isfinite(bonds).all():
        raise ValueError("Nonfinite decoder logits")
    return atoms[0], bonds[0, pairs[0], pairs[1]]


def graph_from_classes(vae, atom_classes, bond_classes, pairs):
    """Build the neutral argmax graph in occupied slot order."""
    graph = Chem.RWMol()
    slots = {}
    for slot, label in enumerate(atom_classes):
        atomic_number = vae.atoms[label]
        if atomic_number != 0:
            slots[slot] = graph.AddAtom(Chem.Atom(atomic_number))
    for first, second, label in zip(*pairs, bond_classes, strict=True):
        name = vae.bonds[label]
        if first not in slots or second not in slots or name == "NONE":
            continue
        a, b = slots[first], slots[second]
        graph.AddBond(a, b, BOND_TYPES[name])
        if name == "AROMATIC":
            graph.GetAtomWithIdx(a).SetIsAromatic(True)
            graph.GetAtomWithIdx(b).SetIsAromatic(True)
    return graph.GetMol()


def decode(vae, latent, pairs):
    """Apply full-vocabulary argmax and build a neutral RDKit graph."""
    atoms, bonds = decoder_logits(vae, latent, pairs)
    atom_classes = atoms.argmax(dim=-1).numpy()
    bond_classes = bonds.argmax(dim=-1).numpy()
    return graph_from_classes(vae, atom_classes, bond_classes, pairs), atom_classes, bond_classes


def measure(graph, reference_smiles, fingerprint, reference_fingerprint, *, match_key="exact_aspirin"):
    fragments = len(Chem.GetMolFrags(graph, sanitizeFrags=False))
    result = {
        "heavy_atoms": graph.GetNumAtoms(), "fragments": fragments,
        "sanitized": False, "valid_connected": False, "smiles": None,
        match_key: None, "aromatic_rings": None, "morgan_tanimoto": None,
        "error": None,
    }
    if fragments == 0:
        result["error"] = "No occupied slots"
        return result, None
    status = Chem.SanitizeMol(graph, catchErrors=True)
    if status != Chem.SanitizeFlags.SANITIZE_NONE:
        result["error"] = str(status)
        return result, None
    smiles = Chem.MolToSmiles(graph, isomericSmiles=False)
    result[match_key] = smiles == reference_smiles
    result.update(sanitized=True, valid_connected=fragments == 1, smiles=smiles,
                  aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(graph))
    if fragments == 1:
        result["morgan_tanimoto"] = DataStructs.TanimotoSimilarity(
            fingerprint.GetFingerprint(graph), reference_fingerprint
        )
    return result, graph


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run(config_path, output):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    distances = cfg["distances"]
    if not distances or any(not np.isfinite(d) or d <= 0 for d in distances):
        raise ValueError("Distances must be positive and finite")
    if distances != sorted(set(distances)) or cfg["directions"] < 1:
        raise ValueError("Use unique increasing distances and at least one direction")
    reference = Chem.MolFromSmiles(cfg["smiles"])
    if reference is None or rdMolDescriptors.CalcNumAromaticRings(reference) < 1:
        raise ValueError("Provide a molecule with an aromatic ring")
    if "expected_heavy_atoms" in cfg and reference.GetNumHeavyAtoms() != cfg["expected_heavy_atoms"]:
        raise ValueError("Reference heavy-atom count differs from the configuration")
    reference_name = cfg.get("reference_name", "Aspirin")
    match_key = "exact_reference" if "reference_name" in cfg else "exact_aspirin"
    reference_smiles = Chem.MolToSmiles(reference, isomericSmiles=False)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    reference_fingerprint = fp.GetFingerprint(reference)
    vae = load_provider((config_path.parent / cfg["checkpoint"]).resolve())
    center, _ = vae.initialize(reference.GetNumAtoms(), cfg["seed"], smiles=reference_smiles)
    generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    directions = torch.randn((cfg["directions"], vae.latent_dim), generator=generator, dtype=center.dtype)
    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
    points = [(0, 0, center)] + [
        (index, distance, center + distance * direction)
        for index, direction in enumerate(directions, 1)
        for distance in distances
    ]
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_bytes(config_path.read_bytes())
    pairs = np.triu_indices(vae.capacity, 1)
    rows, drawings, atom_labels, bond_labels = [], [], [], []
    for direction, distance, latent in points:
        graph, atoms, bonds = decode(vae, latent, pairs)
        readout, drawing = measure(graph, reference_smiles, fp, reference_fingerprint, match_key=match_key)
        rows.append({"direction": direction, "distance": distance, **readout})
        drawings.append(drawing)
        atom_labels.append(atoms)
        bond_labels.append(bonds)

    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output / "latent_samples.npz", center=center.numpy()[0], directions=directions.numpy(),
        z=torch.cat([point[2] for point in points]).numpy(),
        atom_classes=np.stack(atom_labels), upper_bond_classes=np.stack(bond_labels),
    )
    by_distance = []
    for distance in distances:
        samples = [row for row in rows if row["distance"] == distance]
        valid = [row for row in samples if row["valid_connected"]]
        similarities = [row["morgan_tanimoto"] for row in valid]
        by_distance.append({
            "distance": distance, "samples": len(samples), "valid_connected": len(valid),
            match_key: sum(row[match_key] is True for row in valid),
            "with_aromatic_ring": sum(row["aromatic_rings"] > 0 for row in valid),
            "median_tanimoto": float(np.median(similarities)) if similarities else None,
        })
    write_json(output / "summary.json", {
        "reference_smiles": reference_smiles, "reference_name": reference_name,
        "model": vae.identity,
        "torch_version": str(torch.__version__), "rdkit_version": Chem.rdBase.rdkitVersion,
        "python_version": platform.python_version(), "scheduler_job": os.environ["LSB_JOBID"],
        "seed": cfg["seed"], "directions": cfg["directions"],
        "center_l2_norm": float(center.norm()),
        "decode_policy": "Argmax over the decoder vocabularies, variable occupancy, neutral atoms",
        "atom_classes": vae.atoms, "bond_classes": vae.bonds,
        "center": rows[0], "by_distance": by_distance,
    })

    captions = []
    for row in rows[1:]:
        if not row["sanitized"]:
            status = "invalid"
        elif not row["valid_connected"]:
            status = "fragmented"
        else:
            status = "same" if row[match_key] else "changed"
        captions.append(f'D{row["direction"]:02}  d={row["distance"]:g}  {status}')
    columns = len(distances)
    if columns >= 2:
        drawings = [reference, drawings[0], *([None] * (columns - 2)), *drawings[1:]]
        captions = [f"Input {reference_name}", "Center decode (d=0)", *([""] * (columns - 2)), *captions]
    else:
        drawings = [reference, *drawings]
        captions = [f"Input {reference_name}", "Center decode (d=0)", *captions]
    Draw.MolsToGridImage(drawings, molsPerRow=columns, subImgSize=(180, 155),
                         legends=captions).save(output / "molecule-grid.png")
    print(f"Decoded {len(rows)} points and saved results to {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run this numerical experiment in an allocated DTU HPC job")
    RDLogger.DisableLog("rdApp.error")
    run(args.config.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
