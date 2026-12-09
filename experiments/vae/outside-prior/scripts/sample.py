"""Decode latent vectors on shells centered at the VAE prior mean."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger, rdBase
import torch

from sample_latent import decode, load_provider


def sample(checkpoint, seed, shells, parent=None):
    vae = load_provider(checkpoint)
    if parent and (parent["checkpoint"] != vae.identity or parent["latent_dimension"] != vae.latent_dim
                   or parent["rdkit_version"] != rdBase.rdkitVersion):
        raise ValueError("The parent export must use the same checkpoint and RDKit version.")
    results = list(parent["samples"]) if parent else []
    counts = Counter(row["coordinate_rms_stddev"] for row in results)
    batches = []
    if parent:
        batches = parent.get("sampling_batches") or [{"seed": parent["seed"], "samples_by_distance": dict(counts)}]
        if any(batch["seed"] == seed for batch in batches):
            raise ValueError("Use a fresh seed for an independent extension.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn((sum(shells.values()), vae.latent_dim), generator=generator, dtype=torch.float64)
    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
    pairs = np.triu_indices(vae.capacity, 1)
    periodic_table = Chem.GetPeriodicTable()
    offset = 0
    for scale, count in shells.items():
        radius = scale * math.sqrt(vae.latent_dim)
        for within_group, direction in enumerate(directions[offset:offset + count], counts[scale] + 1):
            latent = (radius * direction).to(torch.float32)
            graph, atom_classes, bond_classes = decode(vae, latent.unsqueeze(0), pairs)
            atoms = {
                slot: periodic_table.GetElementSymbol(vae.atoms[label])
                for slot, label in enumerate(atom_classes, 1)
                if vae.atoms[label] != 0
            }
            bonds = [
                [int(first + 1), int(second + 1), vae.bonds[label]]
                for first, second, label in zip(*pairs, bond_classes, strict=True)
                if first + 1 in atoms and second + 1 in atoms and vae.bonds[label] != "NONE"
            ]
            fragments = len(Chem.GetMolFrags(graph, sanitizeFrags=False))
            status = Chem.SanitizeMol(graph, catchErrors=True)
            valid = bool(atoms) and status == Chem.SanitizeFlags.SANITIZE_NONE
            error = None
            if not valid:
                error = str(status) if atoms else "No occupied slots"
            results.append({
                "sample_id": f"{scale:g}sd-{within_group:02d}",
                "coordinate_rms_stddev": scale,
                "target_l2_radius": radius,
                "actual_l2_radius": float(torch.linalg.vector_norm(latent.double())),
                "rdkit_valid": valid,
                "rdkit_error": error,
                "smiles": Chem.MolToSmiles(graph, isomericSmiles=False) if valid else None,
                "components": fragments,
                "raw_atoms_by_slot": atoms,
                "raw_bonds": bonds,
            })
        offset += count
    if parent:
        results.sort(key=lambda row: (row["coordinate_rms_stddev"], row["sample_id"]))
    if len({row["sample_id"] for row in results}) != len(results):
        raise ValueError("Duplicate sample IDs in combined results.")
    return {
        **({"sampling_batches": [*batches, {"seed": seed, "samples_by_distance": shells}]}
           if parent else {"seed": seed}),
        "latent_dimension": vae.latent_dim,
        "checkpoint": vae.identity,
        "rdkit_version": rdBase.rdkitVersion,
        "distance_definition": "L2 radius = coordinate RMS standard deviations times sqrt(latent dimension).",
        "validity_definition": "Nonempty raw argmax graph that passes RDKit sanitization. Disconnected graphs are allowed.",
        "raw_bond_fields": ["first_slot", "second_slot", "bond_type"],
        "samples": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shell", action="append", nargs=2, metavar=("DISTANCE", "COUNT"))
    parser.add_argument("--extend", type=Path)
    args = parser.parse_args()
    shells = {}
    for distance, count in args.shell or (("2", "10"), ("5", "10"), ("10", "10")):
        scale, count = float(distance), int(count)
        if not math.isfinite(scale) or scale <= 0 or count <= 0 or scale in shells:
            parser.error("Use distinct positive finite distances and positive counts.")
        shells[scale] = count
    if not (os.environ.get("PBS_JOBID") or os.environ.get("LSB_JOBID")):
        raise RuntimeError("Run inside an allocated DTU HPC CPU session.")
    RDLogger.DisableLog("rdApp.error")
    parent_data = args.extend.read_bytes() if args.extend else None
    parent = json.loads(parent_data) if parent_data is not None else None
    with torch.inference_mode():
        results = sample(args.checkpoint, args.seed, shells, parent)
    if parent_data is not None:
        results["parent_sha256"] = hashlib.sha256(parent_data).hexdigest()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
