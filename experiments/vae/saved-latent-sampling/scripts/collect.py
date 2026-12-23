"""Sample saved VAE decodes and report the RMS distance of each latent from zero."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import random

import numpy as np
from rdkit import Chem


VAE = Path("results/vae")
ASPIRIN = VAE / "aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/samples"
AROMATIC = VAE / "aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01"
INTERPOLATION = VAE / "aspirin-interpolation/20261126T123255Z-aspirin-interpolation-01/index.html"
SHELL_RUNS = (
    VAE / "outside-prior/20261209T115424Z-vae-outside-prior-01/decoded-molecules.json",
    VAE / "outside-prior/20261209T120222Z-vae-outside-prior-02/decoded-molecules.json",
)
BRD4 = Path("results/brd4")
PRIOR = BRD4 / "vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01/samples"
TARGETS = ("ibuprofen", "doxylamine", "indomethacin", "fenofibrate")


def latent_rms(vector):
    vector = np.asarray(vector, dtype=np.float64).ravel()
    if vector.shape != (256,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected a finite 256-dimensional latent, got {vector.shape}")
    return float(np.linalg.norm(vector) / math.sqrt(vector.size))


def sample_runs(rng, extra_prior):
    groups = []
    centers = {}
    locations = {"aspirin": ASPIRIN}
    locations.update({name: AROMATIC / name / "samples" for name in TARGETS})
    for name, folder in locations.items():
        path = folder / "latent_samples.npz"
        with (folder / "samples.csv").open(newline="", encoding="utf-8") as file:
            table = list(csv.DictReader(file))
        with np.load(path, allow_pickle=False) as store:
            centers[name] = store["center"]
            vectors = store["z"]
            if len(vectors) != len(table):
                raise ValueError(f"Unmatched latent and validity rows in {folder}")
            selected = []
            for index in rng.sample(range(len(table)), 5):
                row = table[index]
                selected.append({
                    "sample_id": f"row-{index}",
                    "source_row": index,
                    "direction": int(row["direction"]),
                    "l2_offset_from_reference": float(row["distance"]),
                    "latent_rms_distance": latent_rms(vectors[index]),
                    "rdkit_valid": row["sanitized"] == "True",
                    "smiles": row["smiles"] or None,
                })
        groups.append({
            "run": f"{name.title()} random directions",
            "sources": [str(path), str(folder / "samples.csv")],
            "eligible_count": len(table),
            "samples": selected,
        })

    html = INTERPOLATION.read_text(encoding="utf-8")
    payload = html.split('<script id="viewer-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    pathways = json.loads(payload)["directions"]
    if len(pathways) != len(TARGETS):
        raise ValueError("Unexpected interpolation path count")
    frames = []
    for path in pathways:
        name = path["label"].split(" ")[-1].lower()
        for row in path["frames"]:
            fraction = row["fraction"]
            if fraction == 0 and frames:
                continue
            start = centers["aspirin"].astype(np.float64)
            end = centers[name].astype(np.float64)
            z = (1 - fraction) * start + fraction * end
            frames.append({
                "sample_id": f"{name}-{fraction:.8g}",
                "path": path["label"],
                "fraction": fraction,
                "latent_rms_distance": latent_rms(z),
                "rdkit_valid": row["sanitized"],
                "smiles": row["smiles"],
            })
    groups.append({
        "run": "Aspirin interpolation",
        "sources": [str(INTERPOLATION), *[str(locations[n] / "latent_samples.npz") for n in locations]],
        "population": "All four paths with the common aspirin start counted once. Latents derived from the saved fractions and endpoints.",
        "eligible_count": len(frames),
        "samples": rng.sample(frames, 5),
    })

    original_ids = set()
    for path in SHELL_RUNS:
        results = json.loads(path.read_text(encoding="utf-8"))
        dimension = results["latent_dimension"]
        candidates = [
            row for row in results["samples"] if row["sample_id"] not in original_ids
        ]
        original_ids.update(row["sample_id"] for row in candidates)
        groups.append({
            "run": path.parent.name,
            "sources": [str(path)],
            "eligible_count": len(candidates),
            "samples": [
                {"sample_id": row["sample_id"], "latent_rms_distance": row["actual_l2_radius"] / math.sqrt(dimension),
                 "rdkit_valid": row["rdkit_valid"], "smiles": row["smiles"]}
                for row in rng.sample(candidates, 5)
            ],
        })

    for label, paths in (
        ("BRD4 prior Vina/contact", sorted(PRIOR.glob("shard-*/sample-*.npz"))),
        ("BRD4 prior Vina/contact 9,000-draw extension", sorted(extra_prior.glob("shard-*/samples/sample-*.npz"))),
    ):
        chosen = []
        for path in rng.sample(paths, 5):
            with np.load(path, allow_pickle=False) as store:
                smiles = store["smiles"].item()
                mol = Chem.MolFromSmiles(smiles)
                chosen.append({
                    "sample_id": f"{path.relative_to(extra_prior if path.is_relative_to(extra_prior) else PRIOR)}",
                    "source": str(path),
                    "latent_rms_distance": latent_rms(store["z"]),
                    "rdkit_valid": mol is not None and mol.GetNumAtoms() > 0,
                    "smiles": smiles,
                })
        groups.append({
            "run": label,
            "population": "Retained samples that passed the original RDKit connectivity and docking filters.",
            "eligible_count": len(paths),
            "samples": chosen,
        })
    return groups


def checkpoints():
    rows, unmatched = [], []
    paths = sorted(BRD4.glob("vae-stage1-*/*/stage1/checkpoint.npz"))
    paths.extend(sorted(BRD4.glob("vae-stage1-*/*/*/stage1/checkpoint.npz")))
    for path in paths:
        readouts = path.with_name("hard_readouts.jsonl")
        with np.load(path, allow_pickle=False) as store:
            state = int(store["state"].item())
            table = (
                [json.loads(line) for line in readouts.read_text().splitlines() if line.strip()]
                if readouts.is_file() else []
            )
            row = next((record for record in reversed(table) if record["state"] == state), None)
            if (row is None or "vae_z" not in store or type(row.get("rdkit_sanitized")) is not bool
                    or not np.array_equal(row.get("element_indices"), store["X"].argmax(axis=-1))
                    or not np.array_equal(row.get("bond_upper_indices"), store["E_upper"].argmax(axis=-1))):
                unmatched.append(str(path))
                continue
            manifest = path.with_name("manifest.json")
            status = json.loads(manifest.read_text()).get("status") if manifest.is_file() else None
            rows.append({
                "run": str(path.parent.parent.relative_to(BRD4)),
                "source": str(path),
                "validity_source": str(readouts),
                "run_status": status,
                "state": state,
                "latent_rms_distance": latent_rms(store["vae_z"]),
                "rdkit_valid": row["rdkit_sanitized"],
                "smiles": row["canonical_smiles"],
            })
    return rows, unmatched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-prior-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not (os.environ.get("PBS_JOBID") or os.environ.get("LSB_JOBID")):
        raise RuntimeError("Run inside an allocated HPC CPU session.")
    groups = sample_runs(random.Random(args.seed), args.extra_prior_root)
    endpoints, unmatched = checkpoints()
    counts = Counter(row["rdkit_valid"] for group in groups for row in group["samples"])
    data = {
        "sampling_seed": args.seed,
        "rms_definition": "L2 norm from zero divided by sqrt(latent dimension).",
        "sample_method": "Five stored records per run sampled uniformly without replacement, regardless of recorded validity.",
        "random_samples": groups,
        "stage1_checkpoints": endpoints,
        "unmatched_stage1_checkpoints": unmatched,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{len(groups)} runs, {sum(counts.values())} random samples, {counts[True]} RDKit valid")
    print(f"{len(endpoints)} matched Stage 1 checkpoint molecules, {len(unmatched)} unmatched")


if __name__ == "__main__":
    main()
