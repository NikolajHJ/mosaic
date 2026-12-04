"""Measure sensitivity of the frozen DBMol encoder to slot allocation."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from rdkit import Chem
import torch

from mosaic.small_molecule.VAE.provider import load_provider


def tensorize(vae, mol, slots):
    indices = torch.tensor(slots, dtype=torch.long)
    atoms = torch.zeros((1, vae.capacity), dtype=torch.long)
    atoms[0, indices] = torch.tensor([vae.atoms.index(a.GetAtomicNum()) for a in mol.GetAtoms()])
    charges = torch.full_like(atoms, vae.charges.index(0))
    bonds = torch.full((1, vae.capacity, vae.capacity), vae.bonds.index("NONE"), dtype=torch.long)
    for bond in mol.GetBonds():
        first, second = slots[bond.GetBeginAtomIdx()], slots[bond.GetEndAtomIdx()]
        label = vae.bonds.index(str(bond.GetBondType()))
        bonds[0, first, second] = bonds[0, second, first] = label
    return atoms, charges, bonds


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    vae = load_provider(args.checkpoint)
    panel = json.loads(args.molecules.read_text(encoding="utf-8"))
    rows, vectors, summaries = [], [], []
    for item in panel:
        raw = Chem.MolFromSmiles(item["smiles"], sanitize=False)
        if raw is None or len(Chem.GetMolFrags(raw, sanitizeFrags=False)) != 1:
            raise ValueError(f"{item['name']}: expected a connected input graph")
        status = Chem.SanitizeMol(Chem.Mol(raw), catchErrors=True)
        valid = status == Chem.SanitizeFlags.SANITIZE_NONE
        n = raw.GetNumAtoms()
        if valid != (item["group"] == "known") or not 15 <= n <= 25:
            raise ValueError(f"{item['name']}: unexpected validity {status} or size {n}")
        if any(a.GetFormalCharge() for a in raw.GetAtoms()):
            raise ValueError("This test uses neutral atom labels")
        if valid:
            mol = Chem.MolFromSmiles(item["smiles"])
            raw = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
        slots = np.arange(n)
        center_input = tensorize(vae, raw, slots)
        center = vae.module.encode(*center_input).detach().numpy().reshape(vae.latent_dim).copy()
        if not np.isfinite(center).all():
            raise ValueError(f"{item['name']}: nonfinite baseline")
        vectors.append(center)
        rows.append(dict(name=item["name"], mode="reference", trial=0, l2=0, max_abs=0,
                         slots=json.dumps(slots.tolist())))
        modes = {"identical": [slots], "order": [], "padding": [], "joint": []}
        for _ in range(16):
            occupied = np.sort(rng.choice(vae.capacity, n, replace=False))
            modes["order"].append(rng.permutation(slots))
            modes["padding"].append(occupied)
            modes["joint"].append(rng.permutation(occupied))
        summary = dict(item, heavy_atoms=n, rdkit=str(status), modes={})
        for mode, layouts in modes.items():
            observations = []
            for trial, layout in enumerate(layouts, 1):
                tensors = tensorize(vae, raw, layout)
                idx = torch.tensor(layout, dtype=torch.long)
                if (not torch.equal(tensors[0][0, idx], center_input[0][0, :n])
                    or not torch.equal(tensors[2][0][idx[:, None], idx], center_input[2][0, :n, :n])
                    or int(tensors[0].count_nonzero()) != n):
                    raise ValueError(f"{item['name']}: slot layout changed the graph")
                encoded = vae.module.encode(*tensors).detach().numpy().reshape(vae.latent_dim).copy()
                delta = encoded.astype(np.float64) - center
                if not np.isfinite(delta).all():
                    raise ValueError(f"{item['name']}: nonfinite encoding in {mode}")
                vectors.append(encoded)
                row = dict(name=item["name"], mode=mode, trial=trial,
                           l2=float(np.linalg.norm(delta)), max_abs=float(np.max(np.abs(delta))),
                           slots=json.dumps(layout.tolist()))
                rows.append(row)
                observations.append(row)
            summary["modes"][mode] = {
                "max_l2": max(r["l2"] for r in observations),
                "median_l2": float(np.median([r["l2"] for r in observations])),
                "max_abs": max(r["max_abs"] for r in observations),
                "exact": sum(r["l2"] == 0 for r in observations),
                "trials": len(observations),
            }
        summaries.append(summary)
        print(item["name"], n, status, {k: v["max_l2"] for k, v in summary["modes"].items()}, flush=True)

    with (args.output / "comparisons.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output / "posterior_means.npz", z=np.stack(vectors))
    (args.output / "summary.json").write_text(json.dumps(
        dict(model=vae.identity, seed=17, molecules=summaries), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Run on an allocated DTU HPC CPU slot")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "molecules", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
