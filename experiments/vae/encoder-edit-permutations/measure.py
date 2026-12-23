"""Test whether matched graph edits give consistent latent displacements."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from rdkit import Chem
import torch

from mosaic.small_molecule.VAE.provider import load_provider


SEED = 17
N_LAYOUTS = 10
MODES = ("original", "bond_order", "add_fluorine")


def edited_graphs(mol):
    # Prefer the same ketone-to-alcohol graph edit where available.
    for pattern, first, second in (
        ("[#6]-[CX3](=[OX1])-[#6]", 1, 2),
        ("[CX3](=[OX1])[OX2H1]", 0, 1),
    ):
        match = mol.GetSubstructMatch(Chem.MolFromSmarts(pattern))
        if match:
            a, b = match[first], match[second]
            new_type = Chem.BondType.SINGLE
            break
    else:
        match = mol.GetSubstructMatch(Chem.MolFromSmarts("[#8]-[CH2]-[CH2]-[N;X3]"))
        if not match:
            raise ValueError("No supported local bond-order edit")
        a, b = match[1:3]
        new_type = Chem.BondType.DOUBLE

    changed = Chem.RWMol(mol)
    old_type = mol.GetBondBetweenAtoms(a, b).GetBondType()
    changed.GetBondBetweenAtoms(a, b).SetBondType(new_type)
    Chem.RemoveStereochemistry(changed)
    Chem.SanitizeMol(changed)

    aromatic_ch = next(atom.GetIdx() for atom in mol.GetAtoms()
                       if atom.GetAtomicNum() == 6 and atom.GetIsAromatic()
                       and atom.GetTotalNumHs() == 1)
    added = Chem.RWMol(mol)
    f = added.AddAtom(Chem.Atom(9))
    added.AddBond(aromatic_ch, f, Chem.BondType.SINGLE)
    Chem.SanitizeMol(added)

    return (mol, changed, added), {
        "bond_order": dict(atom_indices=[a, b], original=str(old_type), edited=str(new_type)),
        "add_fluorine": dict(atom_indices=[aromatic_ch, f], new_slot=f),
    }


def tensorize(vae, mol):
    if any(atom.GetFormalCharge() for atom in mol.GetAtoms()):
        raise ValueError("The study expects neutral graph labels")
    atoms = torch.zeros(vae.capacity, dtype=torch.long)
    atoms[:mol.GetNumAtoms()] = torch.tensor([vae.atoms.index(a.GetAtomicNum()) for a in mol.GetAtoms()])
    charges = torch.full_like(atoms, vae.charges.index(0))
    edges = torch.full((vae.capacity, vae.capacity), vae.bonds.index("NONE"), dtype=torch.long)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges[a, b] = edges[b, a] = vae.bonds.index(str(bond.GetBondType()))
    return atoms, charges, edges


def check_edits(tensors, edits):
    (atoms, charges, edges), (bond_atoms, bond_charges, bond_edges), (added_atoms, added_charges, added_edges) = tensors
    a, b = edits["bond_order"]["atom_indices"]
    c, f = edits["add_fluorine"]["atom_indices"]
    expected = {(a, b), (b, a)}
    if (not torch.equal(atoms, bond_atoms) or not torch.equal(charges, bond_charges)
            or set(map(tuple, torch.nonzero(edges != bond_edges).tolist())) != expected):
        raise ValueError("The bond edit changed more than the selected bond")
    if (torch.nonzero(atoms != added_atoms).flatten().tolist() != [f]
            or not torch.equal(charges, added_charges)
            or set(map(tuple, torch.nonzero(edges != added_edges).tolist())) != {(c, f), (f, c)}):
        raise ValueError("The addition changed more than the new atom and its bond")


def random_layouts(rng, n, capacity):
    layouts = []
    used = {tuple(range(n))}
    while len(layouts) < N_LAYOUTS:
        order = tuple(int(i) for i in rng.permutation(n))
        if order not in used:
            layouts.append(np.array((*order, *range(n, capacity)), dtype=np.int64))
            used.add(order)
    return np.stack(layouts)


def magnitude_summary(values):
    return {name: float(value) for name, value in zip(
        ("min", "p25", "median", "p75", "max"), np.percentile(values, [0, 25, 50, 75, 100]), strict=True
    )}


def cosine_matrix(first, second):
    scale = np.linalg.norm(first, axis=1)[:, None] * np.linalg.norm(second, axis=1)[None, :]
    if np.any(scale < 1e-12):
        raise ValueError("Too-small edit displacement for a meaningful cosine")
    return np.clip(first @ second.T / scale, -1.0, 1.0)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    vae = load_provider(args.checkpoint)
    panel = [row for row in json.loads(args.panel.read_text(encoding="utf-8")) if row["group"] == "known"]
    if len(panel) != 5:
        raise ValueError("Expected five known compounds in the parent panel")
    all_z, all_deltas, all_orders, all_cosines, summaries, rows = [], [], [], [], [], []
    upper = np.triu_indices(N_LAYOUTS, k=1)

    for entry in panel:
        mol = Chem.MolFromSmiles(entry["smiles"])
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
        n = mol.GetNumAtoms()
        graphs, edits = edited_graphs(mol)
        tensors = [tensorize(vae, graph) for graph in graphs]
        check_edits(tensors, edits)
        layouts = random_layouts(rng, n, vae.capacity)
        z = []
        for layout in layouts:
            order = torch.from_numpy(layout)
            atoms, charges, bonds = (
                torch.stack([t[0][order] for t in tensors]),
                torch.stack([t[1][order] for t in tensors]),
                torch.stack([t[2][order[:, None], order] for t in tensors]),
            )
            encoded = vae.module.encode(atoms, charges, bonds)
            if encoded.shape != (len(MODES), vae.latent_dim) or not torch.isfinite(encoded).all():
                raise ValueError("Unexpected encoder output")
            if not z and not torch.equal(encoded, vae.module.encode(atoms, charges, bonds)):
                raise ValueError("An identical input gave a different encoding")
            z.append(encoded.numpy().copy())

        z = np.stack(z)
        z64 = z.astype(np.float64)
        delta = z64[:, 1:] - z64[:, :1]
        bond, fluorine = delta[:, 0], delta[:, 1]
        cosines = np.stack([cosine_matrix(bond, bond), cosine_matrix(fluorine, fluorine),
                            cosine_matrix(bond, fluorine)])
        drift = np.linalg.norm(z64[upper[0], 0] - z64[upper[1], 0], axis=1)
        lens = np.linalg.norm(delta, axis=-1)
        summaries.append({
            "name": entry["name"], "heavy_atoms": n, "pubchem_cid": entry["pubchem_cid"],
            "smiles": {mode: Chem.MolToSmiles(graph, isomericSmiles=False)
                       for mode, graph in zip(MODES, graphs, strict=True)},
            "edits": edits, "original_layout_pair_l2": magnitude_summary(drift),
            "edit_l2": {"bond_order": magnitude_summary(lens[:, 0]),
                        "add_fluorine": magnitude_summary(lens[:, 1])},
            "same_edit_cosine": {"bond_order": magnitude_summary(cosines[0][upper]),
                                 "add_fluorine": magnitude_summary(cosines[1][upper])},
            "different_edit_cosine_same_layout": magnitude_summary(np.diag(cosines[2])),
            "different_edit_cosine_different_layout": magnitude_summary(
                cosines[2][~np.eye(N_LAYOUTS, dtype=bool)]),
        })
        print(entry["name"], n, summaries[-1]["same_edit_cosine"], flush=True)
        for i, layout in enumerate(layouts):
            rows.append(dict(name=entry["name"], trial=i + 1, slot_to_atom=json.dumps(layout[:n].tolist()),
                             bond_order_l2=lens[i, 0], add_fluorine_l2=lens[i, 1],
                             different_edit_cosine=cosines[2, i, i]))
        all_z.append(z)
        all_deltas.append(delta)
        all_orders.append(layouts)
        all_cosines.append(cosines)

    with (args.output / "comparisons.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output / "encodings.npz", z=np.stack(all_z), delta=np.stack(all_deltas),
                        layouts=np.stack(all_orders), cosine=np.stack(all_cosines),
                        names=[entry["name"] for entry in panel], modes=MODES,
                        cosine_modes=["bond_vs_bond", "fluorine_vs_fluorine", "bond_vs_fluorine"])
    (args.output / "summary.json").write_text(json.dumps(
        dict(model=vae.identity, seed=SEED, layouts=N_LAYOUTS, identical_repeat_checks=len(panel),
             molecules=summaries), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Run in the allocated DTU HPC interactive CPU shell")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
