"""Use the saved, unrepaired atom, charge and bond labels for molecule playback."""

import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from .report import rows


def layout(nodes, edges):
    """Lay out the raw graph in 2D, including graphs that failed sanitization."""
    mol = Chem.RWMol()
    for _, atomic_number, charge in nodes:
        atom = Chem.Atom(atomic_number)
        atom.SetFormalCharge(charge)
        mol.AddAtom(atom)
    for left, right, bond in edges:
        mol.AddBond(left, right, getattr(Chem.BondType, bond))
    mol.UpdatePropertyCache(strict=False)
    rdDepictor.Compute2DCoords(mol, canonOrient=True, forceRDKit=True)
    xy = [[round(float(x), 3), round(float(-y), 3)] for x, y, _ in mol.GetConformer().GetPositions()]
    return dict(nodes=nodes, edges=edges, xy=xy)


def add_molecules(root, data):
    structures = []
    seen = {}
    shared_spec = None
    for arm in data["arms"]:
        arm["molecules"] = []
        folder = root / arm["path"]
        metadata = folder / "run.json"
        history = folder / "arms" / "latent"
        if not metadata.is_file():
            continue
        spec = json.loads(metadata.read_text(encoding="utf-8"))["graph_spec"]
        if shared_spec is not None and spec != shared_spec:
            raise ValueError(f"Graph vocabulary differs for {folder.name}")
        shared_spec = spec
        candidates = {row["step"]: row for row in rows(history / "candidates.jsonl")}
        for block in sorted((history / "raw-blocks").glob("states-*.npz")):
            with np.load(block, allow_pickle=False) as saved:
                atoms, charges, upper = (saved[name] for name in ("atoms", "charges", "bonds_upper"))
                upper_left, upper_right = saved["upper_left"], saved["upper_right"]
                for i, step in enumerate(saved["steps"]):
                    atom, charge, bonds = atoms[i], charges[i], upper[i]
                    key = (atom.tobytes(), charge.tobytes(), bonds.tobytes())
                    step = int(step)
                    if step != len(arm["molecules"]) or step not in candidates:
                        raise ValueError(f"Missing or out-of-order molecule frame at {folder.name} step {step}")
                    if key not in seen:
                        active = np.flatnonzero(atom)
                        node = {int(slot): index for index, slot in enumerate(active)}
                        nodes = [
                            [int(slot), spec["atomic_numbers"][atom[slot]], spec["formal_charges"][charge[slot]]]
                            for slot in active
                        ]
                        edges = [
                            [node[int(left)], node[int(right)], spec["bond_names"][bond]]
                            for left, right, bond in zip(upper_left, upper_right, bonds)
                            if bond
                        ]
                        seen[key] = len(structures)
                        structures.append(layout(nodes, edges))
                    candidate = candidates[step]
                    arm["molecules"].append([
                        seen[key], candidate["valid"], candidate["smiles"], candidate["failure"],
                    ])
        if arm["status"] == "completed" and len(arm["molecules"]) != len(arm["contact"]):
            raise ValueError(f"Completed arm has missing molecule frames: {folder.name}")
    data["structures"] = structures
