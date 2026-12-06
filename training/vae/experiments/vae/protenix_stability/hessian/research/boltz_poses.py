"""Verify pre-affinity JQ1 coordinates against 3MXF and input chirality."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
import json


def boltz_controls(out, panel, folder="boltz"):
    """Superpose only receptor CA atoms. Check signed ligand chirality from coordinates."""
    ligands = {
        t["name"]: r for r in panel for t in r["labels"] if t.get("name", "").startswith("JQ1")
    }
    pdb = (out.parent / "3MXF.pdb").read_text().splitlines()
    ca = [r for r in pdb if r.startswith("ATOM ") and r[12:16].strip() == "CA" and r[21] == "A"]
    assert [int(r[22:26]) for r in ca] == list(range(42, 169))
    xyz = np.array([np.fromstring(r[30:54], sep=" ") for r in ca])
    block = "\n".join(r for r in pdb if r.startswith("HETATM") and " JQ1 " in r) + "\n"
    crystal = AllChem.AssignBondOrdersFromTemplate(
        Chem.MolFromSmiles(ligands["JQ1"]["smiles"]), Chem.MolFromPDBBlock(block)
    )
    pocket = (
        np.min(
            np.linalg.norm(xyz[:, None] - crystal.GetConformer().GetPositions()[None, :], axis=-1),
            axis=1,
        )
        < 10
    )
    scores = {}
    for key, item in ligands.items():
        i = item["id"]
        d = out / folder / "boltz_results_inputs/predictions" / i
        with np.load(d / f"pre_affinity_{i}.npz") as data:
            atoms, res, bonds = data["atoms"], data["residues"], data["bonds"]
        assert list(res["name"][:-1]) == [r[17:20] for r in ca]
        idx = int(res[-1]["atom_idx"])
        ca_mask = atoms["name"][:idx] == "CA"
        a = atoms["coords"][:idx][ca_mask].astype(float)[pocket]
        b = xyz[pocket]
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt

        def align(p):
            return (p - a.mean(0)) @ rot + b.mean(0)

        m = Chem.MolFromSmiles(item["smiles"])
        symbols = [s.rstrip("0123456789").upper() for s in atoms["name"][idx:]]
        assert symbols == [atom.GetSymbol().upper() for atom in m.GetAtoms()]
        expected = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
        actual = {tuple(sorted((int(r["atom_1"]) - idx, int(r["atom_2"]) - idx))) for r in bonds}
        assert actual == expected
        conf = Chem.Conformer(m.GetNumAtoms())
        for j, p in enumerate(align(atoms["coords"][idx:])):
            conf.SetAtomPosition(j, p)
        m.AddConformer(conf)
        requested = Chem.FindMolChiralCenters(m)
        Chem.RemoveStereochemistry(m)
        Chem.AssignStereochemistryFrom3D(m)
        assigned = Chem.FindMolChiralCenters(m)
        r = res[140 - 42]
        aa = atoms[r["atom_idx"] : r["atom_idx"] + r["atom_num"]]
        n = align(aa["coords"][aa["name"] == "ND2"][0])
        nitrogen = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 7}
        ring = next(
            set(r) & nitrogen
            for r in m.GetRingInfo().AtomRings()
            if len(r) == 5 and len(set(r) & nitrogen) == 3
        )
        dist = min(np.linalg.norm(conf.GetPositions()[j] - n) for j in ring)
        Chem.RemoveStereochemistry(m)
        affinity = json.loads((d / f"affinity_{i}.json").read_bytes())
        scores[key] = dict(
            affinity=affinity["affinity_pred_value"],
            binder=affinity["affinity_probability_binary"],
            requested=requested,
            assigned=assigned,
            pocket_ca=len(a),
            ca_rmsd=float(np.sqrt(((align(a) - b) ** 2).sum(1).mean())),
            ligand_rmsd=rdMolAlign.CalcRMS(m, crystal),
            asn140=float(dist),
        )
    return scores
