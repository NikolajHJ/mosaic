"""Build clean post-cutoff (2026-12-16) PDB fixtures (`9o0z` TEAD1, `21er` Hsp90a) from local mmCIFs."""
from __future__ import annotations

import json
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def build_fixture(raw_dir: Path, out_root: Path, key: str, pdb_id: str, lig_code: str, smi: str) -> None:
    tdir = out_root / key
    tdir.mkdir(exist_ok=True, parents=True)

    cif_txt = (raw_dir / f"{pdb_id}.cif").read_text()
    st = gemmi.cif.read_string(cif_txt)
    structure = gemmi.make_structure_from_block(st.sole_block())
    structure.remove_alternative_conformations()
    model = structure[0]

    lig_res = None
    for ch in model:
        for res in ch:
            if res.name.strip() == lig_code:
                lig_res = res
                break
        if lig_res is not None:
            break
    assert lig_res is not None, f"Ligand {lig_code} not found in {pdb_id}.cif"
    lig_coords = [(a.pos.x, a.pos.y, a.pos.z) for a in lig_res if a.element.name != "H"]

    best_ch, best_cnt = None, -1
    for ch in model:
        cnt = 0
        for res in ch:
            if res.name.strip() not in AA3_TO_1:
                continue
            for a in res:
                if a.element.name == "H":
                    continue
                if any((a.pos.x - lx) ** 2 + (a.pos.y - ly) ** 2 + (a.pos.z - lz) ** 2 <= 25.0 for lx, ly, lz in lig_coords):
                    cnt += 1
        if cnt > best_cnt:
            best_ch, best_cnt = ch, cnt
    assert best_ch is not None and best_cnt > 10

    aa_residues = [res for res in best_ch if res.name.strip() in AA3_TO_1]
    seq = "".join(AA3_TO_1[res.name.strip()] for res in aa_residues)
    pocket_res = []
    for seq_pos, res in enumerate(aa_residues, 1):
        rcoords = [(a.pos.x, a.pos.y, a.pos.z) for a in res if a.element.name != "H"]
        if not rcoords:
            continue
        min_d2 = min(
            (px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2
            for px, py, pz in rcoords
            for lx, ly, lz in lig_coords
        )
        if min_d2 <= 36.0:
            pocket_res.append({
                "sequence_position": seq_pos,
                "auth_seq": int(res.seqid.num),
                "insertion": str(res.seqid.icode),
                "residue_name": res.name.strip(),
            })

    out_st = gemmi.Structure()
    out_mod = gemmi.Model("1")
    out_ch = gemmi.Chain("A")
    for res in aa_residues:
        r_copy = res.clone()
        r_copy.remove_hydrogens()
        out_ch.add_residue(r_copy)
    out_mod.add_chain(out_ch)
    out_st.add_model(out_mod)
    out_st.write_pdb(str(tdir / "protein.pdb"))

    lig_st = gemmi.Structure()
    lig_mod = gemmi.Model("1")
    lig_ch = gemmi.Chain("B")
    lr_copy = lig_res.clone()
    lr_copy.name = "LIG"
    lr_copy.remove_hydrogens()
    lig_ch.add_residue(lr_copy)
    lig_mod.add_chain(lig_ch)
    lig_st.add_model(lig_mod)
    lig_pdb_mol = Chem.MolFromPDBBlock(lig_st.make_pdb_string(), sanitize=False, removeHs=True)
    tmpl = Chem.MolFromSmiles(smi)
    assert lig_pdb_mol is not None and tmpl is not None
    ref_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, lig_pdb_mol)
    Chem.SanitizeMol(ref_mol)
    ref_mol.SetProp("_Name", f"{pdb_id}_{lig_code}")
    with Chem.SDWriter(str(tdir / "reference.sdf")) as w:
        w.write(ref_mol)

    pjson = {
        "pdb_id": key,
        "rcsb_pdb_id": pdb_id,
        "release_date": "2026-12-16",
        "chain": best_ch.name,
        "ligand_comp_id": lig_code,
        "ligand_smiles": Chem.MolToSmiles(ref_mol, canonical=True, isomericSmiles=False),
        "protein_sequence": seq,
        "residues": pocket_res,
    }
    (tdir / "pocket.json").write_text(json.dumps(pjson, indent=2) + "\n")
    print(f"[BUILT {key}] chain={best_ch.name} seq_len={len(seq)} pocket_res={len(pocket_res)} lig={lig_code} ({ref_mol.GetNumHeavyAtoms()} heavy atoms) smi={pjson['ligand_smiles']}")


def main():
    raw_dir = Path("/workspace/v4_code/post_cutoff_raw")
    meta = json.loads((raw_dir / "meta.json").read_text())
    for key, info in meta.items():
        build_fixture(raw_dir, Path("/workspace/fixtures"), key, info["pdb_id"], info["lig_code"], info["smiles"])


if __name__ == "__main__":
    main()
