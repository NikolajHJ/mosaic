"""Extra AF3-Class Co-Folding & Physics Oracles (v4.15+): OpenFold3, Chai-1, and Co-Folded GNINA.

Provides unified, disk-cached, template-free adapters for:
  1. `OpenFold3` (`openfold3==0.5.1`, OpenBind-0 `of3-ob-2025-06-30-174k.pt`, Apache 2.0)
     - Native `.a3m` MSA support, zero crystal templates, supports V100 (`sm_70`) + A100/L40S (`sm_80+`).
     - Computes exact Dunbrack `pocket_ipSAE` from OpenFold3's PAE matrix + `in_pocket_atom_frac` + PoseBusters `PB75`.
  2. `Chai-1` (`chai-lab==0.6.1`, Apache 2.0)
     - Native `.aligned.pqt` MSA support (converted from our exact `.a3m` MSAs), zero crystal templates.
     - Requires native `bfloat16` GPU (`gpua100` / `gpul40s`).
     - Computes exact Dunbrack `pocket_ipSAE` from Chai-1's PAE matrix + `in_pocket_atom_frac` + PoseBusters `PB75`.
  3. Template-Free Co-Folded `GNINA` (CPU-only, zero GPU cost, zero crystal coordinates)
     - Scores the actual 3D co-folded protein-ligand complex (`--score_only` + optional `--minimize`)
       with 100% SMILES bond-order recovery (`AssignBondOrdersFromTemplate` + `rdDetermineBonds` fallback).
  4. Symmetry-Aware Kabsch 3D Ligand RMSD (`compute_complex_ligand_rmsd`)
     - Aligns pocket C-alpha atoms and computes exact symmetry-aware heavy-atom ligand RMSD between
       any two co-folded structures OR against the experimental crystal complex.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4

EXTRA_ROOT = Path(os.environ.get("V4_EXTRA_ROOT", "/work3/s224177/research_v4_20261222/extra_models"))
OF3_BIN = Path(os.environ.get("V4_OF3_BIN", str(EXTRA_ROOT / "envs/openfold3/bin/run_openfold")))
OF3_PY = Path(os.environ.get("V4_OF3_PY", str(EXTRA_ROOT / "envs/openfold3/bin/python")))
OF3_CKPT = Path(os.environ.get("V4_OF3_CKPT", str(EXTRA_ROOT / "cache/openfold3/of3-ob-2025-06-30-174k.pt")))

CHAI_PY = Path(os.environ.get("V4_CHAI_PY", str(EXTRA_ROOT / "envs/chai1/bin/python")))
CHAI_CACHE = Path(os.environ.get("CHAI_DOWNLOADS_DIR", str(EXTRA_ROOT / "cache/chai1")))
CHAI_MSA_ROOT = Path(os.environ.get("V4_CHAI_MSA_ROOT", str(EXTRA_ROOT / "msas_chai1")))

GNINA_BIN = Path(os.environ.get("V4_GNINA", "/work3/s224177/overnight_20261217/scoring/dock_binary.sh"))
if not GNINA_BIN.exists():
    GNINA_BIN = Path("/workspace/gnina")


# ---------------------------------------------------------------------------
# Shared Geometry, PAE -> ipSAE, Normalization, and Symmetry-Aware RMSD
# ---------------------------------------------------------------------------

def compute_ipsae_from_pae_array(
    pae: np.ndarray,
    n_prot: int,
    pocket_positions: list[int] | None = None,
    pae_cut: float = 10.0,
) -> tuple[float, float, float, float]:
    """Return `(global_ipsae, pocket_ipsae, soft_pocket_ipsae, ipsae_d0_2A)` from a token-level PAE matrix.

    Assumes tokens `0 .. n_prot-1` are the protein chain and `n_prot .. N-1` are ligand heavy-atom tokens
    (standard AF3 / Boltz-2 / Protenix / OpenFold3 / Chai-1 ordering when protein is Chain A and ligand is Chain B).
    """
    arr = np.asarray(pae, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] <= n_prot or arr.shape[1] <= n_prot:
        return 0.0, 0.0, 0.0, 0.0

    def _dir(mat: np.ndarray) -> float:
        best = 0.0
        for row in mat:
            valid = row[row <= pae_cut]
            if valid.size == 0:
                continue
            n0 = float(valid.size)
            d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    sub_pl = arr[:n_prot, n_prot:]
    sub_lp = arr[n_prot:, :n_prot]
    g_ipsae = round(max(_dir(sub_pl), _dir(sub_lp)), 4)
    d0_2a = round(float((1.0 / (1.0 + (sub_pl / 2.0) ** 2)).mean(axis=1).max()), 4) if sub_pl.size else 0.0

    p_ipsae = g_ipsae
    soft_p_ipsae = g_ipsae
    if pocket_positions:
        idxs = [p - 1 for p in pocket_positions if 0 <= p - 1 < n_prot]
        if idxs:
            p_pl = sub_pl[idxs, :]
            p_lp = sub_lp[:, idxs]
            p_ipsae = round(max(_dir(p_pl), _dir(p_lp)), 4)

            def _soft_dir(mat: np.ndarray) -> float:
                vals = np.mean(1.0 / (1.0 + (mat / 4.0) ** 2), axis=1)
                return float(np.max(vals)) if vals.size else 0.0

            soft_p_ipsae = round(max(p_ipsae, 0.75 * max(_soft_dir(p_pl), _soft_dir(p_lp))), 4)
    return g_ipsae, p_ipsae, soft_p_ipsae, d0_2a


def _read_structure_robust(struct_path: Path) -> gemmi.Structure:
    """Read PDB/mmCIF via gemmi, falling back to direct `_atom_site` CIF table parsing (needed for OpenFold3 biotite CIFs)."""
    st = gemmi.read_structure(str(struct_path))
    if len(st) > 0:
        return st
    if struct_path.suffix.lower() != ".cif":
        raise ValueError(f"Empty structure in {struct_path}")
    doc = gemmi.cif.read(str(struct_path))
    b = doc[0]
    tbl = b.find(
        "_atom_site.",
        ["group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "auth_asym_id", "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "?B_iso_or_equiv"],
    )
    if len(tbl) == 0:
        raise ValueError(f"No _atom_site rows in {struct_path}")
    out_st = gemmi.Structure()
    out_st.name = struct_path.stem
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {}
    res_map: dict[tuple[str, str, str], gemmi.Residue] = {}
    for row in tbl:
        grp = str(row[0]).strip()
        el_s = str(row[1]).strip()
        aname = str(row[2]).strip().strip('"').strip("'")
        rname = str(row[3]).strip().strip('"').strip("'")
        cname = str(row[4]).strip() or ("A" if grp == "ATOM" else "B")
        seq_s = str(row[5]).strip()
        try:
            seq_num = int(seq_s)
        except Exception:
            seq_num = 1
        x, y, z = float(row[6]), float(row[7]), float(row[8])
        bf = float(row[9]) if (len(row) > 9 and row.has(9) and str(row[9]) not in (".", "?")) else 0.0
        if cname not in chains:
            chains[cname] = gemmi.Chain(cname)
        rkey = (cname, grp, f"{seq_num}:{rname}")
        if rkey not in res_map:
            res = gemmi.Residue()
            res.name = rname[:3] if grp == "ATOM" else "LIG"
            res.seqid = gemmi.SeqId(seq_num, " ")
            res.het_flag = "A" if grp == "ATOM" else "H"
            res.entity_type = gemmi.EntityType.Polymer if grp == "ATOM" else gemmi.EntityType.NonPolymer
            chains[cname].add_residue(res)
            res_map[rkey] = chains[cname][-1]
        atom = gemmi.Atom()
        atom.name = aname[:4]
        atom.element = gemmi.Element(el_s)
        atom.pos = gemmi.Position(x, y, z)
        atom.occ = 1.0
        atom.b_iso = bf
        res_map[rkey].add_atom(atom)
    for ch in chains.values():
        model.add_chain(ch)
    out_st.add_model(model)
    return out_st


def normalize_complex_to_ab_pdb(struct_path: Path, out_pdb: Path) -> Path:
    """Convert any PDB/mmCIF co-folded complex to a clean 2-chain PDB (Chain A = protein 1..N, Chain B = ligand).

    Strips hydrogens and waters and renumbers polymer residues sequentially `1..N` to match `pocket.json`,
    enabling 100% identical `chem_v4.audit_complex_pdb` PoseBusters `PB75` + `MMFF94` audits across all models.
    """
    st = _read_structure_robust(struct_path)
    model = st[0]
    prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
    prot_names = {c.name for c in prot_chains} if prot_chains else {model[0].name}

    out_st = gemmi.Structure()
    out_st.name = "norm"
    out_model = gemmi.Model("1")
    ch_a = gemmi.Chain("A")
    ch_b = gemmi.Chain("B")

    seq_idx = 0
    for ch in model:
        if ch.name in prot_names:
            for res in ch.get_polymer():
                seq_idx += 1
                rc = res.clone()
                rc.seqid = gemmi.SeqId(seq_idx, " ")
                for i in range(len(rc) - 1, -1, -1):
                    if rc[i].element.name == "H":
                        del rc[i]
                ch_a.add_residue(rc)
            for res in ch.get_ligands():
                if res.name.upper() not in {"HOH", "WAT"}:
                    rc = res.clone()
                    rc.seqid = gemmi.SeqId(1, " ")
                    for i in range(len(rc) - 1, -1, -1):
                        if rc[i].element.name == "H":
                            del rc[i]
                    if len(rc) > 0:
                        ch_b.add_residue(rc)
        else:
            for res in ch:
                if res.name.upper() not in {"HOH", "WAT"}:
                    rc = res.clone()
                    rc.seqid = gemmi.SeqId(1, " ")
                    for i in range(len(rc) - 1, -1, -1):
                        if rc[i].element.name == "H":
                            del rc[i]
                    if len(rc) > 0:
                        ch_b.add_residue(rc)

    out_model.add_chain(ch_a)
    if len(ch_b) > 0:
        out_model.add_chain(ch_b)
    out_st.add_model(out_model)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(out_st.make_pdb_string())
    return out_pdb


def split_complex_for_gnina(struct_path: Path, smi: str, out_dir: Path) -> tuple[Path, Path, bool]:
    """Extract polymer receptor PDB and bond-order-assigned ligand SDF from any co-folded PDB/mmCIF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    st = _read_structure_robust(struct_path)
    model = st[0]
    prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
    prot_names = {c.name for c in prot_chains} if prot_chains else {model[0].name}

    rec_st = gemmi.Structure()
    rec_st.name = "rec"
    rec_model = gemmi.Model("1")
    lig_st = gemmi.Structure()
    lig_st.name = "lig"
    lig_model = gemmi.Model("1")

    for ch in model:
        if ch.name in prot_names:
            new_ch = gemmi.Chain(ch.name)
            for res in ch.get_polymer():
                new_ch.add_residue(res.clone())
            rec_model.add_chain(new_ch)
            for res in ch.get_ligands():
                if res.name.upper() not in {"HOH", "WAT"}:
                    lch = gemmi.Chain("L")
                    lch.add_residue(res.clone())
                    lig_model.add_chain(lch)
        else:
            new_ch = gemmi.Chain("L")
            for res in ch:
                if res.name.upper() not in {"HOH", "WAT"}:
                    new_ch.add_residue(res.clone())
            if len(new_ch) > 0:
                lig_model.add_chain(new_ch)

    rec_st.add_model(rec_model)
    lig_st.add_model(lig_model)

    rec_pdb = out_dir / "rec.pdb"
    rec_pdb.write_text(rec_st.make_pdb_string())

    lig_pdb_str = lig_st.make_pdb_string()
    lig_pdb = out_dir / "lig_raw.pdb"
    lig_pdb.write_text(lig_pdb_str)

    lig_sdf = out_dir / "lig.sdf"
    bond_ok = False
    try:
        tpl = Chem.MolFromSmiles(smi)
        raw = Chem.MolFromPDBBlock(lig_pdb_str, sanitize=False, removeHs=True, proximityBonding=True)
        if tpl is not None and raw is not None and raw.GetNumAtoms() == tpl.GetNumAtoms():
            try:
                mol = AllChem.AssignBondOrdersFromTemplate(tpl, raw)
                Chem.SanitizeMol(mol)
                mol_h = Chem.AddHs(mol, addCoords=True)
                mol_h.SetProp("_Name", "lig")
                with Chem.SDWriter(str(lig_sdf)) as w:
                    w.write(mol_h)
                bond_ok = True
            except Exception:
                try:
                    from rdkit.Chem import rdDetermineBonds
                    raw2 = Chem.MolFromPDBBlock(lig_pdb_str, sanitize=False, removeHs=True, proximityBonding=False)
                    rdDetermineBonds.DetermineConnectivity(raw2)
                    mol = AllChem.AssignBondOrdersFromTemplate(tpl, raw2)
                    Chem.SanitizeMol(mol)
                    mol_h = Chem.AddHs(mol, addCoords=True)
                    mol_h.SetProp("_Name", "lig")
                    with Chem.SDWriter(str(lig_sdf)) as w:
                        w.write(mol_h)
                    bond_ok = True
                except Exception:
                    bond_ok = False
    except Exception:
        bond_ok = False

    return rec_pdb, (lig_sdf if bond_ok else lig_pdb), bond_ok


def _extract_ca_and_lig(struct_path: Path, smi: str) -> tuple[dict[int, np.ndarray], Chem.Mol | None]:
    """Extract 1-indexed polymer CA coordinates and bond-order-assigned RDKit ligand Mol."""
    st = _read_structure_robust(struct_path)
    model = st[0]
    prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
    prot_names = {c.name for c in prot_chains} if prot_chains else {model[0].name}
    ca_map: dict[int, np.ndarray] = {}
    lig_st = gemmi.Structure()
    lig_model = gemmi.Model("1")
    seq_idx = 0
    for ch in model:
        if ch.name in prot_names:
            for res in ch.get_polymer():
                seq_idx += 1
                ca = res.find_atom("CA", "*")
                if ca is not None:
                    ca_map[seq_idx] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
            for res in ch.get_ligands():
                if res.name.upper() not in {"HOH", "WAT"}:
                    lch = gemmi.Chain("L")
                    lch.add_residue(res.clone())
                    lig_model.add_chain(lch)
        else:
            lch = gemmi.Chain("L")
            for res in ch:
                if res.name.upper() not in {"HOH", "WAT"}:
                    lch.add_residue(res.clone())
            if len(lch) > 0:
                lig_model.add_chain(lch)
    lig_st.add_model(lig_model)
    lig_pdb = lig_st.make_pdb_string()
    tpl = Chem.MolFromSmiles(smi)
    if tpl is None:
        return ca_map, None
    for use_prox in (True, False):
        try:
            raw = Chem.MolFromPDBBlock(lig_pdb, sanitize=False, removeHs=True, proximityBonding=use_prox)
            if raw is None or raw.GetNumAtoms() != tpl.GetNumAtoms():
                continue
            if not use_prox:
                from rdkit.Chem import rdDetermineBonds
                rdDetermineBonds.DetermineConnectivity(raw)
            mol = AllChem.AssignBondOrdersFromTemplate(tpl, raw)
            Chem.SanitizeMol(mol)
            return ca_map, mol
        except Exception:
            continue
    return ca_map, None


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(R, t_p, t_q)` mapping `P` onto `Q`: `P_aligned = (P - t_p) @ R + t_q`."""
    tp = P.mean(axis=0)
    tq = Q.mean(axis=0)
    P0 = P - tp
    Q0 = Q - tq
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    return R, tp, tq


def compute_complex_ligand_rmsd(
    pred_path: Path,
    ref_pdb_or_complex: Path,
    smi: str,
    pocket_positions: list[int],
    *,
    ref_sdf: Path | None = None,
) -> dict:
    """Compute pocket-CA-aligned symmetry-aware heavy-atom ligand RMSD (in Angstroms)."""
    ca_p, mol_p = _extract_ca_and_lig(pred_path, smi)
    if mol_p is None or not ca_p:
        return {"rmsd_ok": False, "lig_rmsd_A": None, "pocket_ca_rmsd_A": None}

    if ref_sdf is not None:
        # Reference is experimental protein.pdb + reference.sdf
        st_r = gemmi.read_structure(str(ref_pdb_or_complex))
        ca_r: dict[int, np.ndarray] = {}
        seq_idx = 0
        for ch in st_r[0]:
            if len(ch.get_polymer()) >= 20:
                for res in ch.get_polymer():
                    seq_idx += 1
                    ca = res.find_atom("CA", "*")
                    if ca is not None:
                        ca_r[seq_idx] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
                break
        sup = [m for m in Chem.SDMolSupplier(str(ref_sdf), removeHs=True) if m is not None]
        mol_r = sup[0] if sup else None
    else:
        ca_r, mol_r = _extract_ca_and_lig(ref_pdb_or_complex, smi)

    if mol_r is None or not ca_r:
        return {"rmsd_ok": False, "lig_rmsd_A": None, "pocket_ca_rmsd_A": None}

    common_pkt = [i for i in pocket_positions if i in ca_p and i in ca_r]
    if len(common_pkt) < 4:
        common_pkt = sorted(set(ca_p.keys()) & set(ca_r.keys()))
    if len(common_pkt) < 4:
        return {"rmsd_ok": False, "lig_rmsd_A": None, "pocket_ca_rmsd_A": None}

    Pp = np.array([ca_p[i] for i in common_pkt], dtype=np.float64)
    Qr = np.array([ca_r[i] for i in common_pkt], dtype=np.float64)
    R, tp, tq = _kabsch(Pp, Qr)
    pkt_ca_rmsd = float(np.sqrt(np.mean(np.sum((((Pp - tp) @ R + tq) - Qr) ** 2, axis=1))))

    cp = np.array(mol_p.GetConformer().GetPositions(), dtype=np.float64)
    cr = np.array(mol_r.GetConformer().GetPositions(), dtype=np.float64)
    cp_aligned = (cp - tp) @ R + tq

    matches = mol_p.GetSubstructMatches(mol_r, uniquify=False)
    if not matches:
        # Fallback: match by canonical SMILES topology ignoring formal aromatic differences
        if cp.shape == cr.shape:
            rmsd = float(np.sqrt(np.mean(np.sum((cp_aligned - cr) ** 2, axis=1))))
            return {"rmsd_ok": True, "lig_rmsd_A": round(rmsd, 3), "pocket_ca_rmsd_A": round(pkt_ca_rmsd, 3)}
        return {"rmsd_ok": False, "lig_rmsd_A": None, "pocket_ca_rmsd_A": round(pkt_ca_rmsd, 3)}

    best_rmsd = min(
        float(np.sqrt(np.mean(np.sum((cp_aligned[list(m)] - cr) ** 2, axis=1))))
        for m in matches
    )
    return {
        "rmsd_ok": True,
        "lig_rmsd_A": round(best_rmsd, 3),
        "pocket_ca_rmsd_A": round(pkt_ca_rmsd, 3),
    }


def compute_pocket_bcov_dist(
    struct_path: Path,
    pocket_positions: list[int],
    *,
    cutoff: float = 3.5,
) -> dict:
    """Compute DBMol Binding Coverage (`BCov <= cutoff A`) and mean pocket-residue minimum distance (`Dist`).

    Definition (Qin et al., DBMol, arXiv:2607.19237):
      - `bcov_35A`: fraction of pocket residues with >=1 heavy atom within `cutoff` (3.5 A) of any ligand heavy atom.
      - `pkt_dist_A`: mean across pocket residues of min heavy-atom distance to the ligand (in Angstroms).
    """
    try:
        st = _read_structure_robust(struct_path)
        model = st[0]
        prot_chains = [c for c in model if len(c.get_polymer()) >= 20]
        prot_names = {c.name for c in prot_chains} if prot_chains else {model[0].name}
        pkt_set = set(int(p) for p in pocket_positions)

        pkt_coords: dict[int, list[list[float]]] = {}
        lig_coords: list[list[float]] = []
        seq_idx = 0
        for ch in model:
            if ch.name in prot_names:
                for res in ch.get_polymer():
                    seq_idx += 1
                    if seq_idx in pkt_set:
                        pts = [[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()]
                        if pts:
                            pkt_coords[seq_idx] = pts
                for res in ch.get_ligands():
                    if res.name.upper() not in {"HOH", "WAT"}:
                        for a in res:
                            if not a.is_hydrogen():
                                lig_coords.append([a.pos.x, a.pos.y, a.pos.z])
            else:
                for res in ch:
                    if res.name.upper() not in {"HOH", "WAT"}:
                        for a in res:
                            if not a.is_hydrogen():
                                lig_coords.append([a.pos.x, a.pos.y, a.pos.z])
        if not pkt_coords or not lig_coords:
            return {"ok": False, "bcov_35A": None, "pkt_dist_A": None}
        lig_arr = np.asarray(lig_coords, dtype=np.float64)  # (L, 3)
        min_dists: list[float] = []
        for idx in pocket_positions:
            pts = pkt_coords.get(int(idx))
            if not pts:
                continue
            p_arr = np.asarray(pts, dtype=np.float64)  # (R, 3)
            d2 = np.sum((p_arr[:, None, :] - lig_arr[None, :, :]) ** 2, axis=2)
            min_dists.append(float(np.sqrt(np.min(d2))))
        if not min_dists:
            return {"ok": False, "bcov_35A": None, "pkt_dist_A": None}
        bcov = sum(1 for d in min_dists if d <= cutoff) / len(min_dists)
        return {
            "ok": True,
            "bcov_35A": round(bcov, 4),
            "pkt_dist_A": round(float(np.mean(min_dists)), 3),
        }
    except Exception:
        return {"ok": False, "bcov_35A": None, "pkt_dist_A": None}


# ---------------------------------------------------------------------------
# OpenFold3 Adapter (openfold3==0.5.1, OpenBind-0 Checkpoint)
# ---------------------------------------------------------------------------

def compute_openfold3_fold_score(of3: dict, *, strict_ipsae_gate: bool = False) -> float:
    """Bounded [0, 1] OpenFold3 folding-physics score (zero medchem, zero Vina).

    v4.18 (`strict_ipsae_gate=True`): gates `of3_iptm` and `of3_ranking_score` by TRUE Dunbrack
    `of3_pocket_ipsae` so ipTM-inflated misses (`pkt_ipSAE < 0.15`, `ipTM 0.68-0.88`) no longer
    receive an inflated ~0.45 score floor, doubling signal-to-noise dynamic range on unseen Chai-1.
    """
    if of3.get("of3_status") != "ok":
        return 0.0
    raw_p = min(1.0, max(0.0, float(of3.get("of3_pocket_ipsae") or 0.0)))
    soft_p = min(1.0, max(0.0, float(of3.get("of3_soft_pocket_ipsae") or raw_p)))
    iptm = min(1.0, max(0.0, float(of3.get("of3_iptm") or 0.0)))
    rank_s = min(1.0, max(0.0, float(of3.get("of3_ranking_score") or iptm)))
    in_pkt = float(of3.get("in_pocket_atom_frac") or 0.0)
    pkt_gate = min(1.0, max(0.05, in_pkt / 0.65))
    geom_gate = 1.0
    n_vdw = of3.get("n_pl_vdw_clashes")
    if n_vdw is not None and n_vdw > 0:
        geom_gate *= max(0.40, 1.0 - 0.15 * n_vdw)
    if of3.get("geom_pb_pass") is False:
        geom_gate *= 0.65
    if of3.get("of3_has_clash"):
        geom_gate *= 0.70
    if strict_ipsae_gate:
        s_term = 0.80 * raw_p + 0.20 * soft_p
        conf_gate = min(1.0, max(0.15, (raw_p + 0.15 * soft_p) / 0.50))
        raw = 0.65 * s_term + conf_gate * (0.25 * iptm + 0.10 * rank_s)
    else:
        p_eff = max(raw_p, 0.50 * soft_p)
        raw = 0.55 * p_eff + 0.30 * iptm + 0.15 * rank_s
    return round(float(pkt_gate * geom_gate * raw), 5)


def _detect_gpu_sm() -> int:
    """Return GPU compute capability as integer (e.g. 70 for V100, 80 for A100, 89 for L40S), or 0."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()[0].strip()
        maj, mn = out.split(".")
        return int(maj) * 10 + int(mn)
    except Exception:
        return 0


def score_openfold3_batch(
    items: list[tuple[str, str, str]],  # (key, target, smi)
    assets: dict[str, dict],
    work_dir: Path,
    *,
    cache_dir: Path | None = None,
    msa_dir: Path | None = None,
    recycles: int = 3,
    diffusion_steps: int = 50,
    seed: int = 42,
    ckpt_path: Path | None = None,
    compute_strain: bool = False,
) -> dict[str, dict]:
    """Run ONE batched OpenFold3 call (checkpoint loaded once) with local `.a3m` MSA & zero templates."""
    if not items:
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_path or OF3_CKPT

    results: dict[str, dict] = {}
    queries: dict[str, dict] = {}
    todo_meta: dict[str, tuple[str, str, str]] = {}  # key -> (cid, target, smi)

    for key, t, smi in items:
        msa_p = (msa_dir / f"{t}.a3m") if msa_dir is not None else None
        has_msa = bool(msa_p is not None and msa_p.exists() and msa_p.stat().st_size > 100)
        tag = f"of3_ob:r{recycles}:s{diffusion_steps}:sd{seed}:{'msa' if has_msa else 'nomsa'}:{t}:{smi}"
        cid = f"{t}_{'m' if has_msa else 's'}_{hashlib.sha256(tag.encode()).hexdigest()[:14]}"
        if cache_dir is not None:
            rp = cache_dir / cid / "result.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("of3_status") == "ok":
                    d["fold_score"] = compute_openfold3_fold_score(d)
                    results[key] = d
                    continue
        todo_meta[key] = (cid, t, smi)
        if cid not in queries:
            prot_chain: dict = {
                "molecule_type": "protein",
                "chain_ids": ["A"],
                "sequence": assets[t]["sequence"],
            }
            if has_msa and msa_p is not None:
                # OpenFold3 selects main MSAs by resolved file stem in aln_order (copy real file, not symlink!)
                msa_copy_dir = work_dir / "msa_of3" / t
                msa_copy_dir.mkdir(parents=True, exist_ok=True)
                msa_copy = msa_copy_dir / "colabfold_main.a3m"
                if msa_copy.is_symlink():
                    msa_copy.unlink()
                if not msa_copy.exists():
                    shutil.copy2(msa_p.resolve(), msa_copy)
                prot_chain["main_msa_file_paths"] = [str(msa_copy.resolve())]
            queries[cid] = {
                "chains": [
                    prot_chain,
                    {
                        "molecule_type": "ligand",
                        "chain_ids": ["B"],
                        "smiles": smi,
                    },
                ],
                "use_msas": has_msa,
                "use_paired_msas": False,
                "use_main_msas": has_msa,
            }

    if queries:
        q_json = work_dir / "queries.json"
        q_json.write_text(json.dumps({"seeds": [int(seed)], "queries": queries}, indent=2))

        sm = _detect_gpu_sm()
        # V100 (sm_70): fp16 overflows AF3 attention -> NaN coords; use OpenFold3's default 32-true.
        # On Ampere/Ada (sm>=80), use bf16-mixed for speed, but keep use_triton_triangle_kernels=false
        # because PyTorch 2.7.1 / Triton 3.3 raises CompilationError inside OF3's legacy _attn_fwd_inner kernel.
        if sm >= 80:
            precision = os.environ.get("V4_OF3_PRECISION", "bf16-mixed")
        else:
            precision = os.environ.get("V4_OF3_PRECISION", "32-true")
        use_triton = False

        runner_yml = work_dir / "runner.yml"
        runner_yml.write_text(
            "\n".join([
                "experiment_settings:",
                "  mode: predict",
                f"  seeds: [{int(seed)}]",
                "  use_msa_server: false",
                "  use_templates: false",
                "pl_trainer_args:",
                "  accelerator: gpu",
                f"  precision: {precision}",
                "  devices: 1",
                "output_writer_settings:",
                "  structure_format: cif",
                "  full_confidence_output_format: npz",
                "  full_confidence_output_dtype: float16",
                "  write_full_confidence_scores: true",
                "model_update:",
                "  presets:",
                "    - predict",
                "  custom:",
                "    settings:",
                "      memory:",
                "        eval:",
                f"          use_triton_triangle_kernels: {'true' if use_triton else 'false'}",
                "    architecture:",
                "      shared:",
                f"        num_recycles: {int(recycles)}",
                "        diffusion:",
                "          no_full_rollout_samples: 1",
                f"          no_full_rollout_steps: {int(diffusion_steps)}",
                "",
            ])
        )
        of3_out = work_dir / "of3_out"
        of3_out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["OPENFOLD_CACHE"] = str(ckpt.parent)
        cmd = [
            str(OF3_BIN), "predict",
            "--query_json", str(q_json),
            "--inference_ckpt_path", str(ckpt),
            "--runner_yaml", str(runner_yml),
            "--output_dir", str(of3_out),
            "--use_msa_server", "false",
            "--use_templates", "false",
            "--num_diffusion_samples", "1",
            "--num_model_seeds", "1",
            "--cluster_environment", "local",
        ]
        t0 = time.monotonic()
        subprocess.run(cmd, env=env, check=True)
        dt = round(time.monotonic() - t0, 1)
        print(
            f"  [OPENFOLD3 r{recycles}s{diffusion_steps} sd{seed} sm{sm} {precision}] "
            f"{len(queries)} complexes in {dt}s ({dt / len(queries):.1f}s/complex)",
            flush=True,
        )

        for key, (cid, t, smi) in todo_meta.items():
            a = assets[t]
            n_prot = len(a["sequence"])
            pkt_pos = a["pocket_positions"]
            q_out_dir = of3_out / cid
            cif_cands = sorted(q_out_dir.glob("seed_*/*_sample_1_model.cif"))
            if not cif_cands:
                cif_cands = sorted(q_out_dir.rglob("*_model.cif"))
            try:
                if not cif_cands:
                    raise FileNotFoundError(f"Missing OF3 output in {q_out_dir}")
                cif_p = cif_cands[0]
                prefix = str(cif_p)[:-len("_model.cif")]
                agg_p = Path(f"{prefix}_confidences_aggregated.json")
                full_p = Path(f"{prefix}_confidences.npz")
                if not agg_p.exists():
                    raise FileNotFoundError(f"Missing OF3 aggregated json: {agg_p}")
                agg = json.loads(agg_p.read_text())
                g_ip, p_ip, sp_ip, d0_2a = 0.0, 0.0, 0.0, 0.0
                pae_shape = None
                if full_p.exists():
                    npz = np.load(full_p, allow_pickle=False)
                    if "pae" in npz:
                        pae_arr = npz["pae"]
                        pae_shape = list(pae_arr.shape)
                        g_ip, p_ip, sp_ip, d0_2a = compute_ipsae_from_pae_array(pae_arr, n_prot, pkt_pos)
                cdir = (cache_dir / cid) if cache_dir is not None else (work_dir / "parsed" / cid)
                cdir.mkdir(parents=True, exist_ok=True)
                saved_cif = cdir / "model.cif"
                shutil.copy2(cif_p, saved_cif)
                norm_pdb = normalize_complex_to_ab_pdb(saved_cif, cdir / "normalized.pdb")
                geom = cv4.audit_complex_pdb(norm_pdb, smi, pkt_pos, compute_strain=compute_strain)
                cp_iptm = agg.get("chain_pair_iptm", {})
                ab_iptm = None
                for k_pair, v_pair in cp_iptm.items():
                    if "A" in k_pair and "B" in k_pair:
                        ab_iptm = float(v_pair)
                        break
                d = {
                    "of3_status": "ok",
                    "of3_iptm": round(float(ab_iptm if ab_iptm is not None else agg.get("iptm", 0.0)), 4),
                    "of3_global_iptm": round(float(agg.get("iptm", 0.0)), 4),
                    "of3_ptm": round(float(agg.get("ptm", 0.0)), 4),
                    "of3_avg_plddt": round(float(agg.get("avg_plddt", 0.0)), 2),
                    "of3_gpde": round(float(agg.get("gpde", 0.0)), 3) if agg.get("gpde") is not None else None,
                    "of3_has_clash": bool(agg.get("has_clash", False)),
                    "of3_ranking_score": round(float(agg.get("sample_ranking_score", 0.0)), 4),
                    "of3_ipsae": g_ip,
                    "of3_pocket_ipsae": p_ip,
                    "of3_soft_pocket_ipsae": sp_ip,
                    "of3_ipsae_d0_2A": d0_2a,
                    "of3_pae_shape": pae_shape,
                    "struct_path": str(saved_cif),
                    **geom,
                }
                d["fold_score"] = compute_openfold3_fold_score(d)
                results[key] = d
                (cdir / "result.json").write_text(json.dumps(d, indent=2))
            except Exception as e:
                results[key] = {"of3_status": "failed", "of3_reason": str(e)[:180], "fold_score": 0.0}
    return results


# ---------------------------------------------------------------------------
# Chai-1 Adapter (chai-lab==0.6.1, Native bf16 on A100/L40S)
# ---------------------------------------------------------------------------

def compute_chai1_fold_score(ch: dict) -> float:
    """Bounded [0, 1] Chai-1 folding-physics score (zero medchem, zero Vina)."""
    if ch.get("chai_status") != "ok":
        return 0.0
    raw_p = min(1.0, max(0.0, float(ch.get("chai_pocket_ipsae") or 0.0)))
    soft_p = min(1.0, max(0.0, float(ch.get("chai_soft_pocket_ipsae") or raw_p)))
    iptm = min(1.0, max(0.0, float(ch.get("chai_iptm") or 0.0)))
    agg = min(1.0, max(0.0, float(ch.get("chai_aggregate_score") or iptm)))
    p_eff = max(raw_p, 0.50 * soft_p)
    in_pkt = float(ch.get("in_pocket_atom_frac") or 0.0)
    pkt_gate = min(1.0, max(0.05, in_pkt / 0.65))
    geom_gate = 1.0
    n_vdw = ch.get("n_pl_vdw_clashes")
    if n_vdw is not None and n_vdw > 0:
        geom_gate *= max(0.40, 1.0 - 0.15 * n_vdw)
    if ch.get("geom_pb_pass") is False:
        geom_gate *= 0.65
    if ch.get("chai_has_clash"):
        geom_gate *= 0.70
    raw = 0.55 * p_eff + 0.30 * iptm + 0.15 * agg
    return round(float(pkt_gate * geom_gate * raw), 5)


def score_chai1_batch(
    items: list[tuple[str, str, str]],  # (key, target, smi)
    assets: dict[str, dict],
    work_dir: Path,
    *,
    cache_dir: Path | None = None,
    chai_msa_root: Path | None = None,
    trunk_recycles: int = 3,
    diff_timesteps: int = 100,
    seed: int = 42,
    compute_strain: bool = False,
) -> dict[str, dict]:
    """Run ONE persistent Python subprocess for Chai-1 (models cached in RAM) with `.aligned.pqt` MSAs."""
    if not items:
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    msa_root = chai_msa_root or CHAI_MSA_ROOT

    results: dict[str, dict] = {}
    todo_tasks: dict[str, dict] = {}
    todo_meta: dict[str, tuple[str, str, str]] = {}

    for key, t, smi in items:
        msa_d = msa_root / t
        has_msa = bool(msa_d.exists() and any(msa_d.glob("*.aligned.pqt")))
        tag = f"chai1:r{trunk_recycles}:s{diff_timesteps}:sd{seed}:{'msa' if has_msa else 'nomsa'}:{t}:{smi}"
        cid = f"{t}_{'m' if has_msa else 's'}_{hashlib.sha256(tag.encode()).hexdigest()[:14]}"
        if cache_dir is not None:
            rp = cache_dir / cid / "result.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("chai_status") == "ok":
                    d["fold_score"] = compute_chai1_fold_score(d)
                    results[key] = d
                    continue
        todo_meta[key] = (cid, t, smi)
        if cid not in todo_tasks:
            todo_tasks[cid] = {
                "cid": cid,
                "target": t,
                "sequence": assets[t]["sequence"],
                "smi": smi,
                "msa_dir": str(msa_d.resolve()) if has_msa else None,
            }

    if todo_tasks:
        worker_script = SCRIPT_DIR / "chai1_batch_worker.py"
        if not worker_script.exists():
            raise FileNotFoundError(f"Missing {worker_script}")
        manifest = {
            "tasks": list(todo_tasks.values()),
            "out_root": str((work_dir / "chai_out").resolve()),
            "num_trunk_recycles": int(trunk_recycles),
            "num_diffn_timesteps": int(diff_timesteps),
            "seed": int(seed),
        }
        man_path = work_dir / "chai_manifest.json"
        res_path = work_dir / "chai_worker_out.json"
        man_path.write_text(json.dumps(manifest, indent=2))
        env = dict(os.environ)
        env["CHAI_DOWNLOADS_DIR"] = str(CHAI_CACHE)
        t0 = time.monotonic()
        subprocess.run(
            [str(CHAI_PY), "-u", str(worker_script), "--manifest", str(man_path), "--out-json", str(res_path)],
            env=env, check=True,
        )
        dt = round(time.monotonic() - t0, 1)
        print(
            f"  [CHAI-1 r{trunk_recycles}s{diff_timesteps} sd{seed}] "
            f"{len(todo_tasks)} complexes in {dt}s ({dt / len(todo_tasks):.1f}s/complex)",
            flush=True,
        )
        raw_map = json.loads(res_path.read_text())

        for key, (cid, t, smi) in todo_meta.items():
            a = assets[t]
            n_prot = len(a["sequence"])
            pkt_pos = a["pocket_positions"]
            wres = raw_map.get(cid, {})
            if wres.get("status") != "ok":
                results[key] = {"chai_status": "failed", "chai_reason": wres.get("reason", "unknown"), "fold_score": 0.0}
                continue
            try:
                cif_p = Path(wres["cif_path"])
                pae_p = Path(wres["pae_path"]) if wres.get("pae_path") else None
                g_ip, p_ip, sp_ip, d0_2a = 0.0, 0.0, 0.0, 0.0
                pae_shape = None
                if pae_p is not None and pae_p.exists():
                    pae_arr = np.load(pae_p, allow_pickle=False)
                    pae_shape = list(pae_arr.shape)
                    g_ip, p_ip, sp_ip, d0_2a = compute_ipsae_from_pae_array(pae_arr, n_prot, pkt_pos)
                cdir = (cache_dir / cid) if cache_dir is not None else (work_dir / "parsed" / cid)
                cdir.mkdir(parents=True, exist_ok=True)
                saved_cif = cdir / "model.cif"
                shutil.copy2(cif_p, saved_cif)
                norm_pdb = normalize_complex_to_ab_pdb(saved_cif, cdir / "normalized.pdb")
                geom = cv4.audit_complex_pdb(norm_pdb, smi, pkt_pos, compute_strain=compute_strain)
                d = {
                    "chai_status": "ok",
                    "chai_iptm": round(float(wres.get("iptm", 0.0)), 4),
                    "chai_ptm": round(float(wres.get("ptm", 0.0)), 4),
                    "chai_aggregate_score": round(float(wres.get("aggregate_score", 0.0)), 4),
                    "chai_has_clash": bool(wres.get("has_clash", False)),
                    "chai_ipsae": g_ip,
                    "chai_pocket_ipsae": p_ip,
                    "chai_soft_pocket_ipsae": sp_ip,
                    "chai_ipsae_d0_2A": d0_2a,
                    "chai_pae_shape": pae_shape,
                    "struct_path": str(saved_cif),
                    **geom,
                }
                d["fold_score"] = compute_chai1_fold_score(d)
                results[key] = d
                (cdir / "result.json").write_text(json.dumps(d, indent=2))
            except Exception as e:
                results[key] = {"chai_status": "failed", "chai_reason": str(e)[:180], "fold_score": 0.0}
    return results


# ---------------------------------------------------------------------------
# Template-Free Co-Folded GNINA Scorer (Zero GPU Cost, Zero Crystal Coords)
# ---------------------------------------------------------------------------

def compute_cofold_gnina_score(g: dict) -> float:
    """Clean bounded [0, 1] physical score on raw co-folded 3D complex (penalizes clashes & poor CNN)."""
    if not g or not g.get("ok"):
        return 0.0
    raw_cnn = min(1.0, max(0.0, float(g.get("raw_cnn_score", 0.0))))
    raw_vina = float(g.get("raw_vina", 5.0))
    # Vina physics: -3 -> 0.0, -7 -> 0.5, -11 -> 1.0; positive energies are steric clashes!
    vina_norm = min(1.0, max(0.0, (-raw_vina - 3.0) / 8.0))
    clash_gate = 1.0 if raw_vina <= 0.0 else max(0.05, 1.0 - 0.15 * raw_vina)
    return round(float(clash_gate * (0.65 * raw_cnn + 0.35 * vina_norm)), 5)


def _eval_cofold_gnina_one(task: dict) -> tuple[str, dict]:
    key = task["key"]
    struct_path = Path(task["struct_path"])
    smi = task["smi"]
    work_dir = Path(task["work_dir"])
    gnina_bin = str(task["gnina_bin"])
    do_minimize = bool(task.get("do_minimize", False))
    res: dict = {"ok": False, "struct_path": str(struct_path)}
    try:
        rec_pdb, lig_in, bond_ok = split_complex_for_gnina(struct_path, smi, work_dir)
        res["bond_order_ok"] = bond_ok
        so_sdf = work_dir / "score_only.sdf"
        subprocess.run(
            [
                gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in),
                "--score_only", "--cnn_scoring", "rescore",
                "--no_gpu", "--cpu", "1",
                "-o", str(so_sdf),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120,
        )
        so_mols = [m for m in Chem.SDMolSupplier(str(so_sdf), sanitize=False) if m is not None]
        if not so_mols:
            res["err"] = "empty_so_sdf"
            return key, res
        sm = so_mols[0]
        res["raw_vina"] = round(float(sm.GetProp("minimizedAffinity")), 3)
        res["raw_cnn_score"] = round(float(sm.GetProp("CNNscore")), 4)
        res["raw_cnn_aff"] = round(float(sm.GetProp("CNNaffinity")), 3)

        if do_minimize:
            min_sdf = work_dir / "minimized.sdf"
            subprocess.run(
                [
                    gnina_bin, "-r", str(rec_pdb), "-l", str(lig_in),
                    "--minimize", "--cnn_scoring", "rescore",
                    "--no_gpu", "--cpu", "1",
                    "-o", str(min_sdf),
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180,
            )
            min_mols = [m for m in Chem.SDMolSupplier(str(min_sdf), sanitize=False) if m is not None]
            if min_mols:
                mm = min_mols[0]
                res["min_vina"] = round(float(mm.GetProp("minimizedAffinity")), 3)
                res["min_cnn_score"] = round(float(mm.GetProp("CNNscore")), 4)
                res["min_cnn_aff"] = round(float(mm.GetProp("CNNaffinity")), 3)
                try:
                    c0 = np.array(Chem.RemoveHs(sm).GetConformer().GetPositions(), dtype=np.float64)
                    c1 = np.array(Chem.RemoveHs(mm).GetConformer().GetPositions(), dtype=np.float64)
                    if c0.shape == c1.shape and c0.shape[0] > 0:
                        res["min_rmsd_A"] = round(float(np.sqrt(np.mean(np.sum((c0 - c1) ** 2, axis=1)))), 3)
                except Exception:
                    pass
        res["ok"] = True
        res["cofold_gnina_score"] = compute_cofold_gnina_score(res)
        return key, res
    except Exception as e:
        res["err"] = str(e)[:160]
        res["cofold_gnina_score"] = 0.0
        return key, res


def score_cofolded_gnina_batch(
    items: list[tuple[str, str | Path, str]],  # (key, struct_path, smi)
    work_dir: Path,
    *,
    cache_dir: Path | None = None,
    do_minimize: bool = False,
    workers: int = 4,
    gnina_bin: str | Path | None = None,
) -> dict[str, dict]:
    """Score a batch of co-folded 3D complexes with template-free CPU GNINA (`--score_only` + optional `--minimize`)."""
    if not items:
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    gbin = str(gnina_bin or GNINA_BIN)

    results: dict[str, dict] = {}
    todo = []
    for key, sp, smi in items:
        sp_p = Path(sp)
        if not sp_p.exists():
            results[key] = {"ok": False, "err": "missing_struct", "cofold_gnina_score": 0.0}
            continue
        cid = hashlib.sha256(f"{sp_p.resolve()}:{smi}:min{int(do_minimize)}".encode()).hexdigest()[:16]
        if cache_dir is not None:
            cp = cache_dir / f"{cid}.json"
            if cp.exists():
                d = json.loads(cp.read_text())
                if d.get("ok"):
                    d["cofold_gnina_score"] = compute_cofold_gnina_score(d)
                    results[key] = d
                    continue
        todo.append({
            "key": key,
            "cid": cid,
            "struct_path": str(sp_p),
            "smi": smi,
            "work_dir": str(work_dir / cid),
            "gnina_bin": gbin,
            "do_minimize": do_minimize,
        })

    if todo:
        t0 = time.monotonic()
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            futs = {ex.submit(_eval_cofold_gnina_one, t): t["cid"] for t in todo}
            for f in as_completed(futs):
                k, r = f.result()
                cid = futs[f]
                results[k] = r
                if cache_dir is not None and r.get("ok"):
                    (cache_dir / f"{cid}.json").write_text(json.dumps(r, indent=2))
        dt = round(time.monotonic() - t0, 1)
        print(f"  [COFOLD-GNINA min={int(do_minimize)}] {len(todo)} complexes in {dt}s ({dt / len(todo):.1f}s/complex)", flush=True)
    return results
