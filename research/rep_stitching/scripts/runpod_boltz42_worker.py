"""Standalone High-Fidelity Held-Out Boltz-2 Worker for RunPod GPUs (RTX 4090 / A6000 / L40S).

Bit-for-bit identical protocol to mypc_heldout_boltz42_audit.py (Graph-Search Stage 4 protocol):
  --recycling_steps 3 --sampling_steps 50 --diffusion_samples 1
  --sampling_steps_affinity 50 --diffusion_samples_affinity 1
  --affinity_mw_correction --seed 42 --no_kernels --output_format pdb --write_full_pae
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolTransforms
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}


def atomic_write(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def get_fixture_dir(fixture_root: Path, target: str) -> Path:
    if target == "brd4":
        return fixture_root / "brd4-benchmark-20261218" / "fixture"
    return fixture_root / "dbmol7-fixtures" / target


def get_pocket_json(fixture_root: Path, target: str) -> dict:
    return json.loads((get_fixture_dir(fixture_root, target) / "pocket.json").read_text())


def parse_pdb_contacts(pdb_path: Path, cutoff: float = 4.0):
    prot, lig = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            resn = line[17:20].strip()
            resi = int(line[22:26])
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            prot.append((resn, resi, aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
        elif line.startswith("HETATM"):
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                lig.append((aname, elem, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    contacts = set()
    hbonds = []
    for resn, resi, aname, pelem, px, py, pz in prot:
        for laname, lelem, lx, ly, lz in lig:
            dist = math.sqrt((px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2)
            if dist <= cutoff:
                contacts.add(f"{resn}{resi}")
            if dist <= 3.5 and pelem in ("N", "O") and lelem in ("N", "O"):
                hbonds.append((round(dist, 2), f"{resn}{resi}.{aname}", f"LIG.{laname}"))
    hbonds.sort()
    return contacts, hbonds[:10]


def exp_crystal_contacts(fixture_root: Path, target: str, cutoff: float = 4.0) -> set[str]:
    fdir = get_fixture_dir(fixture_root, target)
    prot_p = fdir / "protein.pdb"
    sdf_p = fdir / "reference.sdf"
    if not prot_p.exists() or not sdf_p.exists():
        return set()
    prot, seen_res, res_to_seqidx = [], [], {}
    for line in prot_p.read_text().splitlines():
        if line.startswith("ATOM"):
            chain = line[21]
            resn = line[17:20].strip()
            resi = line[22:27].strip()
            key = (chain, resi)
            if key not in res_to_seqidx:
                seen_res.append(key)
                res_to_seqidx[key] = len(seen_res)
            seq_i = res_to_seqidx[key]
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[0]).upper()
            if elem != "H":
                prot.append((resn, seq_i, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    suppl = Chem.SDMolSupplier(str(sdf_p), removeHs=True)
    mol = suppl[0] if len(suppl) > 0 else None
    if mol is None or mol.GetNumConformers() == 0:
        return set()
    conf = mol.GetConformer()
    lig_xyz = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    contacts = set()
    for resn, seq_i, px, py, pz in prot:
        for p in lig_xyz:
            if (px - p.x) ** 2 + (py - p.y) ** 2 + (pz - p.z) ** 2 <= cutoff * cutoff:
                contacts.add(f"{resn}{seq_i}")
                break
    return contacts


def check_boltz2_pdb_geometry_clash(pdb_path: Path, canonical_smiles: str) -> dict:
    out = {
        "pdb_exists": pdb_path.exists(),
        "geom_checked": False,
        "lig_sanitized": False,
        "max_bond_err_A": None,
        "n_internal_clashes": None,
        "n_pl_clashes_lt2A": None,
        "n_pl_vdw_clashes": None,
        "min_pl_dist_A": None,
        "geom_clash_pass": False,
    }
    if not pdb_path.exists():
        return out
    try:
        lines = pdb_path.read_text().splitlines()
        prot_coords, prot_elems = [], []
        lig_lines, lig_coords, lig_elems = [], [], []
        for ln in lines:
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            chain = ln[21:22].strip()
            elem = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
            elem = elem.capitalize() if len(elem) <= 2 else elem[0].upper()
            if elem == "H":
                continue
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            if chain == "A":
                prot_coords.append((x, y, z))
                prot_elems.append(elem)
            elif chain == "B":
                lig_coords.append((x, y, z))
                lig_elems.append(elem)
                lig_lines.append(ln)
        if not prot_coords or not lig_coords:
            return out
        P = np.asarray(prot_coords, dtype=np.float64)
        L = np.asarray(lig_coords, dtype=np.float64)
        dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dmat.min())
        n_lt2 = int((dmat < 2.0).sum())
        p_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in prot_elems], dtype=np.float64)
        l_rad = np.asarray([VDW_RADII.get(e, 1.70) for e in lig_elems], dtype=np.float64)
        n_vdw_clash = int((dmat < 0.60 * (p_rad[:, None] + l_rad[None, :])).sum())
        out["min_pl_dist_A"] = round(min_pl, 3)
        out["n_pl_clashes_lt2A"] = n_lt2
        out["n_pl_vdw_clashes"] = n_vdw_clash

        mol_3d = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=False, removeHs=True)
        ref_mol = Chem.MolFromSmiles(canonical_smiles)
        sanitized, max_bond_err, n_int_clash = False, None, None
        if mol_3d is not None and ref_mol is not None:
            try:
                mol_bo = AllChem.AssignBondOrdersFromTemplate(ref_mol, mol_3d)
                Chem.SanitizeMol(mol_bo)
                sanitized = True
                conf = mol_bo.GetConformer()
                ref_h = Chem.AddHs(ref_mol)
                AllChem.EmbedMolecule(ref_h, randomSeed=17)
                try:
                    AllChem.MMFFOptimizeMolecule(ref_h, maxIters=200)
                except Exception:
                    pass
                ref_nh = Chem.RemoveHs(ref_h)
                match = mol_bo.GetSubstructMatch(ref_nh)
                if len(match) == ref_nh.GetNumAtoms():
                    ref_conf = ref_nh.GetConformer()
                    errs = [
                        abs(rdMolTransforms.GetBondLength(conf, match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
                            - rdMolTransforms.GetBondLength(ref_conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                        for b in ref_nh.GetBonds()
                    ]
                    if errs:
                        max_bond_err = float(max(errs))
                else:
                    errs = [
                        abs(rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()) - 1.5)
                        if (rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()) < 1.0 or
                            rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()) > 2.15)
                        else 0.0
                        for b in mol_bo.GetBonds()
                    ]
                    max_bond_err = float(max(errs)) if errs else 0.0
                dm = Chem.GetDistanceMatrix(mol_bo)
                pos = conf.GetPositions()
                pdist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                nb_mask = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
                n_int_clash = int((pdist[nb_mask] < 1.15).sum()) if nb_mask.any() else 0
            except Exception:
                pdist = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
                tri = np.triu(np.ones_like(pdist, dtype=bool), k=1)
                n_int_clash = int((pdist[tri] < 0.90).sum()) if tri.any() else 0

        out["geom_checked"] = True
        out["lig_sanitized"] = sanitized
        out["max_bond_err_A"] = round(max_bond_err, 3) if max_bond_err is not None else None
        out["n_internal_clashes"] = n_int_clash
        bond_ok = (max_bond_err is not None and max_bond_err < 0.25)
        int_ok = (n_int_clash is not None and n_int_clash == 0)
        pl_ok = (n_vdw_clash == 0 and 1.80 <= min_pl <= 5.00)
        out["geom_clash_pass"] = bool(sanitized and bond_ok and int_ok and pl_ok)
    except Exception as e:
        out["geom_err"] = str(e)[:150]
    return out


def compute_ipsae_from_pae(pae_npz: Path, prot_len: int, pae_cut: float = 10.0) -> float:
    data = np.load(pae_npz)
    pae = data["pae"] if "pae" in data else data[list(data.keys())[0]]
    if pae.ndim == 3:
        pae = pae[0]
    if pae.shape[0] <= prot_len:
        return 0.0
    sub_pl = pae[:prot_len, prot_len:]
    sub_lp = pae[prot_len:, :prot_len]

    def dir_score(mat):
        best = 0.0
        for row in mat:
            valid = row[row < pae_cut]
            n0 = len(valid)
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * (max(n0, 16) - 15) ** (1.0 / 3.0) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(sub_pl), dir_score(sub_lp)), 4)


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return round(len(a & b) / float(len(a | b)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boltz-bin", default="/usr/local/bin/boltz")
    ap.add_argument("--boltz-cache", default="/workspace/boltz_cache")
    ap.add_argument("--fixture-root", default="/workspace/fixtures")
    ap.add_argument("--work-root", default="/workspace/rep_stitching/work")
    args = ap.parse_args()

    t0 = time.time()
    fixture_root = Path(args.fixture_root)
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.panel_json).read_text())

    by_tgt = {}
    for r in rows:
        by_tgt.setdefault(r["target"].lower(), []).append(r)

    work_root = Path(args.work_root) / f"rp_b42_{os.getpid()}"
    work_root.mkdir(parents=True, exist_ok=True)

    for tgt, trows in by_tgt.items():
        seq = get_pocket_json(fixture_root, tgt)["protein_sequence"]
        exp_c = exp_crystal_contacts(fixture_root, tgt)
        todo = [r for r in trows if not r.get("b42_ok")]
        print(f"\n=== [RunPod Boltz-2 seed={args.seed} rec=3 steps=50 mw_corr] {tgt.upper()} (todo={len(todo)}/{len(trows)}, exp_cryst_contacts={len(exp_c)}) ===", flush=True)

        for b_idx, start in enumerate(range(0, len(todo), args.batch_size)):
            chunk = todo[start : start + args.batch_size]
            bdir = work_root / f"{tgt}_b{b_idx}"
            idir = bdir / "in"
            odir = bdir / "out"
            idir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)

            meta = {}
            for k, r in enumerate(chunk):
                m = Chem.MolFromSmiles(r["smiles"])
                if m is None:
                    r["b42_ok"] = False
                    continue
                can = Chem.MolToSmiles(m, canonical=True)
                cid = f"h_{tgt}_{b_idx}_{k}"
                (idir / f"{cid}.yaml").write_text(json.dumps({
                    "version": 1,
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                        {"ligand": {"id": "B", "smiles": can}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }))
                meta[cid] = (r, can)

            if not meta:
                continue

            cmd = [
                args.boltz_bin, "predict", str(idir),
                "--cache", args.boltz_cache, "--out_dir", str(odir),
                "--accelerator", "gpu", "--model", "boltz2",
                "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
                "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
                "--affinity_mw_correction", "--seed", str(args.seed), "--no_kernels",
                "--output_format", "pdb", "--preprocessing-threads", "8",
                "--num_workers", "2", "--write_full_pae",
            ]
            bt0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            bel = time.time() - bt0
            print(f"  [{tgt.upper()} batch {b_idx}] {len(meta)} mols in {bel:.1f}s ({bel/len(meta):.1f}s/mol, rc={proc.returncode})", flush=True)
            if proc.returncode != 0:
                print(f"  STDERR: {proc.stderr[-600:]}", flush=True)

            pred_roots = list(odir.glob("boltz_results_*/predictions"))
            pred_root = pred_roots[0] if pred_roots else None
            for cid, (r, can) in meta.items():
                pred = (pred_root / cid) if (pred_root and (pred_root / cid).is_dir()) else None
                if pred and (pred / f"affinity_{cid}.json").exists():
                    aff = json.loads((pred / f"affinity_{cid}.json").read_text())
                    conf = json.loads((pred / f"confidence_{cid}_model_0.json").read_text())
                    pae_p = pred / f"pae_{cid}_model_0.npz"
                    pdb_p = pred / f"{cid}_model_0.pdb"
                    ipsae = compute_ipsae_from_pae(pae_p, len(seq)) if pae_p.exists() else None
                    contacts, hbonds = parse_pdb_contacts(pdb_p) if pdb_p.exists() else (set(), [])
                    geom = check_boltz2_pdb_geometry_clash(pdb_p, can)
                    m = Chem.MolFromSmiles(can)
                    r.update({
                        "b42_ok": True,
                        "b42_ipsae": ipsae,
                        "b42_iptm": round(float(conf.get("iptm", 0.0)), 4),
                        "b42_ptm": round(float(conf.get("ptm", 0.0)), 4),
                        "b42_conf": round(float(conf.get("confidence_score", 0.0)), 4),
                        "b42_aff_prob": round(float(aff["affinity_probability_binary"]), 4),
                        "b42_aff_val": round(float(aff["affinity_pred_value"]), 4),
                        "b42_n_contacts": len(contacts),
                        "b42_contacts": sorted(contacts),
                        "b42_n_hbonds": len(hbonds),
                        "b42_hbonds": hbonds[:5],
                        "b42_pkt_jacc_exp_cryst": jaccard(contacts, exp_c) if exp_c else None,
                        "b42_geom_pass": geom.get("geom_clash_pass"),
                        "b42_max_bond_err_A": geom.get("max_bond_err_A"),
                        "b42_vdw_clashes": geom.get("n_pl_vdw_clashes"),
                        "qed": round(float(QED.qed(m)), 3),
                        "sa": round(float(sascorer.calculateScore(m)), 2),
                        "mw": round(float(Descriptors.MolWt(m)), 1),
                    })
                else:
                    r["b42_ok"] = False
            shutil.rmtree(bdir, ignore_errors=True)
            atomic_write(out_p, rows)

        cryst_rows = [r for r in trows if r.get("role") == "crystal_ref" and r.get("b42_ok")]
        if cryst_rows:
            bc = set(cryst_rows[0].get("b42_contacts", []))
            for r in trows:
                if r.get("b42_ok"):
                    r["b42_pkt_jacc_boltz_cryst"] = jaccard(set(r.get("b42_contacts", [])), bc)
        atomic_write(out_p, rows)
        ok_n = sum(1 for r in trows if r.get("b42_ok"))
        g_n = sum(1 for r in trows if r.get("b42_geom_pass"))
        print(f"  [{tgt.upper()} SUMMARY] ok={ok_n}/{len(trows)} 3D_pass={g_n}/{ok_n}", flush=True)

    shutil.rmtree(work_root, ignore_errors=True)
    print(f"\n[RunPod Boltz-42 DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
