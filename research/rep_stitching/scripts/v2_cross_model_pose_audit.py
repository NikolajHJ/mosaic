#!/usr/bin/env python3
"""Independent Cross-Model 3D Pose Convergence Audit (Boltz-2 + MSA vs Protenix Base + MSA).

Given a panel JSON of (target, arm, smiles) leads, folds each unique (target, smiles) pair
completely independently with:
  1) Blind High-Fidelity Boltz-2 + MSA (rec=3, steps=50, seed=42) -> PDB
  2) Blind High-Fidelity Protenix Base v1.0.0 + MSA (N_cycle=4, N_step=50, seed=17) -> 3D coords

Computes exact Kabsch pocket-aligned 3D cross-oracle physical convergence metrics matching
Graph Search v4.9.1:
  - `glob_ca_A`    : global C-alpha RMSD (A) between Boltz-2 and Protenix Base
  - `pkt_ca_A`     : pocket C-alpha RMSD (A) after pocket-CA Kabsch alignment
  - `pkt_lig_cent_A`: pocket-aligned 3D ligand heavy-atom centroid distance (A) (`pktLigC`)
  - `bz_px_pkt_jacc`: Jaccard overlap of <= 8.0 A ligand-pocket C-alpha contacts between both models
  - `bz_pkt_occ` / `px_pkt_occ`: 4.5 A heavy-atom fraction of contacts inside pocket.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))

from mypc_gpu_oracle_worker import BOLTZ_CACHE, atomic_write, get_pocket_json
from mypc_heldout_boltz42_audit import BOLTZ_BIN


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (rmsd, R, Pm, Qm) aligning P onto Q: P_al = (P - Pm) @ R.T + Qm."""
    Pm = P.mean(axis=0)
    Qm = Q.mean(axis=0)
    Pc = P - Pm
    Qc = Q - Qm
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    P_al = Pc @ R.T + Qm
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=1))))
    return rmsd, R, Pm, Qm


def parse_boltz_pdb(pdb_path: Path, pkt_1b: set[int]) -> dict:
    res_order: dict[tuple[str, str, str], int] = {}
    ca_map: dict[int, np.ndarray] = {}
    prot_pts, prot_res, lig_pts = [], [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM  "):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            rkey = (line[21:22], line[22:26], line[26:27])
            if rkey not in res_order:
                res_order[rkey] = len(res_order) + 1  # 1-based sequence_position
            ridx = res_order[rkey]
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            if line[12:16].strip() == "CA":
                ca_map[ridx] = xyz
            if el != "H":
                prot_pts.append(xyz)
                prot_res.append(ridx)
        elif line.startswith("HETATM"):
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if el != "H":
                lig_pts.append(np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64))
    P = np.asarray(prot_pts, dtype=np.float64)
    L = np.asarray(lig_pts, dtype=np.float64)
    occ = 0.0
    if len(P) and len(L):
        d2 = ((P[:, None, :] - L[None, :, :]) ** 2).sum(axis=-1)
        hits = {prot_res[i] for i in np.nonzero(d2.min(axis=1) <= 4.5 * 4.5)[0].tolist()}
        if hits:
            occ = len(hits & pkt_1b) / len(hits)
    return {"ca": ca_map, "lig": L, "occ": round(float(occ), 4)}


def contact_ca_residues(ca_map: dict[int, np.ndarray], lig: np.ndarray, cutoff: float = 8.0) -> set[int]:
    if len(lig) == 0:
        return set()
    c2 = cutoff * cutoff
    out = set()
    for ridx, pt in ca_map.items():
        if float(((lig - pt) ** 2).sum(axis=1).min()) <= c2:
            out.add(ridx)
    return out


PX_COORDS_SNIPPET = r'''
import json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np, torch
from ml_collections import ConfigDict
from rdkit import RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

OFFICIAL_PX = Path(os.environ.get("APTS_PROTENIX_ROOT", "/work3/s224177/overnight_20261217/scoring/cache/protenix"))
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)
if (OFFICIAL_PX / "feature-deps").exists():
    sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
sys.path.insert(0, str(Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2")) / "scripts"))

from configs.configs_base import configs as px_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model.protenix import Protenix, update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from mypc_gpu_oracle_worker import get_pocket_json

in_json, out_npz_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_npz_dir.mkdir(parents=True, exist_ok=True)
items = json.loads(in_json.read_text())
MODEL_NAME = "protenix_base_default_v1.0.0"
CHECKPOINT = OFFICIAL_PX / "checkpoint" / f"{MODEL_NAME}.pt"
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16
config = parse_configs({**px_base, "data": data_configs, **inference_configs, "model_name": MODEL_NAME}, fill_required_with_null=True)
config.update(ConfigDict(model_configs[MODEL_NAME]))
config.seeds = [17]; config.model.N_cycle = 4; config.sample_diffusion.N_sample = 1; config.sample_diffusion.N_step = 50
config.dtype = "bf16" if use_bf16 else "fp16"; config.use_msa = True; config.use_template = False; config.use_rna_msa = False; config.use_seeds_in_json = False
config.triangle_attention = "torch"; config.triangle_multiplicative = "torch"; config.enable_diffusion_shared_vars_cache = True; config.enable_efficient_fusion = False
model = Protenix(config)
ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model"].items()}, strict=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.eval().requires_grad_(False).to(device)
_orig = AllChem.EmbedMolecule
def _emb(m, *a, **kw):
    kw["randomSeed"] = 17 + int(bool(kw.get("useRandomCoords", False)))
    return _orig(m, *a, **kw)

by_tgt = {}
for it in items:
    by_tgt.setdefault(it["target"].lower(), []).append(it)
msa_dir = Path(os.environ.get("APTS_MSA_DIR", "/work3/s224177/stitching_mol_20261219/v2/msas"))
for tgt, sub in by_tgt.items():
    pkt = get_pocket_json(tgt)
    seq = pkt["protein_sequence"]
    pkt_1b = {int(r["sequence_position"]) for r in pkt["residues"]}
    msa_p = msa_dir / f"{tgt}.a3m"
    pchain = {"sequence": seq, "count": 1}
    if msa_p.exists() and msa_p.stat().st_size > 100:
        pchain["unpairedMsaPath"] = str(msa_p)
        config.use_msa = True
    else:
        config.use_msa = False
    entries = [{"name": it["key"], "sequences": [{"proteinChain": dict(pchain)}, {"ligand": {"ligand": it["smiles"], "count": 1}}]} for it in sub]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(entries, tf); jp = tf.name
    try:
        config.input_json_path = jp
        ds = InferenceDataset(config)
        with patch.object(AllChem, "EmbedMolecule", side_effect=_emb):
            for i, it in enumerate(sub):
                seed_everything(17, deterministic=False)
                data, _, err = ds[i]
                if err:
                    continue
                feat = to_device(data["input_feature_dict"], device)
                feat = model.relative_position_encoding.generate_relp(feat)
                feat = update_input_feature_dict(feat)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                    pred, _, _ = model.main_inference_loop(input_feature_dict=feat, label_dict=None, N_cycle=4, mode="inference", inplace_safe=True)
                fd = pred["full_data"][0]
                coords = np.squeeze(fd["atom_coordinate"].detach().float().cpu().numpy())
                a2t = np.squeeze(fd["atom_to_token_idx"].detach().cpu().numpy()).astype(int)
                is_poly = np.squeeze(fd["atom_is_polymer"].detach().cpu().numpy()).astype(bool)
                is_ca = np.squeeze(feat["token_center_atom_mask"].detach().cpu().numpy()).astype(bool) if "token_center_atom_mask" in feat else None
                # Extract per-residue protein centroid (or CA) and ligand heavy atoms
                prot_xyz, prot_tok = coords[is_poly], a2t[is_poly]
                lig_xyz = coords[~is_poly]
                # Use token center atom (CA for protein) if available, else residue mean heavy atom
                ca_ids, ca_pts = [], []
                if is_ca is not None and len(is_ca) == len(coords):
                    m_ca = is_poly & is_ca
                    for t_i, pt in zip(a2t[m_ca], coords[m_ca]):
                        ca_ids.append(int(t_i) + 1); ca_pts.append(pt)
                else:
                    for t_i in sorted(set(prot_tok.tolist())):
                        ca_ids.append(int(t_i) + 1); ca_pts.append(prot_xyz[prot_tok == t_i].mean(axis=0))
                occ = 0.0
                if len(prot_xyz) and len(lig_xyz):
                    d2 = ((prot_xyz[:, None, :] - lig_xyz[None, :, :]) ** 2).sum(axis=-1)
                    hits = set((prot_tok[d2.min(axis=1) <= 4.5 * 4.5] + 1).tolist())
                    if hits:
                        occ = len(hits & pkt_1b) / len(hits)
                np.savez(out_npz_dir / f"{it['key']}.npz", ca_ids=np.array(ca_ids, dtype=np.int32), ca_pts=np.array(ca_pts, dtype=np.float64), lig_pts=lig_xyz.astype(np.float64), occ=np.array([occ], dtype=np.float64))
                torch.cuda.empty_cache()
    finally:
        if os.path.exists(jp):
            os.remove(jp)
print("PX_COORDS_DONE", flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--msa-dir", default=os.environ.get("APTS_MSA_DIR", "/work3/s224177/stitching_mol_20261219/v2/msas"))
    ap.add_argument("--batch-size", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    rows = json.loads(Path(args.panel_json).read_text())
    if isinstance(rows, dict) and "rows" in rows:
        rows = rows["rows"]
    uniq = {}
    for r in rows:
        k = hashlib.sha256(f"{r['target'].lower()}:{r['smiles']}".encode()).hexdigest()[:14]
        uniq[k] = {"key": k, "target": r["target"].lower(), "smiles": r["smiles"]}
    items = list(uniq.values())

    work = Path(tempfile.mkdtemp(prefix="cross_pose_"))
    try:
        # 1) Fold with Boltz-2 + MSA (rec=3, steps=50, seed=42)
        bz_res = {}
        by_tgt: dict[str, list[dict]] = {}
        for it in items:
            by_tgt.setdefault(it["target"], []).append(it)
        for tgt, sub in by_tgt.items():
            pkt = get_pocket_json(tgt)
            seq = pkt["protein_sequence"]
            pkt_1b = {int(r["sequence_position"]) for r in pkt["residues"]}
            msa_p = Path(args.msa_dir) / f"{tgt}.a3m"
            msa_val = str(msa_p.resolve()) if (msa_p.exists() and msa_p.stat().st_size > 100) else "empty"
            for b0 in range(0, len(sub), args.batch_size):
                chunk = sub[b0 : b0 + args.batch_size]
                yd, od = work / f"bz_{tgt}_{b0}" / "in", work / f"bz_{tgt}_{b0}" / "out"
                yd.mkdir(parents=True, exist_ok=True)
                for it in chunk:
                    y = (
                        "version: 1\nsequences:\n"
                        f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                        f"  - ligand:\n      id: B\n      smiles: '{it['smiles']}'\n"
                    )
                    (yd / f"{it['key']}.yaml").write_text(y)
                cmd = [
                    str(BOLTZ_BIN), "predict", str(yd),
                    "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
                    "--accelerator", "gpu", "--model", "boltz2",
                    "--recycling_steps", "3", "--sampling_steps", "50",
                    "--diffusion_samples", "1", "--seed", "42",
                    "--no_kernels", "--output_format", "pdb",
                    "--preprocessing-threads", "8", "--num_workers", "2",
                ]
                subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
                proot = od / f"boltz_results_{yd.name}" / "predictions"
                for it in chunk:
                    pbp = proot / it["key"] / f"{it['key']}_model_0.pdb"
                    if pbp.exists():
                        bz_res[it["key"]] = parse_boltz_pdb(pbp, pkt_1b)

        # 2) Fold with Protenix Base + MSA in isolated Protenix subprocess (zero CUDA overlap!)
        px_py = os.environ.get("APTS_PROTENIX_PY", "/work3/s224177/overnight_20261217/scoring/envs/protenix/bin/python")
        in_p = work / "px_items.json"
        in_p.write_text(json.dumps(items))
        sn_p = work / "run_px.py"
        sn_p.write_text(PX_COORDS_SNIPPET)
        px_dir = work / "px_npz"
        proc = subprocess.run([px_py, "-u", str(sn_p), str(in_p), str(px_dir)], check=False, capture_output=True, text=True, timeout=2400)
        if proc.returncode != 0:
            raise RuntimeError(f"Protenix coords failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

        # 3) Compute exact pocket-aligned Kabsch 3D convergence
        conv = {}
        for it in items:
            k = it["key"]
            npz_p = px_dir / f"{k}.npz"
            if k not in bz_res or not npz_p.exists():
                continue
            bz = bz_res[k]
            d = np.load(npz_p)
            px_ca = {int(i): pt for i, pt in zip(d["ca_ids"], d["ca_pts"])}
            px_lig = d["lig_pts"]
            px_occ = float(d["occ"][0])
            pkt_1b = {int(r["sequence_position"]) for r in get_pocket_json(it["target"])["residues"]}
            common = sorted(set(bz["ca"]) & set(px_ca))
            p_common = [i for i in common if i in pkt_1b]
            if len(common) < 20 or len(p_common) < 5 or len(bz["lig"]) == 0 or len(px_lig) == 0:
                continue
            g_rmsd, _, _, _ = kabsch(np.array([bz["ca"][i] for i in common]), np.array([px_ca[i] for i in common]))
            p_rmsd, R, Pm, Qm = kabsch(np.array([bz["ca"][i] for i in p_common]), np.array([px_ca[i] for i in p_common]))
            bz_lig_al = (bz["lig"] - Pm) @ R.T + Qm
            pkt_lig_c = float(np.linalg.norm(bz_lig_al.mean(axis=0) - px_lig.mean(axis=0)))
            c_bz = contact_ca_residues(bz["ca"], bz["lig"], 8.0) & pkt_1b
            c_px = contact_ca_residues(px_ca, px_lig, 8.0) & pkt_1b
            jacc = len(c_bz & c_px) / max(1, len(c_bz | c_px))
            conv[k] = {
                "pose_ok": True,
                "glob_ca_A": round(g_rmsd, 2),
                "pkt_ca_A": round(p_rmsd, 2),
                "pkt_lig_cent_A": round(pkt_lig_c, 2),
                "bz_px_pkt_jacc": round(jacc, 3),
                "bz_pkt_occ": bz["occ"],
                "px_pkt_occ": round(px_occ, 4),
            }

        out_rows, summary = [], {}
        for r in rows:
            k = hashlib.sha256(f"{r['target'].lower()}:{r['smiles']}".encode()).hexdigest()[:14]
            rc = dict(r)
            rc.update(conv.get(k, {"pose_ok": False}))
            out_rows.append(rc)

        for arm in sorted({r["arm"] for r in out_rows}):
            sub = [r for r in out_rows if r["arm"] == arm and r.get("pose_ok")]
            if sub:
                summary[arm] = {
                    "target": sub[0]["target"].lower(),
                    "n": len(sub),
                    "pkt_lig_cent_A": round(statistics.mean(r["pkt_lig_cent_A"] for r in sub), 2),
                    "pkt_lig_cent_min_A": round(min(r["pkt_lig_cent_A"] for r in sub), 2),
                    "pkt_ca_A": round(statistics.mean(r["pkt_ca_A"] for r in sub), 2),
                    "glob_ca_A": round(statistics.mean(r["glob_ca_A"] for r in sub), 2),
                    "bz_px_pkt_jacc": round(statistics.mean(r["bz_px_pkt_jacc"] for r in sub), 3),
                    "bz_pkt_occ": round(statistics.mean(r["bz_pkt_occ"] for r in sub), 3),
                    "px_pkt_occ": round(statistics.mean(r["px_pkt_occ"] for r in sub), 3),
                }
        atomic_write(Path(args.output_json), {"summary": summary, "rows": out_rows, "elapsed_s": round(time.time() - t0, 1)})
        print("\n=== CROSS-MODEL 3D POSE CONVERGENCE (Boltz-2+MSA vs Protenix-Base+MSA) ===")
        for arm, s in summary.items():
            print(
                f"  {s['target'].upper():4s} {arm:50s} n={s['n']} | pktLigC={s['pkt_lig_cent_A']:5.2f}A (min {s['pkt_lig_cent_min_A']:.2f}A) | "
                f"pktCA={s['pkt_ca_A']:.2f}A | bzPxPJ={s['bz_px_pkt_jacc']:.2f} | occ={s['bz_pkt_occ']:.2f}/{s['px_pkt_occ']:.2f}"
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
