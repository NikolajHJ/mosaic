#!/usr/bin/env python3
"""Controlled Native Co-Crystal Ground-Truth Benchmark: Boltz-2 Single-Seq vs .a3m MSA.

Evaluates true experimental co-crystal ligands across all 5 benchmark targets (21ER, 2P15, 4ZZN, 36EN, 9THT)
under exact 3-seed blind folding (seeds 42, 43, 44; rec=3, steps=50, affinity_mw_correction) WITH vs WITHOUT
the target's precomputed `.a3m` MSA.

Measures:
  - `prot_ca_rmsd` : Kabsch-aligned global protein C-alpha RMSD (A) vs experimental crystal PDB
  - `pkt_ca_rmsd`  : Kabsch-aligned pocket-residue C-alpha RMSD (A) vs experimental crystal PDB
  - `lig_cen_err`  : Ligand heavy-atom centroid distance (A) after aligning pocket C-alpha to crystal
  - `pkt_jacc_exp` : 3D pocket-contact Jaccard (<= 4.0 A) vs experimental crystal PDB+SDF
  - `ipsae`, `iptm`, `aff_prob`, `aff_val`, `geom_pass`, and wall-clock `sec_per_fold`
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
from mypc_heldout_boltz42_audit import (
    BOLTZ_BIN,
    compute_ipsae_from_pae,
    exp_crystal_contacts,
    get_fixture_dir,
    parse_pdb_contacts,
)
from mypc_gpu_oracle_worker import (
    BOLTZ_CACHE,
    ROOT,
    atomic_write,
    check_boltz2_pdb_geometry_clash,
    get_pocket_json,
)


def parse_pdb_ca_and_lig(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered protein C-alpha coordinates [N_res, 3] and ligand heavy-atom coords [N_lig, 3]."""
    ca_coords = []
    seen_res = set()
    lig_coords = []
    for line in pdb_path.read_text().splitlines():
        rec = line[:6].strip()
        if rec == "ATOM":
            aname = line[12:16].strip()
            if aname == "CA":
                key = (line[21].strip(), line[22:26].strip(), line[26].strip())
                if key not in seen_res:
                    seen_res.add(key)
                    ca_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elif rec == "HETATM":
            resn = line[17:20].strip()
            el = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if resn in ("HOH", "WAT", "DOD") or el == "H":
                continue
            lig_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(ca_coords, dtype=np.float64), np.asarray(lig_coords, dtype=np.float64)


def parse_sdf_heavy_coords(sdf_path: Path) -> tuple[str, np.ndarray]:
    mol = next((m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=True) if m is not None), None)
    assert mol is not None, f"Failed to read {sdf_path}"
    smi = Chem.MolToSmiles(mol)
    conf = mol.GetConformer()
    pts = np.asarray(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    return smi, pts


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Align P onto Q (both [N, 3]); return (R, t, rmsd) with P @ R + t ~ Q."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    Pc, Qc = P - cp, Q - cq
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ S @ Vt
    t = cq - cp @ R
    diff = (P @ R + t) - Q
    rmsd = float(np.sqrt((diff * diff).sum(axis=1).mean()))
    return R, t, rmsd


def structural_metrics(pred_pdb: Path, exp_ca: np.ndarray, exp_lig: np.ndarray, pkt_idx0: list[int]) -> dict:
    pred_ca, pred_lig = parse_pdb_ca_and_lig(pred_pdb)
    out = {"prot_ca_rmsd": None, "pkt_ca_rmsd": None, "lig_cen_err": None}
    if len(pred_ca) == len(exp_ca) and len(pred_ca) > 0:
        _, _, prot_rmsd = kabsch_align(pred_ca, exp_ca)
        out["prot_ca_rmsd"] = round(prot_rmsd, 3)
        valid_p = [i for i in pkt_idx0 if 0 <= i < len(exp_ca)]
        if len(valid_p) >= 4:
            R, t, pkt_rmsd = kabsch_align(pred_ca[valid_p], exp_ca[valid_p])
            out["pkt_ca_rmsd"] = round(pkt_rmsd, 3)
            if len(pred_lig) > 0 and len(exp_lig) > 0:
                pred_lig_al = pred_lig @ R + t
                cen_err = float(np.linalg.norm(pred_lig_al.mean(axis=0) - exp_lig.mean(axis=0)))
                out["lig_cen_err"] = round(cen_err, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["21er", "2p15", "4zzn", "36en", "9tht"])
    ap.add_argument("--msa-dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    msa_dir = Path(args.msa_dir)
    work_root = ROOT / f"work/msa_cryst_{os.getpid()}"
    work_root.mkdir(parents=True, exist_ok=True)

    results = {"targets": {}, "elapsed_s": 0.0}
    try:
        for tgt in args.targets:
            tgt = tgt.lower()
            fdir = get_fixture_dir(tgt)
            pj = get_pocket_json(tgt)
            seq = pj["protein_sequence"]
            if "residues" in pj and isinstance(pj["residues"], list):
                pkt_idx0 = sorted({int(r["sequence_position"]) - 1 for r in pj["residues"]})
            else:
                pkt_idx0 = sorted({int(x) - 1 for x in (pj.get("pocket_residue_positions") or pj.get("pocket_positions") or [])})
            exp_c = exp_crystal_contacts(tgt, cutoff=4.0)
            exp_ca, _ = parse_pdb_ca_and_lig(fdir / "protein.pdb")
            ref_smi, exp_lig = parse_sdf_heavy_coords(fdir / "reference.sdf")
            msa_p = (msa_dir / f"{tgt}.a3m").resolve()
            assert msa_p.exists(), f"Missing MSA {msa_p}"

            results["targets"][tgt] = {"ref_smiles": ref_smi, "seq_len": len(seq), "modes": {}}
            for mode, msa_val in (("nomsa", "empty"), ("msa", str(msa_p))):
                per_seed = {}
                for seed in args.seeds:
                    bdir = work_root / f"{tgt}_{mode}_s{seed}"
                    yd, od = bdir / "in", bdir / "out"
                    yd.mkdir(parents=True, exist_ok=True)
                    cid = f"cr_{tgt}_{mode}_{seed}"
                    y = (
                        "version: 1\nsequences:\n"
                        f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                        f"  - ligand:\n      id: B\n      smiles: '{ref_smi}'\n"
                        "properties:\n  - affinity:\n      binder: B\n"
                    )
                    (yd / f"{cid}.yaml").write_text(y)
                    ft0 = time.time()
                    cmd = [
                        str(BOLTZ_BIN), "predict", str(yd),
                        "--out_dir", str(od), "--cache", str(BOLTZ_CACHE),
                        "--accelerator", "gpu", "--model", "boltz2",
                        "--recycling_steps", "3", "--sampling_steps", "50",
                        "--diffusion_samples", "1", "--sampling_steps_affinity", "50",
                        "--diffusion_samples_affinity", "1", "--affinity_mw_correction",
                        "--seed", str(seed), "--no_kernels", "--output_format", "pdb",
                        "--preprocessing-threads", "4", "--num_workers", "2", "--write_full_pae",
                    ]
                    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
                    dt = round(time.time() - ft0, 2)
                    cdir = od / f"boltz_results_{yd.name}" / "predictions" / cid
                    cfp, afp, pap, pbp = (
                        cdir / f"confidence_{cid}_model_0.json",
                        cdir / f"affinity_{cid}.json",
                        cdir / f"pae_{cid}_model_0.npz",
                        cdir / f"{cid}_model_0.pdb",
                    )
                    if cfp.exists() and afp.exists() and pap.exists() and pbp.exists():
                        cf, af = json.loads(cfp.read_text()), json.loads(afp.read_text())
                        gchk = check_boltz2_pdb_geometry_clash(pbp, ref_smi)
                        c_res, _ = parse_pdb_contacts(pbp)
                        pj_val = round(len(c_res & exp_c) / max(len(c_res | exp_c), 1), 4)
                        sm = structural_metrics(pbp, exp_ca, exp_lig, pkt_idx0)
                        per_seed[str(seed)] = {
                            "ok": True,
                            "sec": dt,
                            "ipsae": compute_ipsae_from_pae(pap, len(seq)),
                            "iptm": round(float(cf.get("iptm", 0.0)), 4),
                            "aff_prob": round(float(af.get("affinity_probability_binary", 0.0)), 4),
                            "aff_val": round(float(af.get("affinity_pred_value", 0.0)), 4),
                            "geom_pass": bool(gchk.get("geom_clash_pass", False)),
                            "pkt_jacc_exp": pj_val,
                            **sm,
                        }
                    else:
                        per_seed[str(seed)] = {"ok": False, "sec": dt, "rc": proc.returncode, "err": proc.stderr[-300:]}
                    shutil.rmtree(bdir, ignore_errors=True)

                oks = [v for v in per_seed.values() if v.get("ok")]
                agg = {"n_ok": len(oks), "per_seed": per_seed}
                if oks:
                    for k in ("ipsae", "iptm", "aff_prob", "aff_val", "pkt_jacc_exp", "prot_ca_rmsd", "pkt_ca_rmsd", "lig_cen_err", "sec"):
                        vals = [v[k] for v in oks if v.get(k) is not None]
                        if vals:
                            agg[f"{k}_mean"] = round(statistics.mean(vals), 4)
                    agg["geom_pass_pct"] = round(100.0 * sum(1 for v in oks if v["geom_pass"]) / len(oks), 1)
                results["targets"][tgt]["modes"][mode] = agg
                print(
                    f"[{tgt.upper():4s} {mode:5s}] ipSAE={agg.get('ipsae_mean',0):.3f} PJ={agg.get('pkt_jacc_exp_mean',0):.3f} "
                    f"ProtRMSD={agg.get('prot_ca_rmsd_mean',-1):.2f}A PktRMSD={agg.get('pkt_ca_rmsd_mean',-1):.2f}A "
                    f"LigCen={agg.get('lig_cen_err_mean',-1):.2f}A AffP={agg.get('aff_prob_mean',0):.3f} AffV={agg.get('aff_val_mean',0):+.2f} "
                    f"3D={agg.get('geom_pass_pct',0):.0f}% ({agg.get('sec_mean',0):.1f}s)",
                    flush=True,
                )
            results["elapsed_s"] = round(time.time() - t0, 1)
            atomic_write(out_p, results)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    print(f"\nALL_MSA_CRYSTAL_BENCH_DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
