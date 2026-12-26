#!/usr/bin/env python3
"""Wave 3 — Zero-Boltz-2 Wide-Anchor Active Stitching Driven Strictly by Protenix Base v1.0.0.

Symmetric unseen cross-oracle test on post-cutoff `21ER` (or any target):
  - Anchor trunks: `wide_trunks_<target>_protenix_base.pt` (full per-residue Protenix Base
    v1.0.0 N_cycle=1 pairformer trunks; ZERO Boltz-2!).
  - Active folding oracle: MSA-equipped Full-3D Diffusion Protenix Base v1.0.0 (`N_cycle=2,
    N_step=25` via isolated subprocess `/opt/venv-protenix/bin/python`), optimizing strictly
    Protenix + medchem objective:
      J_px = 4.0 * px3d_ipsae + 1.5 * px3d_lig_plddt + 1.5 * QED - 0.5 * max(0, SA - 3.5) - 3.0 * has_clash
  - Surrogate & Bridge: Exact `v2_wide_bridges.py` converged operators (`PlainRidge`, `CovMatch_BW_wsrc`,
    `Fine_Alone`, `CCA_Factor1`, `GREL_Mean`) + `ellipsoid_multi` COATI-Ellipsoid GP ascent + 50k
    unpaired COATI covariance!
  - Downstream Blind Validation: Outputs standard panel JSON graded completely blindly on
    UNSEEN 3-Seed Blind HF Boltz-2 + UNSEEN 2-Seed GNINA!
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

from v2_wide_bridges import (
    compute_anchor_svd,
    fit_bridge,
    fit_pocket_feature_transform,
)
from v2_iter11_wide_anchor_active import (
    SimpleRBFGP,
    build_cats,
    coati_encode,
    decode_clean_pool,
    is_clean_drug,
    load_coati,
    optimize_gp_starts,
    select_anchor_positions,
)


def select_diverse_top5(designed: list[dict], tanimoto_cap: float = 0.70) -> list[dict]:
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ranked = sorted(designed, key=lambda r: float(r.get("J", -99.0)), reverse=True)
    picked, fps = [], []
    for r in ranked:
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        fp = mfg.GetFingerprint(mol)
        if any(DataStructs.TanimotoSimilarity(fp, pf) > tanimoto_cap for pf in fps):
            continue
        picked.append(r)
        fps.append(fp)
        if len(picked) >= 5:
            break
    if len(picked) < 5:
        seen = {r["smiles"] for r in picked}
        for r in ranked:
            if r["smiles"] not in seen:
                picked.append(r)
                seen.add(r["smiles"])
                if len(picked) >= 5:
                    break
    return picked
from mypc_gpu_oracle_worker import atomic_write, get_pocket_json

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
PROTENIX_PY = Path(os.environ.get("APTS_PROTENIX_PY", "/opt/venv-protenix/bin/python"))
MSA_DIR = Path(os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))


def px_objective(ipsae: float, lig_plddt: float, qed: float, sa: float, has_clash: int) -> float:
    return float(
        4.0 * ipsae
        + 1.5 * lig_plddt
        + 1.5 * qed
        - 0.5 * max(0.0, sa - 3.5)
        - 3.0 * float(has_clash)
    )


def extract_px_trunks_subprocess(target: str, smis: list[str], cache_pt: Path, work_dir: Path, n_cycle: int = 1, layers: list[int] | None = None) -> dict:
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False) if cache_pt.exists() else {}
    todo = [s for s in smis if s not in cache or (layers and "layers" not in cache[s])]
    if todo:
        req_p = work_dir / f"pxtrk_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        req_p.write_text(json.dumps(todo))
        cmd = [
            str(PROTENIX_PY), "-u", str(HERE / "v2_extract_wide_protenix_trunks.py"),
            "--mode", "single-cache", "--target", target, "--n-cycle", str(n_cycle),
            "--msa-dir", str(MSA_DIR), "--smiles-in", str(req_p), "--cache-pt", str(cache_pt),
        ]
        if layers:
            cmd.extend(["--layers", *[str(int(x)) for x in layers]])
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1200)
        req_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Protenix trunk helper failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")
        cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return cache


def fold_batch_protenix_3d(
    target: str,
    smis: list[str],
    fold_cache_path: Path,
    fold_cache: dict,
    work_dir: Path,
    n_cycle: int = 2,
    n_step: int = 25,
    seed: int = 17,
    require_pkt_occ: bool = False,
    px_worker=None,
    msa_dir: str = "",
) -> list[dict]:
    todo = [
        s for s in smis
        if s not in fold_cache
        or (require_pkt_occ and fold_cache[s].get("ok") and ("px3d_pkt_occ" not in fold_cache[s] or "px3d_pkt_ipsae" not in fold_cache[s]))
    ]
    if todo:
        if px_worker is not None:
            resp = px_worker.call({
                "cmd": "fold",
                "target": target,
                "smiles": todo,
                "n_cycle": int(n_cycle),
                "n_step": int(n_step),
                "seed": int(seed),
                "msa_dir": str(msa_dir or MSA_DIR),
            }, timeout=1800.0)
            pcat, bcat = build_cats()
            for s, r in resp.get("rows", {}).items():
                info = is_clean_drug(s, set(), pcat, bcat) or {"qed": 0.5, "sa": 3.5, "mw": 350.0}
                ok = bool(r.get("px3d_ok", False))
                ips = float(r.get("px3d_ipsae", 0.0) or 0.0)
                plddt = float(r.get("px3d_lig_plddt", 0.0) or 0.0)
                clash = int(r.get("px3d_has_clash", 1) or 0)
                fold_cache[s] = {
                    "smiles": s,
                    "ok": ok,
                    "px3d_ipsae": ips,
                    "px3d_pkt_ipsae": float(r.get("px3d_pkt_ipsae", ips) or 0.0),
                    "px3d_pkt_occ": float(r.get("px3d_pkt_occ", 1.0) if r.get("px3d_pkt_occ") is not None else 1.0),
                    "px3d_lig_plddt": plddt,
                    "px3d_has_clash": clash,
                    "px3d_iptm": float(r.get("px3d_iptm", 0.0) or 0.0),
                    "qed": float(info["qed"]),
                    "sa": float(info["sa"]),
                    "mw": float(info["mw"]),
                }
            atomic_write(fold_cache_path, fold_cache)
            return [fold_cache[s] for s in smis if s in fold_cache]
        tmp_panel = work_dir / f"pxfold_in_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        tmp_out = work_dir / f"pxfold_out_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        panel = [{"target": target.upper(), "arm": "active", "smiles": s} for s in todo]
        tmp_panel.write_text(json.dumps(panel))
        cmd = [
            str(PROTENIX_PY), "-u", str(HERE / "mypc_protenix_full3d_audit.py"),
            "--panel-json", str(tmp_panel), "--output-json", str(tmp_out),
            "--n-cycle", str(n_cycle), "--n-step", str(n_step),
            "--seed", str(seed),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
        tmp_panel.unlink(missing_ok=True)
        if proc.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"Protenix active fold failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")
        res = json.loads(tmp_out.read_text())
        tmp_out.unlink(missing_ok=True)
        pcat, bcat = build_cats()
        for r in res.get("rows", []):
            s = r["smiles"]
            info = is_clean_drug(s, set(), pcat, bcat) or {"qed": 0.5, "sa": 3.5, "mw": 350.0}
            ok = bool(r.get("px3d_ok", False))
            ips = float(r.get("px3d_ipsae", 0.0) or 0.0)
            plddt = float(r.get("px3d_lig_plddt", 0.0) or 0.0)
            clash = int(r.get("px3d_has_clash", 1) or 0)
            fold_cache[s] = {
                "smiles": s,
                "ok": ok,
                "px3d_ipsae": ips,
                "px3d_pkt_ipsae": float(r.get("px3d_pkt_ipsae", ips) or 0.0),
                "px3d_pkt_occ": float(r.get("px3d_pkt_occ", 1.0) if r.get("px3d_pkt_occ") is not None else 1.0),
                "px3d_lig_plddt": plddt,
                "px3d_has_clash": clash,
                "px3d_iptm": float(r.get("px3d_iptm", 0.0) or 0.0),
                "qed": float(info["qed"]),
                "sa": float(info["sa"]),
                "mw": float(info["mw"]),
            }
        atomic_write(fold_cache_path, fold_cache)
    return [fold_cache[s] for s in smis if s in fold_cache]


def run_arm(
    arm_cfg: dict,
    target: str,
    bank: dict,
    trunks: dict,
    cold_rows: list[dict],
    enc,
    tok,
    embed_fn,
    trunk_cache_pt: Path,
    fold_cache_path: Path,
    fold_cache: dict,
    work_dir: Path,
    out_dir: Path,
    rounds: int = 3,
    per_round: int = 10,
) -> dict:
    t0 = time.time()
    arm_label = arm_cfg["arm_name"]
    n_a = int(arm_cfg["n_anchors"])
    dim_mode = str(arm_cfg["dim_mode"])
    op_name = str(arm_cfg["operator"])
    anchor_mode = str(arm_cfg.get("anchor_mode", "direct_global"))
    step_mode = str(arm_cfg.get("step_mode", "soft_native"))
    gp_opt = str(arm_cfg.get("gp_opt", "ellipsoid_multi"))
    diverse_starts = bool(arm_cfg.get("diverse_starts", True))
    max_radius = float(arm_cfg.get("max_radius", 1.8))

    Z_50k = bank["Z_50k"].float()
    mu_coati = bank["mu_coati"].double()
    Sigma_coati = bank["Sigma_coati"].double()
    bank_idx = trunks["bank_indices"]
    excl_base = set(trunks["smiles"])
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    pos = select_anchor_positions(trunks, "rand", n_a)
    bidx = [bank_idx[p] for p in pos]
    tfm = fit_pocket_feature_transform(
        trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos],
        dim_mode=dim_mode, device=torch.device("cpu"),
    )
    U_tr = tfm.transform_blocks(trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos])
    Y_tr = Z_50k[bidx]
    svd = compute_anchor_svd(U_tr)
    Z_grel = Z_50k[: min(25000, len(Z_50k))] if op_name.startswith("GREL_") else None
    bridge = fit_bridge(
        op_name, U_tr, Y_tr, svd=svd,
        mu_coati=mu_coati, Sigma_coati=Sigma_coati, Z_bank=Z_grel,
    )

    ellipsoid_base = None
    if gp_opt == "ellipsoid_multi" and bridge.state.get("kind") == "linear":
        ec_m, Vc_m = torch.linalg.eigh(0.5 * (Sigma_coati + Sigma_coati.T))
        ec_m = ec_m.clamp_min(1e-6)
        W_mah = ((Vc_m * (ec_m + 1e-2 * ec_m.mean()).rsqrt()[None, :]) @ Vc_m.T).float()
        mu_cf = mu_coati.float().reshape(1, -1)
        R_mah = float(torch.quantile(((Z_50k[:5000] - mu_cf) @ W_mah).norm(dim=1), 0.90))
        ellipsoid_base = {
            "W": bridge.state["W"].float(),
            "mx": bridge.state["mx"].float(),
            "my": bridge.state["my"].float(),
            "W_mah": W_mah,
            "mu_cf": mu_cf,
            "R_mah": R_mah,
            "r_z": float(arm_cfg.get("r_z", 3.5)),
        }

    folded = []
    for r in cold_rows:
        rc = dict(r)
        rc["J"] = px_objective(rc["px3d_ipsae"], rc["px3d_lig_plddt"], rc["qed"], rc["sa"], rc["px3d_has_clash"])
        rc["round"] = 0
        folded.append(rc)

    tcache = extract_px_trunks_subprocess(target, [r["smiles"] for r in folded], trunk_cache_pt, work_dir, n_cycle=1)
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])
    n_lo, n_hi, z_std = float(bank["norm_stats"]["p05"]), float(bank["norm_stats"]["p95"]), float(bank["norm_stats"]["z_std"])
    excl_arm = set(excl_base) | {r["smiles"] for r in folded}
    round_logs = []

    for rd in range(1, rounds + 1):
        valid_f = [r for r in folded if r["smiles"] in tcache]
        Z_f, ok_z = coati_encode(enc, tok, embed_fn, [r["smiles"] for r in valid_f], device="cpu")
        valid_f = [valid_f[i] for i in ok_z]
        U_f = torch.cat([tfm.transform_raw_dict(tcache[r["smiles"]]) for r in valid_f], dim=0)
        y_f = torch.tensor([r["J"] for r in valid_f], dtype=torch.float32)

        gamma_z = 0.65
        z_rms = max(float((Z_f - Z_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        u_rms = max(float((U_f - U_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        H_f = torch.cat([U_f / u_rms, (Z_f / z_rms) * gamma_z], dim=1)
        gp_H = SimpleRBFGP(H_f, y_f)

        order = torch.argsort(y_f, descending=True).tolist()
        if diverse_starts:
            anc_idx, anc_fps = [], []
            for ii in order:
                m_i = Chem.MolFromSmiles(valid_f[ii]["smiles"])
                fp_i = mfg.GetFingerprint(m_i) if m_i is not None else None
                if fp_i is not None and any(DataStructs.TanimotoSimilarity(fp_i, pf) > 0.65 for pf in anc_fps):
                    continue
                anc_idx.append(ii)
                if fp_i is not None:
                    anc_fps.append(fp_i)
                if len(anc_idx) >= 8:
                    break
            for ii in order:
                if len(anc_idx) >= min(8, len(order)):
                    break
                if ii not in anc_idx:
                    anc_idx.append(ii)
        else:
            anc_idx = order[: min(8, len(order))]

        H_anc, U_anc, Z_anc = H_f[anc_idx], U_f[anc_idx], Z_f[anc_idx]
        d_u_gp = U_f.shape[1]
        ectx = ({**ellipsoid_base, "u_rms": u_rms} if ellipsoid_base is not None else None)
        H_opt = optimize_gp_starts(
            gp_H, H_anc, steps=80, lr=0.06, kappa=0.35, max_radius=max_radius,
            opt_mode=gp_opt, d_u=d_u_gp, ellipsoid_ctx=ectx,
        )
        n_rep = max(1, H_opt.shape[0] // H_anc.shape[0])
        H_anc_r, U_anc_r, Z_anc_r = H_anc.repeat(n_rep, 1), U_anc.repeat(n_rep, 1), Z_anc.repeat(n_rep, 1)
        U_opt = H_opt[:, :d_u_gp] * u_rms
        dZ_chem_raw = (H_opt[:, d_u_gp:] - H_anc_r[:, d_u_gp:]) * (z_rms / gamma_z)

        if anchor_mode == "direct_global":
            Z_glob = bridge(U_opt).float()
            Z_props = torch.cat([Z_glob, Z_glob + 0.25 * dZ_chem_raw, Z_glob + 0.50 * dZ_chem_raw], dim=0)
        elif anchor_mode == "grel_bank":
            Z_g = bridge(U_opt).float()
            Z_props = torch.cat([Z_g, Z_g + 0.20 * z_step_scale * F.normalize(dZ_chem_raw, dim=1)], dim=0)
        else:
            dZ_fold_raw = (bridge(U_opt) - bridge(U_anc_r)).float()
            dZ_step = F.normalize(F.normalize(dZ_fold_raw, dim=1) + 0.50 * F.normalize(dZ_chem_raw, dim=1), dim=1)
            Z_props = torch.cat([Z_anc_r + (a * z_step_scale) * dZ_step for a in (0.45, 0.85, 1.30)], dim=0)

        clamp_dec = "soft" if step_mode == "soft_native" else True
        cands = decode_clean_pool(
            enc, tok, Z_props, n_lo, n_hi, z_std, excl_arm, pcat, bcat, mfg,
            device="cpu", target_n=40, seed=1000 * rd + abs(hash(arm_label)) % 997,
            clamp_norms=clamp_dec,
        )
        if not cands:
            print(f"[{target.upper()} {arm_label} R{rd}] WARNING: 0 clean decodes!", flush=True)
            continue

        tcache = extract_px_trunks_subprocess(target, [c["smiles"] for c in cands], trunk_cache_pt, work_dir, n_cycle=1)
        c_ok = [c for c in cands if c["smiles"] in tcache]
        Z_c, ok_zc = coati_encode(enc, tok, embed_fn, [c["smiles"] for c in c_ok], device="cpu")
        c_ok = [c_ok[i] for i in ok_zc]
        U_c = torch.cat([tfm.transform_raw_dict(tcache[c["smiles"]]) for c in c_ok], dim=0)
        H_c = torch.cat([U_c / u_rms, (Z_c / z_rms) * gamma_z], dim=1)
        mu_c, sd_c = gp_H.predict(H_c)
        acq = (mu_c + 0.25 * sd_c).numpy()

        ord_c = np.argsort(-acq)
        chosen, ch_fps = [], []
        for idx in ord_c:
            c = c_ok[int(idx)]
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.80 for pf in ch_fps):
                continue
            chosen.append(c["smiles"])
            ch_fps.append(fp)
            if len(chosen) >= per_round:
                break

        new_rows = fold_batch_protenix_3d(target, chosen, fold_cache_path, fold_cache, work_dir, n_cycle=2, n_step=25, seed=17 + rd)
        rd_ips, rd_pl, rd_cl, rd_J = [], [], [], []
        for r in new_rows:
            excl_arm.add(r["smiles"])
            if not r.get("ok"):
                continue
            rc = dict(r)
            rc["J"] = px_objective(rc["px3d_ipsae"], rc["px3d_lig_plddt"], rc["qed"], rc["sa"], rc["px3d_has_clash"])
            rc["round"] = rd
            folded.append(rc)
            rd_ips.append(rc["px3d_ipsae"])
            rd_pl.append(rc["px3d_lig_plddt"])
            rd_cl.append(1.0 - float(rc["px3d_has_clash"]))
            rd_J.append(rc["J"])

        rlog = {
            "round": rd, "gpH_loo_r": round(gp_H.loo_r, 3), "n_dec": len(c_ok), "n_ok": len(rd_J),
            "mean_J": round(float(np.mean(rd_J)), 3) if rd_J else -9.0,
            "best_J": round(float(np.max(rd_J)), 3) if rd_J else -9.0,
            "mean_px_ipsae": round(float(np.mean(rd_ips)), 3) if rd_ips else 0.0,
            "mean_px_plddt": round(float(np.mean(rd_pl)), 3) if rd_pl else 0.0,
            "clash_free_pct": round(100.0 * float(np.mean(rd_cl)), 1) if rd_cl else 0.0,
        }
        round_logs.append(rlog)
        print(
            f"[PX-ACTIVE {target.upper()} {arm_label} R{rd}] gpH={rlog['gpH_loo_r']:+.2f} dec={len(c_ok):2d} | "
            f"J={rlog['mean_J']:+.3f} (best {rlog['best_J']:+.3f}) px_ipSAE={rlog['mean_px_ipsae']:.3f} "
            f"pLDDT={rlog['mean_px_plddt']:.3f} CF={rlog['clash_free_pct']:.0f}%",
            flush=True,
        )

    designed = [r for r in folded if r["round"] > 0]
    top5 = select_diverse_top5(designed, tanimoto_cap=0.70)
    top5_stats = {
        "mean_J": round(float(np.mean([r["J"] for r in top5])), 3) if top5 else -9.0,
        "mean_px_ipsae": round(float(np.mean([r["px3d_ipsae"] for r in top5])), 3) if top5 else 0.0,
        "mean_px_plddt": round(float(np.mean([r["px3d_lig_plddt"] for r in top5])), 3) if top5 else 0.0,
        "mean_qed": round(float(np.mean([r["qed"] for r in top5])), 3) if top5 else 0.0,
        "mean_sa": round(float(np.mean([r["sa"] for r in top5])), 2) if top5 else 0.0,
        "cf_pct": round(100.0 * float(np.mean([1.0 - float(r["px3d_has_clash"]) for r in top5])), 1) if top5 else 0.0,
    }
    print(f"=== PX-ACTIVE {target.upper()} {arm_label} DONE in {time.time()-t0:.1f}s | top5={top5_stats} ===", flush=True)
    return {
        "arm": arm_label, "config": arm_cfg, "bridge_meta": bridge.meta,
        "rounds": round_logs, "top5_stats": top5_stats, "top5": top5,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-pt", required=True)
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--cold-seeds-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="px_wide")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / f"work_{args.tag}"
    work_dir.mkdir(parents=True, exist_ok=True)

    bank = torch.load(args.bank_pt, map_location="cpu", weights_only=False)
    trunks = torch.load(args.trunks_pt, map_location="cpu", weights_only=False)
    arms = json.loads(Path(args.arms_json).read_text())

    # Fold shared 30 cold-start seeds strictly with Protenix Base (ZERO Boltz-2!)
    cold_smis_raw = json.loads(Path(args.cold_seeds_json).read_text())
    cold_smis = [r["smiles"] if isinstance(r, dict) else str(r) for r in cold_smis_raw]
    fold_cache_path = out_dir / f"px_fold_cache_{args.target.lower()}.json"
    fold_cache = json.loads(fold_cache_path.read_text()) if fold_cache_path.exists() else {}
    print(f"[PX-ACTIVE] Folding {len(cold_smis)} shared cold seeds with Protenix Base (cached={len(fold_cache)})", flush=True)
    cold_rows = [r for r in fold_batch_protenix_3d(args.target, cold_smis, fold_cache_path, fold_cache, work_dir, n_cycle=2, n_step=25, seed=17) if r.get("ok")]
    print(f"[PX-ACTIVE] Ready: {len(cold_rows)} valid cold seeds | running {len(arms)} arms", flush=True)

    enc, tok, embed_fn = load_coati(device="cpu")
    trunk_cache_pt = out_dir / f"px_trunk_cache_{args.target.lower()}.pt"
    summary_p = out_dir / f"iter15_summary_{args.tag}.json"
    panel_p = out_dir / f"iter15_panel_{args.tag}.json"

    results = json.loads(summary_p.read_text()) if summary_p.exists() else {}
    for arm_cfg in arms:
        an = arm_cfg["arm_name"]
        if an in results and len(results[an].get("top5", [])) >= 5:
            print(f"[PX-ACTIVE] Skip already-completed arm: {an}", flush=True)
            continue
        results[an] = run_arm(
            arm_cfg, args.target, bank, trunks, cold_rows, enc, tok, embed_fn,
            trunk_cache_pt, fold_cache_path, fold_cache, work_dir, out_dir,
            rounds=args.rounds, per_round=args.per_round,
        )
        atomic_write(summary_p, results)
        panel = []
        for k, res in results.items():
            for rank, row in enumerate(res.get("top5", []), 1):
                panel.append({
                    "target": args.target.upper(), "arm": k, "rank": rank,
                    "smiles": row["smiles"], "J_px": row["J"],
                    "active_px_ipsae": row["px3d_ipsae"], "active_px_plddt": row["px3d_lig_plddt"],
                    "qed": row["qed"], "sa": row["sa"], "mw": row["mw"],
                })
        atomic_write(panel_p, panel)
    print(f"PX_WIDE_ACTIVE_ALL_DONE -> {panel_p}", flush=True)


if __name__ == "__main__":
    main()
