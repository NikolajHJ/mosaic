#!/usr/bin/env python3
"""Iteration 30B — Symmetric Reverse Cross-Oracle Active Stitching (ZERO Boltz-2 Anywhere!).

Runs our exact unified StitchV3 pipeline (`UnifiedStitchModel` KneeCCA + `FullSoftDiv_h0.3` /
`LocDel_MagPres` + 50k unpaired COATI bank) purely on `Protenix Base v1.0.0` (MSA-equipped)
trunks and `Protenix Base v1.0.0` active 3D folding, with ZERO Boltz-2 in training, trunk
extraction, or active scoring.

Outputs standard panel JSON graded blindly on UNSEEN 3-Seed Blind MSA Boltz-2 + UNSEEN 2-Seed GNINA!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

from v2_iter11_wide_anchor_active import (
    SimpleRBFGP,
    build_cats,
    coati_decode_batch,
    coati_encode,
    is_clean_drug,
    load_coati,
    optimize_gp_starts,
)
from v2_iter15_protenix_wide_active import (
    extract_px_trunks_subprocess,
    fold_batch_protenix_3d,
    px_objective,
    select_diverse_top5,
)
from v2_iter17_v3_active import (
    UnifiedStitchModel,
    extract_ml3_single_views,
    extract_single_dict_views,
)
from mypc_gpu_oracle_worker import atomic_write

RDLogger.DisableLog("rdApp.*")


def run_arm_px_v3(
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
    prefit_p = out_dir / f"prefit_{arm_label}.pt"
    if prefit_p.exists():
        print(f"\n>>> [PX-V3] LOADING GPU-prefitted arm={arm_label} from {prefit_p.name}", flush=True)
        model = torch.load(prefit_p, map_location="cpu", weights_only=False)
    else:
        print(f"\n>>> [PX-V3] FITTING arm={arm_label} on CPU ...", flush=True)
        model = UnifiedStitchModel(arm_cfg, trunks, bank, fit_device=torch.device("cpu"))
    print(f"    ready in {time.time()-t0:.2f}s | meta={model.meta}", flush=True)

    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n_lo = float(bank["norm_stats"]["p05"])
    n_hi = float(bank["norm_stats"]["p95"])
    z_std = float(bank["norm_stats"]["z_std"])
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])
    gp_opt = str(arm_cfg.get("gp_opt", "multi_start"))
    max_radius = float(arm_cfg.get("max_radius", 1.8))
    use_pkt_ipsae = bool(arm_cfg.get("use_pkt_ipsae", False))
    use_pkt_occ = bool(arm_cfg.get("use_pkt_occ", False))
    medchem_mode = str(arm_cfg.get("medchem_mode", "standard"))
    cov_noise = bool(arm_cfg.get("cov_noise", False))
    cov_noise_L = None
    if cov_noise:
        Sc_d = bank["Sigma_coati"].double()
        ec_n, Vc_n = torch.linalg.eigh(0.5 * (Sc_d + Sc_d.T))
        ec_n = ec_n.clamp_min(0.0)
        tr_sc = math.sqrt(float(Sc_d.shape[0])) * z_std / math.sqrt(max(float(ec_n.sum().item()), 1e-12))
        cov_noise_L = ((Vc_n * ec_n.sqrt()[None, :]) @ Vc_n.T * tr_sc).float()
    view_mode = str(arm_cfg.get("view_mode", "single"))
    px_layers = [int(x) for x in arm_cfg.get("layers", [15, 31, 47])] if view_mode == "multilayer" else None
    tcache_pt = trunk_cache_pt.with_name(trunk_cache_pt.stem + "_ml3.pt") if px_layers else trunk_cache_pt

    def _px_J(rc: dict) -> float:
        ips_obj = float(rc.get("px3d_pkt_ipsae", rc["px3d_ipsae"])) if use_pkt_ipsae else float(rc["px3d_ipsae"])
        j_v = px_objective(ips_obj, rc["px3d_lig_plddt"], rc["qed"], rc["sa"], rc["px3d_has_clash"])
        if use_pkt_occ:
            occ = float(rc.get("px3d_pkt_occ", 0.0))
            j_v += 1.50 * math.log(max(0.05, min(1.0, occ / 0.50)))
        return float(j_v)

    folded = []
    for r in cold_rows:
        rc = dict(r)
        rc["J"] = _px_J(rc)
        rc["round"] = 0
        folded.append(rc)

    tcache = extract_px_trunks_subprocess(target, [r["smiles"] for r in folded], tcache_pt, work_dir, n_cycle=1, layers=px_layers)
    excl_arm = set(trunks["smiles"]) | {r["smiles"] for r in folded}
    round_logs = []

    def _rows_to_u(smis: list[str], tc: dict):
        us, ok_i = [], []
        for i, s in enumerate(smis):
            if s not in tc:
                continue
            vs = extract_ml3_single_views(tc[s], px_layers) if px_layers else extract_single_dict_views(tc[s], include_c_mean=True)
            us.append(model.views_to_u(vs))
            ok_i.append(i)
        return (torch.cat(us, dim=0) if us else torch.zeros((0, 1))), ok_i

    for rd in range(1, rounds + 1):
        f_smis = [r["smiles"] for r in folded]
        U_f, ok_u = _rows_to_u(f_smis, tcache)
        valid_f = [folded[i] for i in ok_u]
        Z_f, ok_z = coati_encode(enc, tok, embed_fn, [r["smiles"] for r in valid_f], device="cpu")
        valid_f = [valid_f[i] for i in ok_z]
        U_f = U_f[ok_z]
        y_f = torch.tensor([r["J"] for r in valid_f], dtype=torch.float32)

        gamma_z = 0.65
        u_rms = max(float((U_f - U_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        z_rms = max(float((Z_f - Z_f.mean(0)).pow(2).sum(1).mean().sqrt().item()), 1e-6)
        H_f = torch.cat([U_f / u_rms, (Z_f / z_rms) * gamma_z], dim=1)
        gp_H = SimpleRBFGP(H_f, y_f)

        order = torch.argsort(y_f, descending=True).tolist()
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

        H_anc, U_anc, Z_anc = H_f[anc_idx], U_f[anc_idx], Z_f[anc_idx]
        d_u_gp = U_f.shape[1]
        H_opt = optimize_gp_starts(
            gp_H, H_anc, steps=80, lr=0.06, kappa=0.35, max_radius=max_radius,
            opt_mode=gp_opt, d_u=d_u_gp, ellipsoid_ctx=None,
        )
        n_rep = max(1, H_opt.shape[0] // H_anc.shape[0])
        U_anc_r = U_anc.repeat(n_rep, 1)
        Z_anc_r = Z_anc.repeat(n_rep, 1)
        U_opt = H_opt[:, :d_u_gp] * u_rms
        dZ_chem_raw = (H_opt[:, d_u_gp:] - H_anc.repeat(n_rep, 1)[:, d_u_gp:]) * (z_rms / gamma_z)

        Z_props, step_diag = model.decode_targets(U_opt, U_anc_r, Z_anc_r, dZ_chem_raw, z_step_scale, excl_smis=excl_arm)
        rn = Z_props.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zb = Z_props * (rn.clamp(min=n_lo, max=n_hi) / rn)
        torch.manual_seed(1000 * rd + abs(hash(arm_label)) % 997)
        seen_d, cands, fps_d = set(), [], []
        dec_passes = [
            (1.8, [(0.0, 1), (0.08, 2), (0.18, 2), (0.30, 3)]),
            (1.4, [(0.22, 2), (0.38, 3)]),
            (1.2, [(0.42, 2)]),
        ]
        for inv_t, sched in dec_passes:
            for sig_n, reps in sched:
                if len(cands) >= 40:
                    break
                for _ in range(reps):
                    if len(cands) >= 40:
                        break
                    if sig_n == 0.0:
                        Zp = Zb
                    elif cov_noise_L is not None:
                        Zp = Zb + sig_n * (torch.randn_like(Zb) @ cov_noise_L)
                    else:
                        Zp = Zb + sig_n * z_std * torch.randn_like(Zb)
                    r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    Zp = Zp * (r.clamp(min=n_lo, max=n_hi) / r)
                    raw_smis = coati_decode_batch(enc, tok, Zp, device="cpu", inv_temp=inv_t)
                    for s in raw_smis:
                        info = is_clean_drug(s, excl_arm, pcat, bcat, medchem_mode=medchem_mode)
                        if info is None or info["smiles"] in seen_d:
                            continue
                        fp = mfg.GetFingerprint(Chem.MolFromSmiles(info["smiles"]))
                        if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.85 for pf in fps_d):
                            continue
                        seen_d.add(info["smiles"])
                        fps_d.append(fp)
                        cands.append(info)
                        if len(cands) >= 40:
                            break
            if len(cands) >= 40:
                break
        if not cands:
            print(f"[PX-V3 {target.upper()} {arm_label} R{rd}] WARNING: 0 clean decodes!", flush=True)
            continue

        cand_smis = [c["smiles"] for c in cands]
        tcache = extract_px_trunks_subprocess(target, cand_smis, tcache_pt, work_dir, n_cycle=1, layers=px_layers)
        U_c, ok_cu = _rows_to_u(cand_smis, tcache)
        c_ok = [cands[i] for i in ok_cu]
        Z_c, ok_cz = coati_encode(enc, tok, embed_fn, [c["smiles"] for c in c_ok], device="cpu")
        c_ok = [c_ok[i] for i in ok_cz]
        U_c = U_c[ok_cz]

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

        new_rows = fold_batch_protenix_3d(target, chosen, fold_cache_path, fold_cache, work_dir, n_cycle=2, n_step=25, seed=17 + rd, require_pkt_occ=use_pkt_occ)
        rd_ips, rd_pl, rd_cl, rd_J, rd_occ = [], [], [], [], []
        for r in new_rows:
            excl_arm.add(r["smiles"])
            if not r.get("ok"):
                continue
            rc = dict(r)
            rc["J"] = _px_J(rc)
            rc["round"] = rd
            folded.append(rc)
            rd_ips.append(rc["px3d_ipsae"])
            rd_pl.append(rc["px3d_lig_plddt"])
            rd_cl.append(1.0 - float(rc["px3d_has_clash"]))
            rd_occ.append(float(rc.get("px3d_pkt_occ", 1.0)))
            rd_J.append(rc["J"])

        rlog = {
            "round": rd, "gpH_loo_r": round(gp_H.loo_r, 3), "n_dec": len(c_ok), "n_ok": len(rd_J),
            "mean_J": round(float(np.mean(rd_J)), 3) if rd_J else -9.0,
            "best_J": round(float(np.max(rd_J)), 3) if rd_J else -9.0,
            "mean_px_ipsae": round(float(np.mean(rd_ips)), 3) if rd_ips else 0.0,
            "mean_px_plddt": round(float(np.mean(rd_pl)), 3) if rd_pl else 0.0,
            "mean_px_occ": round(float(np.mean(rd_occ)), 3) if rd_occ else 0.0,
            "clash_free_pct": round(100.0 * float(np.mean(rd_cl)), 1) if rd_cl else 0.0,
            "step_diag": step_diag,
        }
        round_logs.append(rlog)
        occ_s = f" occ={rlog['mean_px_occ']:.2f}" if use_pkt_occ else ""
        print(
            f"[PX-V3 {target.upper()} {arm_label} R{rd}] gpH={rlog['gpH_loo_r']:+.2f} dec={len(c_ok):2d} | "
            f"J={rlog['mean_J']:+.3f} (best {rlog['best_J']:+.3f}) px_ipSAE={rlog['mean_px_ipsae']:.3f}{occ_s} "
            f"pLDDT={rlog['mean_px_plddt']:.3f} CF={rlog['clash_free_pct']:.0f}% {step_diag}",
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
    print(f"=== PX-V3 {target.upper()} {arm_label} DONE in {time.time()-t0:.1f}s | top5={top5_stats} ===", flush=True)
    return {
        "arm": arm_label, "config": arm_cfg, "bridge_meta": model.meta,
        "rounds": round_logs, "top5_stats": top5_stats, "top5": top5,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="active", choices=["prefit-gpu", "active"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-pt", required=True)
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--cold-seeds-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="px_v3")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = torch.load(args.bank_pt, map_location="cpu", weights_only=False)
    trunks = torch.load(args.trunks_pt, map_location="cpu", weights_only=False)
    arms = json.loads(Path(args.arms_json).read_text())

    if args.mode == "prefit-gpu":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PX-V3 PREFIT] target={args.target} dev={dev} | {len(arms)} arms", flush=True)
        for arm_cfg in arms:
            an = arm_cfg["arm_name"]
            p = out_dir / f"prefit_{an}.pt"
            if p.exists():
                print(f"  [SKIP] {p.name}", flush=True)
                continue
            t1 = time.time()
            m = UnifiedStitchModel(arm_cfg, trunks, bank, fit_device=dev)
            m.to_cpu_slim()
            torch.save(m, p)
            print(f"  [PREFIT] {an} | {time.time()-t1:.1f}s | meta={m.meta}", flush=True)
        print("PX_V3_PREFIT_DONE", flush=True)
        return

    work_dir = out_dir / f"work_{args.tag}"
    work_dir.mkdir(parents=True, exist_ok=True)

    cold_smis_raw = json.loads(Path(args.cold_seeds_json).read_text())
    cold_smis = [r["smiles"] if isinstance(r, dict) else str(r) for r in cold_smis_raw]
    fold_cache_path = out_dir / f"px_fold_cache_{args.target.lower()}.json"
    fold_cache = json.loads(fold_cache_path.read_text()) if fold_cache_path.exists() else {}
    print(f"[PX-V3] Folding {len(cold_smis)} shared cold seeds strictly with Protenix Base (cached={len(fold_cache)})", flush=True)
    any_occ = any(bool(a.get("use_pkt_occ", False)) for a in arms)
    cold_rows = [r for r in fold_batch_protenix_3d(args.target, cold_smis, fold_cache_path, fold_cache, work_dir, n_cycle=2, n_step=25, seed=17, require_pkt_occ=any_occ) if r.get("ok")]
    print(f"[PX-V3] Ready: {len(cold_rows)} valid cold seeds | running {len(arms)} arms", flush=True)

    enc, tok, embed_fn = load_coati(device="cpu")
    trunk_cache_pt = out_dir / f"px_trunk_cache_{args.target.lower()}.pt"
    summary_p = out_dir / f"v3_summary_{args.tag}.json"
    panel_p = out_dir / f"v3_panel_{args.tag}.json"

    results = json.loads(summary_p.read_text()) if summary_p.exists() else {}
    for arm_cfg in arms:
        an = arm_cfg["arm_name"]
        if an in results and len(results[an].get("top5", [])) >= 5:
            print(f"[PX-V3] Skip already-completed arm: {an}", flush=True)
            continue
        results[an] = run_arm_px_v3(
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
    print(f"PX_V3_ACTIVE_ALL_DONE -> {panel_p}", flush=True)


if __name__ == "__main__":
    main()
