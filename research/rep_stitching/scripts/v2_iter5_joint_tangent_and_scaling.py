"""Stitching v2 — Iteration 5: JointTangentAPTS + Active Closed-Loop Folding-Model Scaling Law.

Two clean, minimal scientific advances built directly on Iteration 2C/3/4 findings (zero overengineering):
  1. `JointTangentAPTS` (resolves the ipSAE/AffP vs AffV trade-off with ZERO extra diffusion cost!):
       - Iteration 2C showed `TangentAPTS_Ridge` (U-only) beat every arm on ipSAE (0.726 > crystal 0.724),
         AffP (0.680), and PktJ (0.700), while `TrunkScreen_COATI` (Z proposal) achieved stronger AffV (-0.907),
         because Boltz-2 trunk `U` captures 3D binding geometry & probability while COATI `Z` captures lipophilic/
         scaffold affinity structure.
       - `JointTangentAPTS` fits ONE single RBF GP on the balanced joint vector `H = [U_p, gamma * Z_p_norm]`
         (default gamma=0.65), optimizes `H_opt` in one gradient ascent, takes a unified tangent step
             dZ = unit(dU @ W_{U->Z}) + beta_chem * unit(dZ_chem)
             Z_prop = Z_anchor + alpha * unit(dZ) * z_step_scale
         and screens the decoded clean drug pool with `gp_h([U_c, gamma * Z_c_norm])`.
  2. Active Closed-Loop Folding-Model Scaling Law (`--trunk-family {boltz2, protenix_base, protenix_tiny}`):
       - Swaps ONLY the frozen folding trunk encoder inside the exact same active loop (holding frozen COATI 142M
         and the 30-fold Boltz-2 oracle budget 100% fixed), allowing direct head-to-head proof that stronger
         folding models immediately yield better generated ligands without retraining the molecular generator.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

# Reuse clean core utilities from v2_iter2c_tangent_stitch.py (no duplicated boilerplate!)
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from v2_iter2c_tangent_stitch import (  # noqa: E402
    COATI_DIR,
    SimpleRBFGP,
    balanced_objective,
    build_cats,
    build_pocket_pca,
    coati_encode,
    decode_clean_pool,
    extract_boltz2_trunks,
    fit_ridge_jacobian,
    fold_batch_boltz2,
    get_fixture_dir,
    load_boltz2_trunk_model,
    load_e3gnn_smiles_clip_e2e,
    optimize_gp_native,
    tangent_delta_propose,
)

RDLogger.DisableLog("rdApp.*")
PROTENIX_PY = Path(os.environ.get("APTS_PROTENIX_PY", "/opt/bachelor-latent-study-20261217/official-px/venv/bin/python"))
PX_HELPER = Path(os.environ.get("APTS_PX_HELPER", str(SCRIPT_DIR / "mypc_protenix_trunk_helper.py")))


def apply_covmatch_to_jacobian(U_tr: torch.Tensor, Y_tr: torch.Tensor, W_ridge: torch.Tensor, cm_blend: float = 0.80) -> torch.Tensor:
    """Bures-Wasserstein covariance coloring of Ridge output Jacobian (Iter 9A +15% winner on 2P15)."""
    Ud, Yd = U_tr.double(), Y_tr.double()
    Uc = Ud - Ud.mean(0, keepdim=True)
    Yc = Yd - Yd.mean(0, keepdim=True)
    Yhc = Uc @ W_ridge.double()
    Yhc = Yhc - Yhc.mean(0, keepdim=True)
    n, d = max(len(Yc) - 1, 1), Yc.shape[1]
    reg = 0.05
    C_yh = (Yhc.T @ Yhc) / n
    C_yt = (Yc.T @ Yc) / n
    C_yh = 0.5 * (C_yh + C_yh.T) + reg * (C_yh.trace() / d) * torch.eye(d, dtype=torch.float64)
    C_yt = 0.5 * (C_yt + C_yt.T) + reg * (C_yt.trace() / d) * torch.eye(d, dtype=torch.float64)
    eh, Vh_c = torch.linalg.eigh(C_yh)
    Ch_h = (Vh_c * eh.clamp_min(1e-8).sqrt()[None, :]) @ Vh_c.T
    Ch_mh = (Vh_c * eh.clamp_min(1e-8).rsqrt()[None, :]) @ Vh_c.T
    M = 0.5 * (Ch_h @ C_yt @ Ch_h + (Ch_h @ C_yt @ Ch_h).T)
    em, Vm = torch.linalg.eigh(M)
    T_bw = Ch_mh @ ((Vm * em.clamp_min(1e-8).sqrt()[None, :]) @ Vm.T) @ Ch_mh
    W_cm = W_ridge.double() @ ((1.0 - cm_blend) * torch.eye(d, dtype=torch.float64) + cm_blend * T_bw)
    return W_cm.float()


def extract_protenix_trunks_subproc(
    family: str,
    target: str,
    smis: list[str],
    work_dir: Path,
    trunk_cache: dict,
    n_cycle: int = 2,
    seed: int = 17,
):
    need = [s for s in dict.fromkeys(smis) if s not in trunk_cache]
    if not need:
        return
    tag = hashlib.md5((family + target + "|".join(need)).encode()).hexdigest()[:10]
    in_j = work_dir / f"px_in_{tag}.json"
    out_z = work_dir / f"px_out_{tag}.npz"
    in_j.write_text(json.dumps(need))
    cmd = [
        str(PROTENIX_PY), "-u", str(PX_HELPER),
        "--family", family,
        "--target", target,
        "--smiles-json", str(in_j),
        "--out-npz", str(out_z),
        "--n-cycle", str(n_cycle),
        "--seed", str(seed),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not out_z.exists():
        print(f"[PXTrunk subproc rc={proc.returncode}] {proc.stderr[-300:]}", flush=True)
        return
    dat = np.load(out_z, allow_pickle=True)
    for s, zp, sp, sl, cm in zip(dat["smiles"], dat["z_pl"], dat["s_pkt"], dat["s_lig"], dat["c_mean"]):
        trunk_cache[str(s)] = {
            "z_pl": np.asarray(zp, dtype=np.float32),
            "s_pkt": np.asarray(sp, dtype=np.float32),
            "s_lig": np.asarray(sl, dtype=np.float32),
            "c_mean": float(cm),
        }
    in_j.unlink(missing_ok=True)
    out_z.unlink(missing_ok=True)


def joint_tangent_propose(
    Z_anc: torch.Tensor,
    U_anc: torch.Tensor,
    H_opt: torch.Tensor,
    W_u2z: torch.Tensor,
    z_rms: float,
    gamma_z: float,
    beta_chem: float,
    z_step_scale: float,
    n_lo: float,
    n_hi: float,
) -> torch.Tensor:
    """Unified Joint Tangent Step combining folding-space tangent `dU @ W_{U->Z}` and chemical tangent `dZ_chem`."""
    d_u = U_anc.shape[1]
    dU = (H_opt[:, :d_u] - U_anc).float()
    dZ_fold = F.normalize(dU @ W_u2z, dim=1)
    Z_anc_scaled = (Z_anc.float() / max(z_rms, 1e-6)) * gamma_z
    dZ_chem_raw = (H_opt[:, d_u:] - Z_anc_scaled).float()
    dZ_chem = F.normalize(dZ_chem_raw, dim=1)
    dZ_dir = F.normalize(dZ_fold + beta_chem * dZ_chem, dim=1)
    props = []
    for alpha in (0.45, 0.85, 1.30):
        Zp = Z_anc.float() + (alpha * z_step_scale) * dZ_dir
        rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        props.append(Zp * (rn.clamp(min=n_lo, max=n_hi) / rn))
    return torch.cat(props, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed64-json", default="")
    ap.add_argument("--n-cold-seeds", type=int, default=48)
    ap.add_argument("--trunk-family", default="boltz2", choices=["boltz2", "protenix_base", "protenix_tiny", "fused_compact"])
    ap.add_argument("--n-unlabeled", type=int, default=192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--trunk-mode", default="auto", choices=["auto", "pocket", "blind"])
    ap.add_argument("--fold-mode", default="", choices=["", "pocket", "blind"])
    ap.add_argument("--trunk-rec", type=int, default=0)
    ap.add_argument("--px-cycle", type=int, default=2)
    ap.add_argument("--gamma-z", type=float, default=0.65)
    ap.add_argument("--beta-chem", type=float, default=0.50)
    ap.add_argument("--fusion-dim", type=int, default=160, choices=[64, 160], help="Total PCA dims for fused_compact (160=80+80, 64=32+32 for small N)")
    ap.add_argument("--bridge-op", default="plain_ridge", choices=["plain_ridge", "covmatch"], help="Local-delta Jacobian operator W_{U->Z}")
    ap.add_argument("--arms", nargs="+", default=["JointTangentAPTS", "TangentAPTS_Ridge"])
    ap.add_argument("--arm-prefix", default="")
    ap.add_argument("--include-crystal", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(exist_ok=True)
    device = torch.device("cuda")
    pcat, bcat = build_cats()
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    pkt = json.loads((get_fixture_dir(args.target) / "pocket.json").read_text())
    seq = pkt["protein_sequence"]
    ppos = sorted({int(r["sequence_position"]) for r in pkt["residues"]})
    refs = json.loads((COATI_DIR / "reference_ligands.json").read_text())
    mols = json.loads((COATI_DIR / "pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(x["smiles"]), canonical=True, isomericSmiles=False) for x in mols]
    base_excl = set(all_smis) | {Chem.MolToSmiles(Chem.MolFromSmiles(v["smiles"]), canonical=True, isomericSmiles=False) for v in refs.values()}
    if pkt.get("ligand_smiles"):
        m_pkt = Chem.MolFromSmiles(pkt["ligand_smiles"])
        if m_pkt is not None:
            base_excl.add(Chem.MolToSmiles(m_pkt, canonical=True, isomericSmiles=False))

    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device="cuda")
    enc.eval()
    cc = torch.load(COATI_DIR / "coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_p1, ok_p1 = cc["Y"].float(), np.asarray(cc["ok"], dtype=bool)
    mw_p1 = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis])
    ds_Y = Y_p1[ok_p1 & (mw_p1 >= 330) & (mw_p1 <= 480)]
    ds_norms = ds_Y.norm(dim=1)
    n_lo, n_hi = float(torch.quantile(ds_norms, 0.12).item()), float(torch.quantile(ds_norms, 0.92).item())
    z_std = float(Y_p1[ok_p1].std().item())
    z_rms = float(Y_p1[ok_p1].norm(dim=1).mean().item())
    D_z = torch.cdist(ds_Y[:512], ds_Y[:512], p=2.0)
    D_z.fill_diagonal_(1e9)
    z_step_scale = float(torch.median(torch.topk(D_z, k=5, dim=1, largest=False).values.mean(dim=1)).item()) * 0.55

    trunk_model = load_boltz2_trunk_model(device) if args.trunk_family in ("boltz2", "fused_compact") else None
    trunk_mode = args.trunk_mode
    if args.trunk_family in ("boltz2", "fused_compact"):
        if trunk_mode == "auto":
            probe_idx = [i for i in range(1536) if ok_p1[i] and 340 <= mw_p1[i] <= 460][:12]
            probe_cache = {}
            extract_boltz2_trunks(trunk_model, seq, ppos, [all_smis[i] for i in probe_idx], device, probe_cache, mode="blind", rec=0)
            c_blind = float(np.mean([v["c_mean"] for v in probe_cache.values()])) if probe_cache else 0.0
            trunk_mode = "blind" if c_blind >= 0.45 else "pocket"
            print(f"[AUTO-TRUNK {args.target.upper()}] 12-mol blind probe c_blind={c_blind:.3f} -> trunk_mode={trunk_mode}", flush=True)
    else:
        trunk_mode = f"{args.trunk_family}_c{args.px_cycle}"

    fold_mode = args.fold_mode or ("blind" if (args.seed64_json and Path(args.seed64_json).exists()) else ("blind" if trunk_mode == "blind" else "pocket"))
    print(f"=== Iter5 [{args.target.upper()}] family={args.trunk_family} trunk={trunk_mode} fold={fold_mode} gamma={args.gamma_z} beta={args.beta_chem} ===", flush=True)

    fold_cache, trunk_cache, bz_cache, px_cache = {}, {}, {}, {}

    def extract_trunks_safe(smis_in: list[str]):
        if args.trunk_family == "boltz2":
            extract_boltz2_trunks(trunk_model, seq, ppos, smis_in, device, trunk_cache, mode=trunk_mode, rec=args.trunk_rec)
        elif args.trunk_family == "fused_compact":
            extract_boltz2_trunks(trunk_model, seq, ppos, smis_in, device, bz_cache, mode=trunk_mode, rec=args.trunk_rec)
            trunk_model.cpu(); enc.cpu(); torch.cuda.empty_cache()
            extract_protenix_trunks_subproc("protenix_base", args.target, smis_in, work_dir, px_cache, n_cycle=args.px_cycle, seed=17)
            enc.to(device); trunk_model.to(device)
            for s in smis_in:
                if s in bz_cache and s in px_cache:
                    trunk_cache[s] = {"bz": bz_cache[s], "px": px_cache[s]}
        else:
            enc.cpu()
            torch.cuda.empty_cache()
            extract_protenix_trunks_subproc(args.trunk_family, args.target, smis_in, work_dir, trunk_cache, n_cycle=args.px_cycle, seed=17)
            enc.to(device)

    def run_fold_safe(smis_to_fold, seed_f):
        if trunk_model is not None:
            trunk_model.cpu()
        enc.cpu()
        torch.cuda.empty_cache()
        res = fold_batch_boltz2(seq, ppos, smis_to_fold, work_dir, fold_cache, fold_mode=fold_mode, seed=seed_f, rec=3, steps=25)
        enc.to(device)
        if trunk_model is not None:
            trunk_model.to(device)
        return res

    if args.seed64_json and Path(args.seed64_json).exists():
        raw_s = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
        seed_rows = []
        for r in raw_s:
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            row = {
                "ok": True, "smiles": can,
                "ipsae": float(r["ipsae"]), "iptm": float(r.get("iptm", 0.0)),
                "aff_prob": float(r.get("aff_prob", 0.0)), "aff_val": float(r["aff_val"]),
                "g3": bool(r.get("geom_pass", True)),
                "qed": round(float(QED.qed(m)), 3), "sa": round(float(sascorer.calculateScore(m)), 2),
                "mw": round(float(Descriptors.MolWt(m)), 1),
            }
            seed_rows.append(row)
            fold_cache[can] = row
        print(f"Loaded {len(seed_rows)} shared seed64 molecules.", flush=True)
    else:
        cand_idx = [i for i in range(1536) if ok_p1[i] and 320 <= mw_p1[i] <= 470]
        n_cold = min(int(args.n_cold_seeds), len(cand_idx))
        cold_smis = [all_smis[cand_idx[j]] for j in np.linspace(0, len(cand_idx) - 1, n_cold, dtype=int)]
        seed_rows = [r for r in run_fold_safe(cold_smis, seed_f=17) if r["ok"]]
        print(f"Cold-start folded {len(seed_rows)}/{n_cold} ok.", flush=True)

    c_aff = float(np.percentile([-r["aff_val"] for r in seed_rows], 85))
    for r in seed_rows:
        r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
    print(f"Seed baseline (n={len(seed_rows)}): mean J={np.mean([r['J'] for r in seed_rows]):+.3f} (best {max(r['J'] for r in seed_rows):+.3f}), c_aff={c_aff:+.2f}", flush=True)

    seed_smis = [r["smiles"] for r in seed_rows]
    u_pool_idx = [i for i in range(1536) if ok_p1[i] and all_smis[i] not in set(seed_smis)]
    unlab_smis = [all_smis[u_pool_idx[j]] for j in np.linspace(0, len(u_pool_idx) - 1, min(args.n_unlabeled, len(u_pool_idx)), dtype=int)]
    t_trk = time.time()
    extract_trunks_safe(seed_smis + unlab_smis)
    print(f"Extracted {len(trunk_cache)} trunks ({args.trunk_family}/{trunk_mode}) in {time.time()-t_trk:.1f}s", flush=True)

    all_bridge_smis = [s for s in (seed_smis + unlab_smis) if s in trunk_cache]
    Z_all_br, ok_br = coati_encode(enc, tok, all_bridge_smis, "cuda")
    all_bridge_smis = [s for s, o in zip(all_bridge_smis, ok_br) if o]
    Z_all_br = Z_all_br[ok_br]
    if args.trunk_family == "fused_compact":
        kz, ks, kl = (20, 6, 6) if args.fusion_dim == 64 else (48, 16, 16)
        pbz = build_pocket_pca([trunk_cache[s]["bz"] for s in all_bridge_smis], k_zpl=kz, k_sp=ks, k_sl=kl)
        ppx = build_pocket_pca([trunk_cache[s]["px"] for s in all_bridge_smis], k_zpl=kz, k_sp=ks, k_sl=kl)
        r_bz = max(float(pbz([trunk_cache[s]["bz"] for s in all_bridge_smis]).norm(dim=1).mean().item()), 1e-6)
        r_px = max(float(ppx([trunk_cache[s]["px"] for s in all_bridge_smis]).norm(dim=1).mean().item()), 1e-6)

        def proj_u(tlist: list[dict]) -> torch.Tensor:
            ub = pbz([d["bz"] for d in tlist]) / r_bz
            up = ppx([d["px"] for d in tlist]) / r_px
            return torch.cat([ub, up], dim=1).float()
    else:
        proj_u = build_pocket_pca([trunk_cache[s] for s in all_bridge_smis])

    # Measure RMS of U_br so gamma_z genuinely balances ||U|| vs ||gamma_z * Z/z_rms||
    u_rms = max(float(proj_u([trunk_cache[s] for s in all_bridge_smis]).norm(dim=1).mean().item()), 1e-6)
    print(f"Bridge pool n={len(all_bridge_smis)} | u_rms={u_rms:.3f} z_rms={z_rms:.3f}", flush=True)

    def make_joint_H(U_mat: torch.Tensor, Z_mat: torch.Tensor) -> torch.Tensor:
        return torch.cat([U_mat.float() / u_rms, args.gamma_z * (Z_mat.float() / z_rms)], dim=1)

    arm_results, final_panel = {}, []
    for arm_idx, raw_arm in enumerate(args.arms):
        arm_name = f"{args.arm_prefix}{raw_arm}"
        ta = time.time()
        pool = [dict(r) for r in seed_rows if r["smiles"] in trunk_cache]
        excl = set(base_excl) | {r["smiles"] for r in pool}
        round_logs = []
        br_smis, br_Z = list(all_bridge_smis), Z_all_br.clone()

        for rd in range(1, args.rounds + 1):
            p_smis = [r["smiles"] for r in pool]
            Z_p, ok_p = coati_encode(enc, tok, p_smis, "cuda")
            pool_ok = [r for r, o in zip(pool, ok_p) if o and r["smiles"] in trunk_cache]
            Z_p = Z_p[ok_p]
            U_p = proj_u([trunk_cache[r["smiles"]] for r in pool_ok])
            H_p = make_joint_H(U_p, Z_p)
            y_J = torch.tensor([r["J"] for r in pool_ok], dtype=torch.float32)

            gp_z = SimpleRBFGP(Z_p / z_rms, y_J)
            gp_u = SimpleRBFGP(U_p / u_rms, y_J)
            gp_h = SimpleRBFGP(H_p, y_J)
            top12 = torch.topk(y_J, min(12, len(y_J))).indices

            torch.manual_seed(200 * arm_idx + 17 * rd)
            br_r2 = None
            if raw_arm in ("Direct_COATI_ActiveBO", "TrunkScreen_COATI"):
                init_z = (Z_p[top12] / z_rms) + 0.05 * torch.randn_like(Z_p[top12])
                Z_opt = optimize_gp_native(Z_p / z_rms, gp_z, init_z, n_steps=80, lr=0.03, beta=0.45) * z_rms
            else:
                U_br = proj_u([trunk_cache[s] for s in br_smis]) / u_rms
                j_map = {r["smiles"]: r["J"] for r in pool_ok}
                j_med = float(np.median(list(j_map.values())))
                w_br = torch.tensor([3.0 if j_map.get(s, -99.0) > j_med else 1.0 for s in br_smis], dtype=torch.float32)
                W_u2z, br_r2 = fit_ridge_jacobian(U_br, br_Z, weights=w_br)
                if args.bridge_op == "covmatch":
                    W_u2z = apply_covmatch_to_jacobian(U_br, br_Z, W_u2z, cm_blend=0.80)

                if raw_arm == "TangentAPTS_Ridge":
                    init_u = (U_p[top12] / u_rms) + 0.05 * torch.randn_like(U_p[top12])
                    U_opt = optimize_gp_native(U_p / u_rms, gp_u, init_u, n_steps=80, lr=0.03, beta=0.45)
                    Z_opt = tangent_delta_propose(Z_p[top12], U_p[top12] / u_rms, U_opt, W_u2z, z_step_scale, n_lo, n_hi)
                elif raw_arm == "JointTangentAPTS":
                    # Dual-source proposal pool: 50% native COATI gp_z neighborhood + 50% JointTangent (dU @ W_{U->Z} + dZ_chem),
                    # screened jointly by gp_h([U_c, gamma * Z_c]) with source-win logging (zero extra folding cost!).
                    init_z = (Z_p[top12] / z_rms) + 0.05 * torch.randn_like(Z_p[top12])
                    Z_nat = optimize_gp_native(Z_p / z_rms, gp_z, init_z, n_steps=80, lr=0.03, beta=0.45) * z_rms
                    init_h = H_p[top12] + 0.05 * torch.randn_like(H_p[top12])
                    H_opt = optimize_gp_native(H_p, gp_h, init_h, n_steps=80, lr=0.03, beta=0.45)
                    Z_tan = joint_tangent_propose(
                        Z_p[top12], U_p[top12] / u_rms, H_opt, W_u2z,
                        z_rms=z_rms, gamma_z=args.gamma_z, beta_chem=args.beta_chem,
                        z_step_scale=z_step_scale, n_lo=n_lo, n_hi=n_hi,
                    )
                    Z_opt = torch.cat([Z_nat, Z_tan], dim=0)
                else:
                    raise ValueError(f"Unknown arm: {raw_arm}")

            z_nr = float(Z_opt.norm(dim=1).mean().item() / max(z_rms, 1e-6))
            zn = F.normalize(Z_opt, dim=1)
            z_pcos = float(((zn @ zn.T) - torch.eye(len(zn))).sum().item() / max(len(zn) * (len(zn) - 1), 1))

            src_tag = {}
            if raw_arm == "JointTangentAPTS":
                c_nat = decode_clean_pool(enc, tok, Z_nat, n_lo, n_hi, z_std, excl, pcat, bcat, mfg, "cuda", target_n=28, seed=200 * arm_idx + rd)
                excl_mid = excl | {c["smiles"] for c in c_nat}
                c_tan = decode_clean_pool(enc, tok, Z_tan, n_lo, n_hi, z_std, excl_mid, pcat, bcat, mfg, "cuda", target_n=28, seed=300 * arm_idx + rd)
                for c in c_nat:
                    src_tag[c["smiles"]] = "Z_nat"
                for c in c_tan:
                    src_tag[c["smiles"]] = "U_tan"
                cands = c_nat + c_tan
            else:
                cands = decode_clean_pool(enc, tok, Z_opt, n_lo, n_hi, z_std, excl, pcat, bcat, mfg, "cuda", target_n=48, seed=200 * arm_idx + rd)
            c_smis = [c["smiles"] for c in cands]
            if not c_smis:
                print(f"[{arm_name} R{rd}] 0 clean candidates!", flush=True)
                continue

            if raw_arm == "Direct_COATI_ActiveBO":
                Z_c, ok_c = coati_encode(enc, tok, c_smis, "cuda")
                with torch.no_grad():
                    mu_c, sd_c = gp_z.predict(Z_c / z_rms)
                    acq = (mu_c + 0.35 * sd_c).numpy()
                valid_c = [(c, float(a)) for c, o, a in zip(cands, ok_c, acq) if o]
            else:
                extract_trunks_safe(c_smis)
                c_ok = [c for c in cands if c["smiles"] in trunk_cache]
                U_c = proj_u([trunk_cache[c["smiles"]] for c in c_ok])
                Z_c, ok_c = coati_encode(enc, tok, [c["smiles"] for c in c_ok], "cuda")
                with torch.no_grad():
                    if raw_arm == "JointTangentAPTS":
                        H_c = make_joint_H(U_c, Z_c)
                        mu_c, sd_c = gp_h.predict(H_c)
                    else:
                        mu_c, sd_c = gp_u.predict(U_c / u_rms)
                    acq = (mu_c + 0.35 * sd_c).numpy()
                # Add decoded candidates with live trunks to bridge pool (zero folding cost!)
                br_set = set(br_smis)
                for c_item, o_flag, z_vec in zip(c_ok, ok_c, Z_c):
                    if o_flag and c_item["smiles"] not in br_set:
                        br_smis.append(c_item["smiles"])
                        br_set.add(c_item["smiles"])
                        br_Z = torch.cat([br_Z, z_vec[None, :]], dim=0)
                valid_c = [(c, float(a)) for c, o, a in zip(c_ok, ok_c, acq) if o]

            valid_c.sort(key=lambda x: -x[1])
            picked_smis, pfps = [], []
            for c, _ in valid_c:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                    picked_smis.append(c["smiles"])
                    pfps.append(fp)
                if len(picked_smis) >= args.per_round:
                    break

            folded = run_fold_safe(picked_smis, seed_f=17 + rd)
            extract_trunks_safe(picked_smis)
            new_ok = []
            for r in folded:
                excl.add(r["smiles"])
                if r.get("ok"):
                    r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
                    r["round"] = rd
                    pool.append(r)
                    new_ok.append(r)

            n_from_z = sum(1 for s in picked_smis if src_tag.get(s) == "Z_nat")
            n_from_u = sum(1 for s in picked_smis if src_tag.get(s) == "U_tan")
            r_stat = {
                "round": rd, "gp_z_r2": gp_z.loo_r2, "gp_u_r2": gp_u.loo_r2, "gp_h_r2": gp_h.loo_r2, "br_r2": br_r2,
                "z_nr": round(z_nr, 3), "z_pcos": round(z_pcos, 3),
                "n_cands": len(cands), "n_folded_ok": len(new_ok),
                "n_from_z": n_from_z, "n_from_u": n_from_u,
                "mean_J": round(float(np.mean([r["J"] for r in new_ok])), 3) if new_ok else None,
                "best_J": round(float(max(r["J"] for r in new_ok)), 3) if new_ok else None,
                "mean_ipsae": round(float(np.mean([r["ipsae"] for r in new_ok])), 3) if new_ok else None,
                "mean_affp": round(float(np.mean([r["aff_prob"] for r in new_ok])), 3) if new_ok else None,
                "mean_affv": round(float(np.mean([r["aff_val"] for r in new_ok])), 3) if new_ok else None,
                "pass3d_pct": round(100.0 * float(np.mean([float(r["g3"]) for r in new_ok])), 1) if new_ok else None,
            }
            round_logs.append(r_stat)
            src_str = f" src={n_from_z}Z+{n_from_u}U" if src_tag else ""
            print(
                f"[{args.target.upper()} {arm_name:28s} R{rd}] gpZ={gp_z.loo_r2:+.2f} gpU={gp_u.loo_r2:+.2f} gpH={gp_h.loo_r2:+.2f} "
                f"NR={z_nr:.2f} pC={z_pcos:.2f}{src_str} | J={r_stat['mean_J']} (best {r_stat['best_J']}) "
                f"ipSAE={r_stat['mean_ipsae']} AffP={r_stat['mean_affp']} AffV={r_stat['mean_affv']} 3D={r_stat['pass3d_pct']}%",
                flush=True,
            )

        gen_only = [r for r in pool if r.get("round", 0) >= 1 and r.get("g3", True)]
        if len(gen_only) < 5:
            gen_only = [r for r in pool if r.get("round", 0) >= 1]
        gen_only.sort(key=lambda r: -r["J"])
        top5, pfps = [], []
        for r in gen_only:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(r["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                entry = dict(r)
                entry["target"] = args.target
                entry["arm"] = arm_name
                entry["role"] = arm_name
                entry["name"] = f"i5_{args.target}_{arm_name[:12].lower()}_{len(top5)}"
                top5.append(entry)
                pfps.append(fp)
            if len(top5) == 5:
                break
        final_panel.extend(top5)
        arm_results[arm_name] = {
            "elapsed_s": round(time.time() - ta, 1),
            "rounds": round_logs,
            "top5_internal": {
                "mean_J": round(float(np.mean([r["J"] for r in top5])), 3) if top5 else None,
                "mean_ipsae": round(float(np.mean([r["ipsae"] for r in top5])), 3) if top5 else None,
                "mean_affp": round(float(np.mean([r["aff_prob"] for r in top5])), 3) if top5 else None,
                "mean_affv": round(float(np.mean([r["aff_val"] for r in top5])), 3) if top5 else None,
                "mean_qed": round(float(np.mean([r["qed"] for r in top5])), 3) if top5 else None,
                "mean_sa": round(float(np.mean([r["sa"] for r in top5])), 2) if top5 else None,
            },
            "top5_rows": top5,
        }
        print(f"=== {args.target.upper()} {arm_name} DONE in {arm_results[arm_name]['elapsed_s']}s | top5={arm_results[arm_name]['top5_internal']} ===", flush=True)

    if args.include_crystal:
        c_raw = refs[args.target]["smiles"] if args.target in refs else pkt.get("ligand_smiles", "")
        if c_raw:
            m = Chem.MolFromSmiles(c_raw)
            if m is not None:
                c_smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
                final_panel.append({
                    "target": args.target, "arm": "crystal_ref", "role": "crystal_ref",
                    "name": f"crystal_{args.target}", "smiles": c_smi,
                    "qed": round(float(QED.qed(m)), 3), "sa": round(float(sascorer.calculateScore(m)), 2),
                    "mw": round(float(Descriptors.MolWt(m)), 1),
                })

    (out_dir / f"iter5_panel_{args.target}.json").write_text(json.dumps(final_panel, indent=2) + "\n")
    (out_dir / f"iter5_summary_{args.target}.json").write_text(json.dumps({
        "target": args.target, "trunk_family": args.trunk_family, "trunk_mode": trunk_mode,
        "fold_mode": fold_mode, "gamma_z": args.gamma_z, "beta_chem": args.beta_chem,
        "total_s": round(time.time() - t0, 1), "arms": arm_results,
    }, indent=2) + "\n")
    print(f"ALL ARMS COMPLETE for {args.target.upper()} in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
