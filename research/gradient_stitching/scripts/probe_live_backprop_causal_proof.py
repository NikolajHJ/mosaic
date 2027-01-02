#!/usr/bin/env python3
"""Proof P2 + P3: Direct End-to-End Full-Model Finite-Difference, Causal Head Selectivity,
Term (d) Single-Seed Diffusion Variance, and Sub-Pocket Spatial PAE Attribution Audit.

Takes real anchors (mid-range random + real online GS-1hZUL63 elites), steps along 9 controlled
directions (equal norm in COATI space) at exact production radii, decodes through COATI (logging
exact Voronoi direction survival), and FOLDS EVERY PERTURBED MOLECULE END-TO-END THROUGH FULL
BOLTZ-2 (Pairformer + Diffusion + Heads, rec=3, steps=25) + optionally unseen Protenix!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))
M2_ROOT = Path(os.environ.get("M2_ROOT", "/opt/rep_stitching_20261220/grad_stitch_m2"))
sys.path.insert(0, str(APTS_ROOT / "scripts"))
sys.path.insert(0, str(APTS_ROOT / "coati_assets" / "COATI"))
sys.path.insert(0, str(M2_ROOT / "scripts"))

import grad_stitch_m2_lab as lab
from load_anchors import load_ready_anchors
from v2_extract_wide_anchor_trunks import get_fixture_dir, load_target_meta
from v2_iter11_wide_anchor_active import build_cats, coati_decode_batch, coati_encode, is_clean_drug, load_coati


def fit_rawdual_blocks(Z: torch.Tensor, G_views: list[torch.Tensor]) -> list[torch.Tensor]:
    Xd = Z.double()
    n = Xd.shape[0]
    Xc = Xd - Xd.mean(0, keepdim=True)
    K = Xc @ Xc.T
    evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
    evals = evals.clamp_min(0.0)
    tr_m = max(float(evals.mean().item()), 1e-12)
    ev_max = float(evals.max().item())
    lam_floor = max(1.0 * tr_m, 0.01 * ev_max)
    a_grid = [a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if a * tr_m >= lam_floor * 0.999] or [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    Ws = []
    for v in G_views:
        Yd = v.double()
        Yc = Yd - Yd.mean(0, keepdim=True)
        UtY = evecs.T @ Yc
        best_mse, best_lam = float("inf"), a_grid[-1] * tr_m
        for a in a_grid:
            lam = a * tr_m
            f = evals / (evals + lam)
            Yh = evecs @ (f[:, None] * UtY)
            h = (evecs * evecs) @ f + 1.0 / float(n)
            mse = float(((Yc - Yh) / (1.0 - h).clamp_min(1e-4)[:, None]).pow(2).mean().item())
            if mse < best_mse:
                best_mse, best_lam = mse, lam
        Ws.append((Xc.T @ (evecs @ ((1.0 / (evals + best_lam))[:, None] * UtY))).float())
    return Ws


def fit_scalar4_ridge(Z: torch.Tensor, scores: list[dict]) -> torch.Tensor:
    Xd = Z.double()
    n = Xd.shape[0]
    Xc = Xd - Xd.mean(0, keepdim=True)
    K = Xc @ Xc.T
    evals, evecs = torch.linalg.eigh(0.5 * (K + K.T))
    evals = evals.clamp_min(0.0)
    tr_m = max(float(evals.mean().item()), 1e-12)
    ev_max = float(evals.max().item())
    lam_floor = max(1.0 * tr_m, 0.01 * ev_max)
    a_grid = [a for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0) if a * tr_m >= lam_floor * 0.999] or [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    Y = np.stack([
        [float(r["pkt_ipsae"]) for r in scores],
        [float(r["aff_prob"]) for r in scores],
        [float(r["aff_val"]) for r in scores],
        [float(r.get("pkt_occ", 1.0)) for r in scores],
    ], axis=1)
    cols = []
    for c in range(4):
        yc = torch.tensor(Y[:, c], dtype=torch.float64)
        yc = yc - yc.mean()
        uty = evecs.T @ yc
        best_mse, best_lam = float("inf"), a_grid[-1] * tr_m
        for a in a_grid:
            lam = a * tr_m
            f = evals / (evals + lam)
            yh = evecs @ (f * uty)
            h = (evecs * evecs) @ f + 1.0 / float(n)
            mse = float(((yc - yh) / (1.0 - h).clamp_min(1e-4)).pow(2).mean().item())
            if mse < best_mse:
                best_mse, best_lam = mse, lam
        cols.append((Xc.T @ (evecs @ ((1.0 / (evals + best_lam)) * uty))).float())
    return torch.stack(cols, dim=1)


def decode_one_novel(
    z_target: torch.Tensor, excl: set[str], enc, tok, pcat, bcat,
    cov_L: torch.Tensor, n_lo: float, n_hi: float, seed: int,
) -> str | None:
    torch.manual_seed(seed)
    z0 = z_target.reshape(1, -1).float()
    rn = z0.norm(dim=1, keepdim=True).clamp_min(1e-6)
    zb = z0 * (rn.clamp(min=n_lo, max=n_hi) / rn)
    for inv_t, sigs in ((1.8, (0.0, 0.06, 0.12, 0.18, 0.26)), (1.4, (0.20, 0.32))):
        for sg in sigs:
            reps = 1 if sg == 0.0 else 4
            Zp = zb if sg == 0.0 else (zb.repeat(reps, 1) + sg * (torch.randn(reps, zb.shape[1]) @ cov_L))
            r = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            Zp = Zp * (r.clamp(min=n_lo, max=n_hi) / r)
            for s in coati_decode_batch(enc, tok, Zp, device="cpu", inv_temp=inv_t):
                info = is_clean_drug(s, excl, pcat, bcat, medchem_mode="clean")
                if info is not None:
                    return info["smiles"]
    return None


def parse_pocket_ca(pdb_path: Path, pocket_1b: list[int]) -> np.ndarray | None:
    if not pdb_path.exists():
        return None
    ca_map = {}
    ca_seq = []
    first_chain = None
    seen_res = set()
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            try:
                ch = line[21:22]
                if first_chain is None:
                    first_chain = ch
                if ch != first_chain:
                    continue
                resseq_s = line[22:27].strip()
                if (ch, resseq_s) in seen_res:
                    continue
                seen_res.add((ch, resseq_s))
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
                ca_seq.append(xyz)
                resseq = int(line[22:26].strip())
                if resseq not in ca_map:
                    ca_map[resseq] = xyz
            except Exception:
                continue
    if all(1 <= r <= len(ca_seq) for r in pocket_1b) and len(ca_seq) > 0:
        return np.stack([ca_seq[r - 1] for r in pocket_1b], axis=0)
    if all(r in ca_map for r in pocket_1b):
        return np.stack([ca_map[r] for r in pocket_1b], axis=0)
    return None


def head_grad_blocks(engine, post: dict, mw: float, n_lig: int, c_aff: float, mask_pl: torch.Tensor | None = None, mode: str = "bal") -> list[torch.Tensor]:
    zpl = post["z_conf_pl"].unsqueeze(0).clone().detach().float().requires_grad_(True)
    zlp = post["z_conf_lp"].unsqueeze(0).clone().detach().float().requires_grad_(True)
    scl = post["s_conf_lig"].unsqueeze(0).clone().detach().float().requires_grad_(True)
    g1 = post["g1_pre"].unsqueeze(0).clone().detach().float().requires_grad_(True)
    g2 = post["g2_pre"].unsqueeze(0).clone().detach().float().requires_grad_(True)
    with torch.enable_grad():
        L_bal, info = engine.eval_frozen_readout_heads(zpl, zlp, scl, g1, g2, mw=mw, n_lig_tokens=n_lig, obj_name="balanced", c_aff=c_aff)
        if mode == "bal":
            loss = L_bal.sum()
        elif mode == "ip":
            # Exact per-residue masked PAE loss when mask_pl is provided!
            if mask_pl is None:
                loss = (1.45 * torch.log(info["pkt_ip"].clamp(0.05, 0.995))).sum()
            else:
                ch = engine.worker.conf_model.confidence_module.confidence_heads
                pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
                w_dev = next(pae_proj.parameters()).device
                w_dt = next(pae_proj.parameters()).dtype
                pae_pl = lab.compute_aggregated_metric(pae_proj(zpl.to(w_dev, w_dt)).float(), end=32)
                pae_lp = lab.compute_aggregated_metric(pae_proj(zlp.to(w_dev, w_dt)).float(), end=32)
                m = mask_pl.to(pae_pl.device).float().unsqueeze(0)
                # Minimize masked mean PAE directly (equivalently maximize masked ipSAE!)
                loss = -(m * (0.5 * (pae_pl + pae_lp))).sum() / m.sum().clamp_min(1.0)
        elif mode == "aff":
            loss = (
                1.00 * torch.log(info["aff_p"].clamp(0.05, 0.995))
                + 1.25 * torch.log(torch.sigmoid((-info["aff_v"] - float(c_aff)) / 0.55).clamp(0.02, 0.995))
            ).sum()
        else:
            raise ValueError(mode)
        loss.backward()
    return [
        t.grad.detach().reshape(-1).cpu() if t.grad is not None else torch.zeros_like(t).reshape(-1).cpu()
        for t in (zpl, zlp, scl, g1, g2)
    ]


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--wrong-target", required=True)
    ap.add_argument("--elite-panel", default="", help="Optional completed GS-1hZUL63 m2lab_panel JSON to include real online elites")
    ap.add_argument("--n-mid", type=int, default=8)
    ap.add_argument("--n-elite", type=int, default=8)
    ap.add_argument("--radii", nargs="+", type=float, default=[0.30, 0.65], help="Multipliers of z_step_scale (0.25*E||z||)")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    tgt = args.target.lower()
    wtgt = args.wrong_target.lower()
    seq, ppos = load_target_meta(tgt)
    P = len(ppos)
    msa_path = str(APTS_ROOT / "msas" / f"{tgt}.a3m")

    bank = torch.load(lab.resolve_bank_path("coati"), map_location="cpu", weights_only=False)
    Z_50k = bank["Z_50k"].float()
    n_lo, n_hi = float(bank["norm_stats"]["p05"]), float(bank["norm_stats"]["p95"])
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])
    Sc_d = bank["Sigma_coati"].double()
    cov_L = torch.linalg.cholesky(0.5 * (Sc_d + Sc_d.T) + 1e-4 * torch.eye(Z_50k.shape[1], dtype=torch.float64)).T.float()

    enc, tok, embed_fn = load_coati(device="cpu")
    pcat, bcat = build_cats()

    # Load target & wrong-target 1500 anchor banks
    def load_bank(t: str):
        for name in (f"anchors_{t}_1500", f"anchors_{t}_300"):
            d = M2_ROOT / name
            if d.is_dir():
                return load_ready_anchors(str(d), ok_only=True, include_x_pred=False, max_anchors=1500)
        raise FileNotFoundError(t)

    pre = load_bank(tgt)
    wpre = load_bank(wtgt)
    Z_pre = Z_50k[pre["bank_idx"].tolist()].float()
    G_pre = [
        pre["z_conf_pl"].reshape(len(Z_pre), -1).float(),
        pre["z_conf_lp"].reshape(len(Z_pre), -1).float(),
        pre["s_conf_lig"].reshape(len(Z_pre), -1).float(),
        pre["g1_pre"].reshape(len(Z_pre), -1).float(),
        pre["g2_pre"].reshape(len(Z_pre), -1).float(),
    ]
    Ws = fit_rawdual_blocks(Z_pre, G_pre)
    W_cat = torch.cat(Ws, dim=1).double()
    W_s4 = fit_scalar4_ridge(Z_pre, pre["scores"]).double()
    c_aff = float(np.percentile([-float(r["aff_val"]) for r in pre["scores"]], 85))

    # Wrong-protein mean balanced direction (from unrelated target!)
    Z_w = Z_50k[wpre["bank_idx"].tolist()].float()
    G_w = [
        wpre["z_conf_pl"].reshape(len(Z_w), -1).float(),
        wpre["z_conf_lp"].reshape(len(Z_w), -1).float(),
        wpre["s_conf_lig"].reshape(len(Z_w), -1).float(),
        wpre["g1_pre"].reshape(len(Z_w), -1).float(),
        wpre["g2_pre"].reshape(len(Z_w), -1).float(),
    ]
    Ws_w = fit_rawdual_blocks(Z_w, G_w)
    W_w_cat = torch.cat(Ws_w, dim=1).double()
    c_aff_w = float(np.percentile([-float(r["aff_val"]) for r in wpre["scores"]], 85))

    engine = lab.M2BoltzEngine(seq=seq, ppos=ppos, msa_path=msa_path, trunk_mode="pocket")

    # Compute ConstMeanG on target & wrong target!
    def mean_head_dir(pre_d, W_m, ca_v, P_len) -> torch.Tensor:
        n_m = len(pre_d["smiles"])
        g_sum = torch.zeros(W_m.shape[1], dtype=torch.float64)
        mws_m = [float(r.get("mw", 380.0)) for r in pre_d["scores"]]
        nl_m = [int(x) for x in pre_d["n_lig_tokens"].tolist()]
        for i0 in range(0, n_m, 64):
            i1 = min(n_m, i0 + 64)
            zpl = pre_d["z_conf_pl"][i0:i1].clone().detach().float().requires_grad_(True)
            zlp = pre_d["z_conf_lp"][i0:i1].clone().detach().float().requires_grad_(True)
            scl = pre_d["s_conf_lig"][i0:i1].clone().detach().float().requires_grad_(True)
            g1 = pre_d["g1_pre"][i0:i1].clone().detach().float().requires_grad_(True)
            g2 = pre_d["g2_pre"][i0:i1].clone().detach().float().requires_grad_(True)
            with torch.enable_grad():
                Lb, _ = engine.eval_frozen_readout_heads(zpl, zlp, scl, g1, g2, mw=mws_m[i0:i1], n_lig_tokens=nl_m[i0:i1], obj_name="balanced", c_aff=ca_v)
                Lb.sum().backward()
            g_cat = torch.cat([
                t.grad.detach().reshape(i1 - i0, -1).cpu() if t.grad is not None else torch.zeros(i1 - i0, t[0].numel())
                for t in (zpl, zlp, scl, g1, g2)
            ], dim=1)
            g_sum += g_cat.double().sum(0)
        return ((g_sum / float(n_m)) @ W_m.T).float()

    dZ_const_mean = mean_head_dir(pre, W_cat, c_aff, P)
    dZ_wrong_prot = mean_head_dir(wpre, W_w_cat, c_aff_w, len(load_target_meta(wtgt)[1]))
    print(f"[SETUP {tgt.upper()}] P={P}, c_aff={c_aff:.3f}, cos(const_mean, wrong_{wtgt})={float(F.cosine_similarity(dZ_const_mean[None], dZ_wrong_prot[None])):.3f}", flush=True)

    # Select M = n_mid mid-range random anchors + n_elite frontier/online elites!
    j_pre = np.array([
        lab.scalar_objective("balanced", r["pkt_ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r.get("g3", True), c_aff=c_aff, pkt_occ=r.get("pkt_occ", 1.0))
        for r in pre["scores"]
    ])
    in_pkt = [i for i, r in enumerate(pre["scores"]) if float(r.get("pkt_occ", 1.0)) >= 0.40]
    order_in = sorted(in_pkt, key=lambda i: j_pre[i])
    mid_lo = len(order_in) // 3
    mid_hi = (2 * len(order_in)) // 3
    rng = np.random.default_rng(42)
    mid_idxs = rng.choice(order_in[mid_lo:mid_hi], size=min(args.n_mid, mid_hi - mid_lo), replace=False).tolist()
    anchor_smis = [pre["smiles"][i] for i in mid_idxs]
    anchor_roles = ["mid"] * len(anchor_smis)

    elite_smis: list[str] = []
    if args.elite_panel and Path(args.elite_panel).exists():
        pan = json.loads(Path(args.elite_panel).read_text())
        iter_lists = [pan] if isinstance(pan, list) else (list(pan.values()) if isinstance(pan, dict) else [])
        for arm_rows in iter_lists:
            if isinstance(arm_rows, list):
                for r in arm_rows:
                    s = r.get("smiles") if isinstance(r, dict) else None
                    if s and s not in anchor_smis and s not in elite_smis:
                        elite_smis.append(s)
    # Top up with highest-J in-pocket pre-anchors if needed
    for i in reversed(order_in):
        if len(elite_smis) >= args.n_elite:
            break
        s = pre["smiles"][i]
        if s not in anchor_smis and s not in elite_smis:
            elite_smis.append(s)
    elite_smis = elite_smis[: args.n_elite]
    anchor_smis.extend(elite_smis)
    anchor_roles.extend(["elite"] * len(elite_smis))

    Z_anc, ok_z = coati_encode(enc, tok, embed_fn, anchor_smis, device="cpu")
    anchor_smis = [anchor_smis[i] for i in ok_z]
    anchor_roles = [anchor_roles[i] for i in ok_z]
    M = len(anchor_smis)

    # Fold all M anchors at seed 101 to get fresh baseline scores & G_true(xi_0), plus 4 extra seeds for Term (d) variance!
    print(f"[PART 1: TERM (d) 5-SEED DIFFUSION COTANGENT VARIANCE] Folding {M} anchors x 5 seeds...", flush=True)
    base_rows = engine.fold_and_capture_batch(anchor_smis, seed=101, obj_name="balanced", c_aff=c_aff)
    base_by_s = {r["smiles"]: r for r in base_rows if r.get("ok")}
    post_seed0 = {s: {k: v.clone() if torch.is_tensor(v) else v for k, v in engine.post_cache[s].items()} for s in base_by_s}

    # Compute 5-seed averaged G-gradients across seeds 101..105!
    g_seeds_by_s: dict[str, list[torch.Tensor]] = {s: [] for s in base_by_s}
    pae_base_by_s: dict[str, np.ndarray] = {}
    for s in base_by_s:
        parts0 = head_grad_blocks(engine, post_seed0[s], float(base_by_s[s]["mw"]), int(post_seed0[s]["n_lig_tokens"]), c_aff, mode="bal")
        g_seeds_by_s[s].append(torch.cat(parts0, dim=0).double())
        # Baseline per-residue PAE from confidence head on G_true
        ch = engine.worker.conf_model.confidence_module.confidence_heads
        pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
        w_dev, w_dt = next(pae_proj.parameters()).device, next(pae_proj.parameters()).dtype
        with torch.no_grad():
            p_pl = lab.compute_aggregated_metric(pae_proj(post_seed0[s]["z_conf_pl"].unsqueeze(0).to(w_dev, w_dt)).float(), end=32)
            p_lp = lab.compute_aggregated_metric(pae_proj(post_seed0[s]["z_conf_lp"].unsqueeze(0).to(w_dev, w_dt)).float(), end=32)
            pae_base_by_s[s] = (0.5 * (p_pl + p_lp)).squeeze(0).cpu().numpy()

    for sd in (102, 103, 104, 105):
        # Clear cache for anchor_smis so engine genuinely refolds with a new diffusion seed!
        for s in list(base_by_s.keys()):
            engine.fold_cache.pop(s, None)
            engine.post_cache.pop(s, None)
        rows_sd = engine.fold_and_capture_batch(list(base_by_s.keys()), seed=sd, obj_name="balanced", c_aff=c_aff)
        for r in rows_sd:
            s = r["smiles"]
            if r.get("ok") and s in engine.post_cache:
                parts_s = head_grad_blocks(engine, engine.post_cache[s], float(r["mw"]), int(engine.post_cache[s]["n_lig_tokens"]), c_aff, mode="bal")
                g_seeds_by_s[s].append(torch.cat(parts_s, dim=0).double())

    # Restore seed-101 baseline cache
    for s, r in base_by_s.items():
        engine.fold_cache[s] = r
        engine.post_cache[s] = post_seed0[s]

    term_d_cos = []
    dZ_5seed_by_s: dict[str, torch.Tensor] = {}
    for s, gl in g_seeds_by_s.items():
        g_mean_5 = torch.stack(gl, dim=0).mean(0)
        dz0 = (gl[0] @ W_cat.T).float()
        dz5 = (g_mean_5 @ W_cat.T).float()
        dZ_5seed_by_s[s] = dz5
        term_d_cos.append(float(F.cosine_similarity(dz0[None], dz5[None]).item()))
    print(f"  [TERM (d) RESULT] Mean cos(1-seed g_z, 5-seed g_z) = {np.mean(term_d_cos):.4f} (min={np.min(term_d_cos):.4f}, std={np.std(term_d_cos):.4f})", flush=True)

    # Part 2: Build 9 controlled perturbation directions for every anchor!
    valid_idx = [i for i, s in enumerate(anchor_smis) if s in base_by_s]
    excl_all = set(anchor_smis) | set(pre["smiles"])

    # Sub-pocket 3D bipartition for Part 3 (Spatial Attribution!)
    ca_coords = None
    fdir_t = get_fixture_dir(tgt)
    pdb_cands = [
        fdir_t / "protein.pdb",
        fdir_t / "receptor.pdb",
        *sorted(fdir_t.glob("*.pdb")),
        Path(f"/opt/bachelor-latent-study-20261217/dbmol7-fixtures/{tgt}/protein.pdb"),
        Path(f"/opt/bachelor-latent-study-20261217/dbmol7-fixtures/{tgt}/receptor.pdb"),
    ]
    for d_cand in (Path(f"/opt/bachelor-latent-study-20261217/dbmol7-fixtures/{tgt}"), APTS_ROOT / "fixtures" / tgt):
        if d_cand.is_dir():
            pdb_cands.extend(sorted(d_cand.glob("*.pdb")))
    for cand_pdb in pdb_cands:
        ca_coords = parse_pocket_ca(cand_pdb, ppos)
        if ca_coords is not None:
            print(f"[PART 3 PDB] Loaded {len(ca_coords)} pocket CA coords from {cand_pdb}", flush=True)
            break
    if ca_coords is not None:
        ca_c = ca_coords - ca_coords.mean(0, keepdims=True)
        _, _, vt_ca = np.linalg.svd(ca_c, full_matrices=False)
        proj1 = ca_c @ vt_ca[0]
        med_p = float(np.median(proj1))
        mask_A = torch.tensor((proj1 <= med_p).astype(np.float32))
        mask_B = torch.tensor((proj1 > med_p).astype(np.float32))
        ab_dist = float(np.linalg.norm(ca_coords[proj1 <= med_p].mean(0) - ca_coords[proj1 > med_p].mean(0)))
    else:
        mask_A = torch.tensor([1.0 if p < P // 2 else 0.0 for p in range(P)], dtype=torch.float32)
        mask_B = 1.0 - mask_A
        ab_dist = float("nan")
    print(f"[PART 3 SUB-POCKETS] |A|={int(mask_A.sum())}, |B|={int(mask_B.sum())}, centroid_dist={ab_dist:.2f}A", flush=True)

    # Decode perturbed molecules for Part 2 (9 dirs x radii) AND Part 3 (4 spatial dirs at r=0.45)!
    tasks: list[dict[str, Any]] = []
    seen_smis: set[str] = set()
    torch.manual_seed(777)

    for idx_i in valid_idx:
        s = anchor_smis[idx_i]
        role = anchor_roles[idx_i]
        z_a = Z_anc[idx_i].float()
        r_a = base_by_s[s]
        p_a = post_seed0[s]
        mw_a, nl_a = float(r_a["mw"]), int(p_a["n_lig_tokens"])

        g_bal_cat = torch.cat(head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mode="bal"), dim=0).double()
        g_ip_cat = torch.cat(head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mode="ip"), dim=0).double()
        g_aff_cat = torch.cat(head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mode="aff"), dim=0).double()

        dz_1hz = (g_bal_cat @ W_cat.T).float()
        dz_ip = (g_ip_cat @ W_cat.T).float()
        dz_aff = (g_aff_cat @ W_cat.T).float()
        dz_5s = dZ_5seed_by_s[s].float()

        # Orthogonal random direction drawn from COATI bank covariance!
        rnd = (torch.randn(1, 256) @ cov_L).reshape(-1)
        u_1hz = F.normalize(dz_1hz, dim=0)
        dz_orth = rnd - float(torch.dot(rnd, u_1hz)) * u_1hz

        # Scalar4CompGrad(raw)
        ip_v, ap_v, av_v, occ_v = float(r_a["pkt_ipsae"]), float(r_a["aff_prob"]), float(r_a["aff_val"]), float(r_a.get("pkt_occ", 1.0))
        gy = torch.tensor([
            1.45 / max(0.05, min(0.995, ip_v)),
            1.00 / max(0.05, min(0.995, ap_v)),
            -(1.25 / 0.55) * (1.0 - lab.sig((-av_v - c_aff) / 0.55)),
            (0.90 / max(0.025, min(0.50, occ_v))) if occ_v < 0.50 else 0.0,
        ], dtype=torch.float64)
        dz_s4 = (W_s4 @ gy).float()

        dirs_p2 = {
            "pos_1hZ": dz_1hz,
            "neg_1hZ": -dz_1hz,
            "pos_1hZ_5seed": dz_5s,
            "orth_rand": dz_orth,
            "wrong_prot": dZ_wrong_prot,
            "const_meanG": dZ_const_mean,
            "scalar4_raw": dz_s4,
            "head_ipSAE": dz_ip,
            "head_aff": dz_aff,
        }
        for rad in args.radii:
            for dname, dvec in dirs_p2.items():
                u = F.normalize(dvec.float(), dim=0)
                z_prop = z_a + (float(rad) * z_step_scale) * u
                smi_new = decode_one_novel(z_prop, excl_all | {s}, enc, tok, pcat, bcat, cov_L, n_lo, n_hi, seed=10000 + idx_i * 97 + int(rad * 100) * 13 + hash(dname) % 997)
                if smi_new is None:
                    continue
                z_dec, ok_d = coati_encode(enc, tok, embed_fn, [smi_new], device="cpu")
                if not ok_d:
                    continue
                delta_z = z_dec[0].float() - z_a
                surv_cos = float(F.cosine_similarity(delta_z[None], u[None]).item())
                lin_pred_dL = float(torch.dot(dz_1hz, delta_z).item())
                tasks.append({
                    "part": "P2", "anchor_smi": s, "role": role, "dir": dname, "radius": float(rad),
                    "pert_smi": smi_new, "surv_cos": round(surv_cos, 4),
                    "realized_step": round(float(delta_z.norm().item()), 4),
                    "lin_pred_dL": round(lin_pred_dL, 4),
                })
                seen_smis.add(smi_new)

        # Part 3: Spatial sub-pocket attribution (at r = 0.45)!
        g_A_cat = torch.cat(head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mask_pl=mask_A, mode="ip"), dim=0).double()
        g_B_cat = torch.cat(head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mask_pl=mask_B, mode="ip"), dim=0).double()
        # Residue-averaged PAE gradient
        g_ip_parts = head_grad_blocks(engine, p_a, mw_a, nl_a, c_aff, mode="ip")
        g_pl_u = g_ip_parts[0].reshape(P, 128).mean(0, keepdim=True).expand(P, 128).reshape(-1)
        g_lp_u = g_ip_parts[1].reshape(P, 128).mean(0, keepdim=True).expand(P, 128).reshape(-1)
        g_unif_cat = torch.cat([g_pl_u, g_lp_u, g_ip_parts[2], g_ip_parts[3], g_ip_parts[4]], dim=0).double()

        dirs_p3 = {
            "sp_exact_pae": (g_ip_cat @ W_cat.T).float(),
            "sp_unif_pae": (g_unif_cat @ W_cat.T).float(),
            "sp_subA": (g_A_cat @ W_cat.T).float(),
            "sp_subB": (g_B_cat @ W_cat.T).float(),
        }
        for dname, dvec in dirs_p3.items():
            u = F.normalize(dvec.float(), dim=0)
            z_prop = z_a + (0.45 * z_step_scale) * u
            smi_new = decode_one_novel(z_prop, excl_all | {s}, enc, tok, pcat, bcat, cov_L, n_lo, n_hi, seed=50000 + idx_i * 71 + hash(dname) % 997)
            if smi_new is None:
                continue
            z_dec, ok_d = coati_encode(enc, tok, embed_fn, [smi_new], device="cpu")
            if not ok_d:
                continue
            delta_z = z_dec[0].float() - z_a
            tasks.append({
                "part": "P3", "anchor_smi": s, "role": role, "dir": dname, "radius": 0.45,
                "pert_smi": smi_new, "surv_cos": round(float(F.cosine_similarity(delta_z[None], u[None]).item()), 4),
                "realized_step": round(float(delta_z.norm().item()), 4),
                "cos_subA_subB": round(float(F.cosine_similarity(dirs_p3["sp_subA"][None], dirs_p3["sp_subB"][None]).item()), 4),
            })
            seen_smis.add(smi_new)

    uniq_smis = sorted(seen_smis)
    print(f"[FOLDING] Folding {len(uniq_smis)} unique perturbed molecules end-to-end through FULL Boltz-2 (rec=3, steps=25)...", flush=True)
    # Fold in chunks of 32 for steady progress logging
    folded_map: dict[str, dict] = {}
    pae_pert_map: dict[str, np.ndarray] = {}
    ch = engine.worker.conf_model.confidence_module.confidence_heads
    pae_proj = ch.to_pae_inter_logits if ch.use_separate_heads else ch.to_pae_logits
    w_dev, w_dt = next(pae_proj.parameters()).device, next(pae_proj.parameters()).dtype

    for i0 in range(0, len(uniq_smis), 32):
        chunk = uniq_smis[i0 : i0 + 32]
        rows_c = engine.fold_and_capture_batch(chunk, seed=201, obj_name="balanced", c_aff=c_aff)
        for r in rows_c:
            if r.get("ok"):
                s = r["smiles"]
                folded_map[s] = r
                if s in engine.post_cache:
                    with torch.no_grad():
                        p_pl = lab.compute_aggregated_metric(pae_proj(engine.post_cache[s]["z_conf_pl"].unsqueeze(0).to(w_dev, w_dt)).float(), end=32)
                        p_lp = lab.compute_aggregated_metric(pae_proj(engine.post_cache[s]["z_conf_lp"].unsqueeze(0).to(w_dev, w_dt)).float(), end=32)
                        pae_pert_map[s] = (0.5 * (p_pl + p_lp)).squeeze(0).cpu().numpy()
        print(f"  folded {min(len(uniq_smis), i0 + 32)}/{len(uniq_smis)} ({time.time() - t0:.0f}s)", flush=True)

    # Compute exact finite-difference deltas!
    mA = mask_A.numpy() > 0.5
    mB = mask_B.numpy() > 0.5
    records = []
    for tsk in tasks:
        ps = tsk["pert_smi"]
        if ps not in folded_map:
            continue
        r0 = base_by_s[tsk["anchor_smi"]]
        r1 = folded_map[ps]
        rec = dict(tsk)
        rec["dJ"] = round(float(r1["J"] - r0["J"]), 4)
        rec["d_ip"] = round(float(r1["pkt_ipsae"] - r0["pkt_ipsae"]), 4)
        rec["d_ap"] = round(float(r1["aff_prob"] - r0["aff_prob"]), 4)
        rec["d_av"] = round(float(r1["aff_val"] - r0["aff_val"]), 4)
        rec["d_neg_av"] = round(float(-(r1["aff_val"] - r0["aff_val"])), 4)
        rec["d_occ"] = round(float(r1.get("pkt_occ", 1.0) - r0.get("pkt_occ", 1.0)), 4)
        rec["base_J"] = r0["J"]
        rec["pert_J"] = r1["J"]
        if tsk["anchor_smi"] in pae_base_by_s and ps in pae_pert_map:
            dpae = pae_pert_map[ps] - pae_base_by_s[tsk["anchor_smi"]]
            rec["d_pae_A"] = round(float(np.mean(dpae[mA])), 4)
            rec["d_pae_B"] = round(float(np.mean(dpae[mB])), 4)
        records.append(rec)

    # Summarize P2 by direction (all, mid, elite) and P3 spatial double-difference!
    p2_summary: dict[str, Any] = {}
    for dname in ("pos_1hZ", "neg_1hZ", "pos_1hZ_5seed", "orth_rand", "wrong_prot", "const_meanG", "scalar4_raw", "head_ipSAE", "head_aff"):
        sub = [r for r in records if r["part"] == "P2" and r["dir"] == dname]
        if not sub:
            continue
        sub_mid = [r for r in sub if r["role"] == "mid"]
        sub_el = [r for r in sub if r["role"] == "elite"]
        p2_summary[dname] = {
            "n": len(sub),
            "surv_cos": round(float(np.mean([r["surv_cos"] for r in sub])), 4),
            "dJ_mean": round(float(np.mean([r["dJ"] for r in sub])), 4),
            "dJ_pos_frac": round(float(np.mean([r["dJ"] > 0 for r in sub])), 3),
            "d_ip_mean": round(float(np.mean([r["d_ip"] for r in sub])), 4),
            "d_ap_mean": round(float(np.mean([r["d_ap"] for r in sub])), 4),
            "d_neg_av_mean": round(float(np.mean([r["d_neg_av"] for r in sub])), 4),
            "dJ_mid": round(float(np.mean([r["dJ"] for r in sub_mid])), 4) if sub_mid else None,
            "dJ_elite": round(float(np.mean([r["dJ"] for r in sub_el])), 4) if sub_el else None,
            "d_ip_elite": round(float(np.mean([r["d_ip"] for r in sub_el])), 4) if sub_el else None,
        }

    # Global regression of empirical dJ vs linear prediction <g_1hZ, delta_z> across ALL P2 perturbations!
    p2_all = [r for r in records if r["part"] == "P2"]
    x_lin = np.array([r["lin_pred_dL"] for r in p2_all])
    y_emp = np.array([r["dJ"] for r in p2_all])
    lin_corr_p = float(np.corrcoef(x_lin, y_emp)[0, 1]) if len(x_lin) > 3 else float("nan")
    lin_corr_s = lab.spearman_np(x_lin, y_emp)
    sign_acc = float(np.mean(np.sign(x_lin) == np.sign(y_emp)))

    # P3 Spatial summary
    p3_summary: dict[str, Any] = {}
    for dname in ("sp_exact_pae", "sp_unif_pae", "sp_subA", "sp_subB"):
        sub = [r for r in records if r["part"] == "P3" and r["dir"] == dname and "d_pae_A" in r]
        if sub:
            p3_summary[dname] = {
                "n": len(sub),
                "d_ip_mean": round(float(np.mean([r["d_ip"] for r in sub])), 4),
                "d_pae_A": round(float(np.mean([r["d_pae_A"] for r in sub])), 4),
                "d_pae_B": round(float(np.mean([r["d_pae_B"] for r in sub])), 4),
                "cos_subA_subB": round(float(np.mean([r["cos_subA_subB"] for r in sub])), 4),
            }
    double_diff = None
    if "sp_subA" in p3_summary and "sp_subB" in p3_summary:
        # Negative double_diff = targeting sub-pocket A reduces PAE_A more than PAE_B relative to targeting B!
        double_diff = round(
            (p3_summary["sp_subA"]["d_pae_A"] - p3_summary["sp_subA"]["d_pae_B"])
            - (p3_summary["sp_subB"]["d_pae_A"] - p3_summary["sp_subB"]["d_pae_B"]),
            4,
        )

    out = {
        "target": tgt, "wrong_target": wtgt, "n_anchors": M, "radii": args.radii,
        "term_d_1s_vs_5s_cos_mean": round(float(np.mean(term_d_cos)), 4),
        "term_d_1s_vs_5s_cos_std": round(float(np.std(term_d_cos)), 4),
        "linear_transport_vs_fullmodel_fd": {
            "n_total_perts": len(p2_all),
            "pearson_r": round(lin_corr_p, 4),
            "spearman_rho": round(lin_corr_s, 4),
            "sign_accuracy": round(sign_acc, 4),
        },
        "p2_by_direction": p2_summary,
        "p3_spatial": {"subpocket_ab_dist_A": round(ab_dist, 2) if not math.isnan(ab_dist) else None, "double_diff_dPAE": double_diff, "by_dir": p3_summary},
        "records": records,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 95)
    print(f"LIVE FULL-MODEL FINITE-DIFFERENCE PROOF ({tgt.upper()}, n_perts={len(p2_all)}, r_lin={lin_corr_p:.3f}, rho={lin_corr_s:.3f}, sign={sign_acc:.1%})")
    print("=" * 95)
    for k, v in p2_summary.items():
        print(f"  {k:15s}: n={v['n']:2d} surv={v['surv_cos']:+.3f} | dJ={v['dJ_mean']:+.3f} (pos={v['dJ_pos_frac']:.0%}) | d_ip={v['d_ip_mean']:+.3f} d_ap={v['d_ap_mean']:+.3f} d_-av={v['d_neg_av_mean']:+.3f} | mid={v['dJ_mid']} elite={v['dJ_elite']}")
    print(f"\nP3 SPATIAL (AB dist={ab_dist:.2f}A, double_diff_dPAE={double_diff}):", p3_summary)
    print(f"WROTE {args.out_json} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
