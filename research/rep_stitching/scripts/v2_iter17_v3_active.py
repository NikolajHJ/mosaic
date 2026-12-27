#!/usr/bin/env python3
"""Iteration 17+ Unified StitchV3 Active Closed-Loop Pocket-Space Binder Design Runner.

Clean, non-overengineered active runner supporting all 5 research directions under one matched 60-fold budget
(30 shared cold-start seeds + 3 rounds x 10 blind Boltz-2 folds), 100% single-GPU subprocess safe (works on
mypc RTX 4080, DTU HPC exclusive_process GPUs, and RunPod!):

  - View modes:
      * single     : standard Boltz-2 final Pairformer layer [z_pl, s_pkt, s_lig, c_mean]
      * dual_bz_px : side-by-side [Boltz-2 + Protenix Base] views (separate per-view RMS!)
      * multilayer : side-by-side [Pairformer L21 + L42 + L63 + c_mean] (0% extra forward-pass time!)
  - Bridge types:
      * knee_cca    : GenerativeSpace + KneeCCA (smooth knee + 5-fold OOF r_k; gain_mode=mean|gain2|bw)
      * knee_ridge  : GenerativeSpace + KneeRidgeBW (smooth knee Ridge + optional 50k OOF BW)
      * added_prior : METHOD.md §3 K_tgt + b*K_prior on 2-protein pooled s_lig (+ optional full-pocket residual)
      * trres_2prot : 2-protein pooled s_lig prior + target full-pocket residual + 50k OOF BW
      * hour11_seen : hour11.py helper-protein full-pocket SeenByOtherProteins COATI target view
      * legacy_v2   : exact v2_wide_bridges operator (e.g. PlainRidge, CovMatch_BW_wsrc) for matched controls
  - Decode modes:
      * direct_global     : T(U_opt)
      * bank_kalman_match : s0 + T(U_opt) - E[T|s0] with 50k COATI match-score weighted base (top-64 softmax)
      * bank_kalman_top16 : s0 + T(U_opt) - E[T|s0] with mean of top-16 real unpaired 50k COATI bank states
      * multi_anc_k16     : T(U_opt) + alpha * mean_{i in N_16} (Z_i - T(U_i))
      * multi_anc_w32     : T(U_opt) + alpha * sum_{i in N_32} w_i (Z_i - T(U_i)) (rebuilding weights)
      * local_delta_magpres : single-lead local delta with magnitude preservation (Wave 2 baseline)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_extract_wide_anchor_trunks import load_target_meta
from v2_iter11_wide_anchor_active import (
    BOLTZ_PY,
    SimpleRBFGP,
    balanced_objective,
    build_cats,
    coati_encode,
    decode_clean_pool,
    extract_trunks_subprocess,
    fold_batch_boltz2_blind,
    load_coati,
    load_cold_seeds,
    optimize_gp_starts,
    select_anchor_positions,
)
from v2_wide_bridges import (
    _bw_transport_matrix,
    _solve_wsrc_loo_given_gamma,
    compute_anchor_svd,
    fit_bridge,
    fit_pocket_feature_transform,
)
from v2_stitch_v3 import (
    AddedPriorFusion,
    GenerativeSpace,
    KneeCCA,
    KneeRidgeBW,
    MultiRidgeCCA,
    MultiRidgeStackedPrior,
    MultiTableMultiRidgeCCA,
    PlaceAdapter,
    StackedKneeCCA,
    extract_single_dict_views,
    extract_trunk_views,
)

from v2_resident_client import ResidentWorkerClient

PROTENIX_PY = Path(os.environ.get("APTS_PROTENIX_PY", "/opt/venv-protenix/bin/python"))
CHAI1_PY = Path(os.environ.get("APTS_CHAI1_PY", "/opt/venv-chai1/bin/python"))
MSA_DIR = Path(os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
CHAI_MSA_DIR = Path(os.environ.get("APTS_CHAI_MSA_DIR", "/opt/rep_stitching_20261220/msas_chai"))


# ---------------------------------------------------------------------------
# Multi-Layer & Protenix Trunk Extractors (Resident Workers or Subprocess Fallback)
# ---------------------------------------------------------------------------

def extract_ml3_trunks_subprocess(target: str, trunk_mode: str, smis: list[str], cache_pt: Path, work_dir: Path, layers: list[int], msa_dir: str = "", boltz_worker=None) -> dict:
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False) if cache_pt.exists() else {}
    req_layers = [int(li) for li in layers]
    todo = [s for s in smis if s not in cache or not all(li in cache[s].get("layers", {}) for li in req_layers)]
    if todo:
        ext_layers = sorted(set(req_layers) | {21, 42, 63})
        if boltz_worker is not None:
            msa_path = None
            if msa_dir:
                cand = Path(msa_dir) / f"{target.lower()}.a3m"
                if cand.exists() and cand.stat().st_size > 100:
                    msa_path = str(cand.resolve())
                else:
                    raise FileNotFoundError(f"msa_dir specified but missing {cand}")
            boltz_worker.call({
                "cmd": "ml3_trunks",
                "target": target,
                "trunk_mode": trunk_mode,
                "smiles": todo,
                "layers": ext_layers,
                "msa_path": msa_path,
                "cache_pt": str(cache_pt),
                "rec": 0,
            }, timeout=1200.0)
            cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
            return cache
        req_p = work_dir / f"ml3req_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        req_p.write_text(json.dumps(todo))
        cmd = [
            str(BOLTZ_PY), "-u", str(HERE / "v2_extract_multilayer_trunks.py"),
            "--mode", "single-cache", "--target", target, "--trunk-mode", trunk_mode,
            "--layers", *[str(l) for l in ext_layers],
            "--smiles-in", str(req_p), "--cache-pt", str(cache_pt),
        ]
        if msa_dir:
            cmd.extend(["--msa-dir", str(msa_dir)])
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=900)
        req_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"v2_extract_multilayer_trunks single-cache failed (rc={proc.returncode}):\n{proc.stderr[-600:]}")
        cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return cache


def extract_px_trunks_subprocess(target: str, smis: list[str], cache_pt: Path, work_dir: Path, n_cycle: int = 1, layers: Optional[list[int]] = None, px_worker=None, msa_dir: str = "") -> dict:
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False) if cache_pt.exists() else {}
    req_px_layers = [int(li) for li in layers] if layers else []
    todo = [s for s in smis if s not in cache or (req_px_layers and not all(li in cache[s].get("layers", {}) for li in req_px_layers))]
    if todo:
        use_msa_dir = str(msa_dir or MSA_DIR)
        if px_worker is not None:
            px_worker.call({
                "cmd": "trunks",
                "target": target,
                "smiles": todo,
                "n_cycle": int(n_cycle),
                "seed": 17,
                "layers": [int(x) for x in layers] if layers else [],
                "msa_dir": use_msa_dir,
                "cache_pt": str(cache_pt),
            }, timeout=1200.0)
            cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
            return cache
        req_p = work_dir / f"pxreq_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        req_p.write_text(json.dumps(todo))
        cmd = [
            str(PROTENIX_PY), "-u", str(HERE / "v2_extract_wide_protenix_trunks.py"),
            "--mode", "single-cache", "--target", target, "--n-cycle", str(n_cycle),
            "--msa-dir", use_msa_dir, "--smiles-in", str(req_p), "--cache-pt", str(cache_pt),
        ]
        if layers:
            cmd.extend(["--layers", *[str(int(x)) for x in layers]])
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1200)
        req_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Protenix trunk helper failed (rc={proc.returncode}):\n{proc.stderr[-600:]}")
        cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return cache


def extract_chai1_trunks_subprocess(target: str, smis: list[str], cache_pt: Path, work_dir: Path, n_recycles: int = 1, chai1_worker=None) -> dict:
    cache = torch.load(cache_pt, map_location="cpu", weights_only=False) if cache_pt.exists() else {}
    todo = [s for s in smis if s not in cache]
    if todo:
        if chai1_worker is not None:
            chai1_worker.call({
                "cmd": "trunks",
                "target": target,
                "smiles": todo,
                "n_recycles": int(n_recycles),
                "msa_dir": str(CHAI_MSA_DIR),
                "cache_pt": str(cache_pt),
            }, timeout=1800.0)
            cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
            return cache
        req_p = work_dir / f"chreq_{hashlib.md5((''.join(todo)).encode()).hexdigest()[:10]}.json"
        req_p.write_text(json.dumps(todo))
        cmd = [
            str(CHAI1_PY), "-u", str(HERE / "v2_extract_chai1_trunks.py"),
            "--mode", "single-cache", "--target", target, "--n-recycles", str(n_recycles),
            "--msa-dir", str(CHAI_MSA_DIR), "--smiles-in", str(req_p), "--cache-pt", str(cache_pt),
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
        req_p.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Chai-1 trunk helper failed (rc={proc.returncode}):\n{proc.stderr[-600:]}")
        cache = torch.load(cache_pt, map_location="cpu", weights_only=False)
    return cache


def extract_chai1_views(trunks: dict, pos: list[int]) -> list[torch.Tensor]:
    return [trunks[k][pos].float() for k in ("z_pl", "z_lp", "z_ll", "s_lig", "z_mean") if k in trunks]


def extract_chai1_single_views(d: dict) -> list[torch.Tensor]:
    return [torch.as_tensor(d[k], dtype=torch.float32).reshape(1, -1) for k in ("z_pl", "z_lp", "z_ll", "s_lig", "z_mean") if k in d]


def extract_ml3_views(trunks: dict, pos: list[int], layer_indices: list[int], include_c_mean: bool = True) -> list[torch.Tensor]:
    """Concatenate multi-layer Pairformer blocks as separate views (per-view RMS in GenerativeSpace!)."""
    views = []
    for li in layer_indices:
        ld = trunks["layers"][li]
        views.extend([ld["z_pl"][pos].float(), ld["s_pkt"][pos].float(), ld["s_lig"][pos].float()])
    if include_c_mean and "c_mean" in trunks:
        cm = trunks["c_mean"][pos].float().reshape(-1, 1)
        if float((cm - cm.mean()).pow(2).mean().item()) > 1e-12:
            views.append(cm)
    return views


def extract_ml3_single_views(d: dict, layer_indices: list[int], include_c_mean: bool = True) -> list[torch.Tensor]:
    views = []
    for li in layer_indices:
        ld = d["layers"][li]
        views.extend([
            torch.as_tensor(ld["z_pl"], dtype=torch.float32).reshape(1, -1),
            torch.as_tensor(ld["s_pkt"], dtype=torch.float32).reshape(1, -1),
            torch.as_tensor(ld["s_lig"], dtype=torch.float32).reshape(1, -1),
        ])
    if include_c_mean and "c_mean" in d:
        views.append(torch.tensor([[float(d["c_mean"])]], dtype=torch.float32))
    return views


# ---------------------------------------------------------------------------
# Unified Arm Model Wrapper (maps raw RMS-scaled concat feature U -> COATI Z!)
# ---------------------------------------------------------------------------

class UnifiedStitchModel:
    """Wraps any StitchV3 or legacy bridge behind a uniform interface operating on RMS-scaled raw views `U_cat`:
      - `views_to_u(views)`          -> [B, D_cat] RMS-scaled feature vector for SimpleRBFGP
      - `predict_direct(U_cat)`      -> [B, 256] direct linear/CCA COATI prediction
      - `decode_targets(U_opt, U_anc, Z_anc, dZ_chem, ...)` -> proposal Z tensor [M, 256]
      - `ellipsoid_linear_params()`  -> optional (W, mx, my) for ellipsoid_multi GP ascent!
    """

    def __init__(
        self,
        arm_cfg: dict,
        trunks: dict,
        bank: dict,
        trunks_px: Optional[dict] = None,
        helper_trunks: Optional[list[tuple[str, dict, int]]] = None,
        helper_px_trunks: Optional[dict[str, tuple[dict, int]]] = None,
        fit_device: Optional[torch.device] = None,
        trunks_chai1: Optional[dict] = None,
    ):
        dev = fit_device or torch.device("cpu")
        self.cfg = arm_cfg
        self.bridge_type = str(arm_cfg["bridge_type"])
        self.view_mode = str(arm_cfg.get("view_mode", "single"))
        self.decode_mode = str(arm_cfg.get("decode_mode", "direct_global"))
        self.gain_mode = str(arm_cfg.get("gain_mode", "gain2"))
        self.apply_fresh = bool(arm_cfg.get("apply_fresh", True))
        self.allow_read_search = bool(arm_cfg.get("allow_read_search", True))
        self.n_a = int(arm_cfg["n_anchors"])
        self.dim_mode = str(arm_cfg.get("dim_mode", "full_raw"))
        self.layers = [int(x) for x in arm_cfg.get("layers", [21, 42, 63])]
        self.px_layers = [int(x) for x in arm_cfg.get("px_layers", [15, 31, 47])]
        self.kalman_alpha = float(arm_cfg.get("kalman_alpha", 1.0))
        self.kalman_mode = str(arm_cfg.get("kalman_mode", "linear"))
        self.softmax_temp = arm_cfg.get("softmax_temp", None)
        self.min_keff = float(arm_cfg.get("min_keff", 0.0))
        self.mask_folded_bank = bool(arm_cfg.get("mask_folded_bank", True))
        self.y_damping = str(arm_cfg.get("y_damping", "exact"))
        self.y_var_keep = arm_cfg.get("y_var_keep", None)
        self.y_least = float(arm_cfg.get("y_least", 1e-6))
        self.use_full_bank = bool(arm_cfg.get("use_full_bank", False))
        self.bank_max_n = arm_cfg.get("bank_max_n", None)
        self.interleave_props = bool(arm_cfg.get("interleave_props", False))
        self.meta: dict = {}

        Z_50k = bank["Z_50k"].float()
        _r_orig = Z_50k.norm(dim=1)
        _r_cent = (Z_50k - bank["mu_coati"].float().reshape(1, -1)).norm(dim=1)
        self.y_shell_r0 = float(_r_orig.mean().item())
        self.y_centered_r0 = float(_r_cent.mean().item())
        self.y_shell_cv_origin = float((_r_orig.std() / _r_orig.mean().clamp_min(1e-6)).item())
        self.y_shell_cv_centered = float((_r_cent.std() / _r_cent.mean().clamp_min(1e-6)).item())
        # Generator-agnostic intrinsic sphere center: pick whichever shell (origin vs mean) is tighter in CV!
        self.y_sphere_is_origin = bool(self.y_shell_cv_origin < self.y_shell_cv_centered)
        if self.use_full_bank:
            self.Z_bank_raw = Z_50k
            self.bank_smiles = list(bank["smiles"]) if "smiles" in bank else []
        else:
            strict_mask = bank["strict_clean"].bool()
            self.Z_bank_raw = Z_50k[strict_mask]
            self.bank_smiles = [bank["smiles"][i] for i in range(len(bank["smiles"])) if bool(strict_mask[i])] if "smiles" in bank else []
        if self.bank_max_n is not None and int(self.bank_max_n) > 0 and int(self.bank_max_n) < len(self.Z_bank_raw):
            bn = int(self.bank_max_n)
            self.Z_bank_raw = self.Z_bank_raw[:bn]
            if self.bank_smiles:
                self.bank_smiles = self.bank_smiles[:bn]
        mu_coati = bank["mu_coati"].double()
        Sigma_coati = bank["Sigma_coati"].double()
        self.mu_coati = mu_coati
        self.Sigma_coati = Sigma_coati
        # Smooth generator-agnostic active-subspace projector P_act = V diag(lam / (lam + 1e-3 * mean(lam))) V^T (zero hard cutoff!)
        _ey, _Vy = torch.linalg.eigh(0.5 * (Sigma_coati + Sigma_coati.T))
        _ey = _ey.clamp_min(0.0)
        _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
        self.P_act_y = ((_Vy * _wy[None, :]) @ _Vy.T).float()

        # Build exact unpaired generator Space on fit_device (supports 256-d COATI, 512-d CDDD, 256-d LOL-BO!)
        self.Y_space = GenerativeSpace(
            [Z_50k], cap=int(Z_50k.shape[1]), least=self.y_least, var_keep=self.y_var_keep, view_scale_mode="per_coord",
            compute_fresh=False, compute_even=False, device=dev,
        )
        self.B_bank_sp = self.Y_space.transform([self.Z_bank_raw], apply_fresh=False)
        B_50k_sp = self.Y_space.transform([Z_50k], apply_fresh=False)

        ok = trunks["ok_mask"].numpy()
        bidx_all = trunks["bank_indices"]

        # Select anchors according to view_mode
        # Avoid leaking final-layer distogram c_mean into intermediate-only layer ablations (e.g. [42] or [31])
        # and record exact fit-time c_mean flags so query-time _rows_to_u mirrors fit-time views identically.
        bz_want_cm = bool(arm_cfg.get("include_c_mean", (63 in self.layers) or (self.view_mode not in ("multilayer", "dual_ml3_px", "dual_ml3_pxml3", "tri_ml3_px_chai1"))))
        px_want_cm = bool(arm_cfg.get("include_c_mean", (47 in self.px_layers) or (self.view_mode not in ("dual_ml3_pxml3", "tri_ml3_px_chai1"))))
        self.bz_has_cmean = False
        self.px_has_cmean = False
        pos_px = None
        n_bz_views = 0
        if self.view_mode in ("dual_bz_px", "dual_ml3_px", "dual_ml3_pxml3"):
            assert trunks_px is not None, f"{self.view_mode} requires --trunks-px-pt"
            ok_px = trunks_px["ok_mask"].numpy()
            smi2bz = {s: i for i, s in enumerate(trunks["smiles"]) if ok[i]}
            pairs = [(smi2bz[trunks_px["smiles"][p]], p) for p in trunks_px["rand_10k_union_pos"] if ok_px[p] and trunks_px["smiles"][p] in smi2bz]
            pairs = pairs[: self.n_a]
            pbz = [a for a, _ in pairs]
            ppx = [b for _, b in pairs]
            tr_bidx = [trunks_px["bank_indices"][b] for b in ppx]
            v_bz = extract_ml3_views(trunks, pbz, self.layers, include_c_mean=bz_want_cm) if self.view_mode in ("dual_ml3_px", "dual_ml3_pxml3") else extract_trunk_views(trunks, pbz, include_c_mean=True)
            v_px = extract_ml3_views(trunks_px, ppx, self.px_layers, include_c_mean=px_want_cm) if self.view_mode == "dual_ml3_pxml3" else extract_trunk_views(trunks_px, ppx, include_c_mean=True)
            self.bz_has_cmean = (len(v_bz) > 3 * len(self.layers)) if self.view_mode in ("dual_ml3_px", "dual_ml3_pxml3") else (len(v_bz) > 3)
            self.px_has_cmean = (len(v_px) > 3 * len(self.px_layers)) if self.view_mode == "dual_ml3_pxml3" else (len(v_px) > 3)
            v_tr = v_bz + v_px
            n_bz_views = len(v_bz)
            n_px_views = len(v_px)
            pos = pbz
            pos_px = ppx
        elif self.view_mode == "chai1":
            ch_src = trunks_chai1 if trunks_chai1 is not None else trunks
            ok_ch = ch_src["ok_mask"].numpy()
            pool_ch = [p for p in ch_src.get("rand_10k_union_pos", list(range(len(ch_src["smiles"])))) if ok_ch[p]]
            pos = pool_ch[: self.n_a]
            tr_bidx = [ch_src["bank_indices"][p] for p in pos]
            v_tr = extract_chai1_views(ch_src, pos)
        elif self.view_mode == "tri_ml3_px_chai1":
            assert trunks_px is not None and trunks_chai1 is not None, "tri_ml3_px_chai1 requires --trunks-px-pt and --trunks-chai1-pt"
            ok_px = trunks_px["ok_mask"].numpy()
            ok_ch = trunks_chai1["ok_mask"].numpy()
            smi2bz = {s: i for i, s in enumerate(trunks["smiles"]) if ok[i]}
            smi2px = {s: i for i, s in enumerate(trunks_px["smiles"]) if ok_px[i]}
            tri = [
                (smi2bz[trunks_chai1["smiles"][p]], smi2px[trunks_chai1["smiles"][p]], p)
                for p in trunks_chai1.get("rand_10k_union_pos", list(range(len(trunks_chai1["smiles"]))))
                if ok_ch[p] and trunks_chai1["smiles"][p] in smi2bz and trunks_chai1["smiles"][p] in smi2px
            ][: self.n_a]
            pbz, ppx, pch = [a for a, _, _ in tri], [b for _, b, _ in tri], [c for _, _, c in tri]
            tr_bidx = [trunks_chai1["bank_indices"][c] for c in pch]
            v_bz = extract_ml3_views(trunks, pbz, self.layers, include_c_mean=bz_want_cm)
            v_px = extract_ml3_views(trunks_px, ppx, self.px_layers, include_c_mean=px_want_cm) if "layers" in trunks_px else extract_trunk_views(trunks_px, ppx, include_c_mean=True)
            v_ch = extract_chai1_views(trunks_chai1, pch)
            self.bz_has_cmean = (len(v_bz) > 3 * len(self.layers))
            self.px_has_cmean = (len(v_px) > 3 * len(self.px_layers)) if "layers" in trunks_px else (len(v_px) > 3)
            v_tr = v_bz + v_px + v_ch
            n_bz_views = len(v_bz)
            n_px_views = len(v_px)
            pos = pbz
            pos_px = ppx
        elif self.view_mode == "multilayer":
            pos = select_anchor_positions(trunks, "rand", self.n_a)
            tr_bidx = [bidx_all[p] for p in pos]
            v_tr = extract_ml3_views(trunks, pos, self.layers, include_c_mean=bz_want_cm)
            self.bz_has_cmean = (len(v_tr) > 3 * len(self.layers))
        else:
            pos = select_anchor_positions(trunks, "rand", self.n_a)
            tr_bidx = [bidx_all[p] for p in pos]
            v_tr = extract_trunk_views(trunks, pos, include_c_mean=True)
            self.bz_has_cmean = (len(v_tr) > 3)

        self.Y_tr = Z_50k[tr_bidx].to(dev)
        B_tr_sp = B_50k_sp[tr_bidx].to(dev)
        self.pos = pos

        # Fit unified bridge!
        if self.bridge_type == "legacy_v2":
            op_name = str(arm_cfg.get("operator", "PlainRidge"))
            self.tfm_legacy = fit_pocket_feature_transform(
                trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos],
                dim_mode=self.dim_mode, device=dev,
            )
            U_tr = self.tfm_legacy.transform_blocks(trunks["z_pl"][pos], trunks["s_pkt"][pos], trunks["s_lig"][pos], trunks["c_mean"][pos])
            svd = compute_anchor_svd(U_tr)
            self.br_legacy = fit_bridge(op_name, U_tr, self.Y_tr, svd=svd, mu_coati=mu_coati, Sigma_coati=Sigma_coati)
            self.meta = dict(self.br_legacy.meta)
            self.X_sp = None
            return

        if self.bridge_type == "multitable_cca":
            tg = str(arm_cfg.get("table_groups", "layers"))
            g_names: list[str] = []
            g_idxs: list[list[int]] = []
            if self.view_mode == "multilayer":
                for j, li in enumerate(self.layers):
                    idxs_l = [3 * j, 3 * j + 1, 3 * j + 2]
                    if j == len(self.layers) - 1 and len(v_tr) > 3 * len(self.layers):
                        idxs_l.extend(range(3 * len(self.layers), len(v_tr)))
                    g_names.append(f"Bz{li}")
                    g_idxs.append(idxs_l)
            elif self.view_mode in ("dual_bz_px", "dual_ml3_px", "dual_ml3_pxml3"):
                if tg == "models":
                    g_names = ["Bz", "Px"]
                    g_idxs = [list(range(0, n_bz_views)), list(range(n_bz_views, len(v_tr)))]
                else:
                    if self.view_mode in ("dual_ml3_px", "dual_ml3_pxml3"):
                        for j, li in enumerate(self.layers):
                            idxs_l = [3 * j, 3 * j + 1, 3 * j + 2]
                            if j == len(self.layers) - 1 and n_bz_views > 3 * len(self.layers):
                                idxs_l.extend(range(3 * len(self.layers), n_bz_views))
                            g_names.append(f"Bz{li}")
                            g_idxs.append(idxs_l)
                    else:
                        g_names.append("Bz")
                        g_idxs.append(list(range(0, n_bz_views)))
                    if self.view_mode == "dual_ml3_pxml3" and n_px_views >= 3 * len(self.px_layers):
                        for j, li in enumerate(self.px_layers):
                            base = n_bz_views + 3 * j
                            idxs_l = [base, base + 1, base + 2]
                            if j == len(self.px_layers) - 1 and len(v_tr) > n_bz_views + 3 * len(self.px_layers):
                                idxs_l.extend(range(n_bz_views + 3 * len(self.px_layers), len(v_tr)))
                            g_names.append(f"Px{li}")
                            g_idxs.append(idxs_l)
                    else:
                        g_names.append("Px")
                        g_idxs.append(list(range(n_bz_views, len(v_tr))))
            elif self.view_mode == "tri_ml3_px_chai1":
                ch_off = n_bz_views + n_px_views
                if tg == "models":
                    g_names = ["Bz", "Px", "Ch1"]
                    g_idxs = [
                        list(range(0, n_bz_views)),
                        list(range(n_bz_views, ch_off)),
                        list(range(ch_off, len(v_tr))),
                    ]
                else:
                    for j, li in enumerate(self.layers):
                        idxs_l = [3 * j, 3 * j + 1, 3 * j + 2]
                        if j == len(self.layers) - 1 and n_bz_views > 3 * len(self.layers):
                            idxs_l.extend(range(3 * len(self.layers), n_bz_views))
                        g_names.append(f"Bz{li}")
                        g_idxs.append(idxs_l)
                    if "layers" in trunks_px and n_px_views >= 3 * len(self.px_layers):
                        for j, li in enumerate(self.px_layers):
                            base = n_bz_views + 3 * j
                            idxs_l = [base, base + 1, base + 2]
                            if j == len(self.px_layers) - 1 and ch_off > n_bz_views + 3 * len(self.px_layers):
                                idxs_l.extend(range(n_bz_views + 3 * len(self.px_layers), ch_off))
                            g_names.append(f"Px{li}")
                            g_idxs.append(idxs_l)
                    else:
                        g_names.append("Px")
                        g_idxs.append(list(range(n_bz_views, ch_off)))
                    g_names.append("Ch1")
                    g_idxs.append(list(range(ch_off, len(v_tr))))
            else:
                g_names = ["All"]
                g_idxs = [list(range(len(v_tr)))]

            self.stack_view_dims = [int(v.shape[1]) for v in v_tr]
            self.stack_view_sizes = []
            for v in v_tr:
                vd = v.to(dev, torch.float64)
                vc = vd - vd.mean(0, keepdim=True)
                sc = float(vc.pow(2).sum(1).mean().sqrt().item())
                if v.shape[1] == 1:
                    sc = sc * 4.0
                self.stack_view_sizes.append(max(sc, 1e-6))
            self.stack_view_offs = []
            cur_off = 0
            for d_v in self.stack_view_dims:
                self.stack_view_offs.append(cur_off)
                cur_off += d_v
            self.stack_group_idxs = g_idxs

            cap_per = int(arm_cfg.get("cap", min(2048, self.n_a - 1)))
            xss, As_tr = [], []
            for idxs in g_idxs:
                gv = [v_tr[k] for k in idxs]
                c_m = min(cap_per, self.n_a - 1, sum(int(x.shape[1]) for x in gv))
                xs_m = GenerativeSpace(
                    gv, cap=c_m, view_scale_mode="per_block",
                    compute_fresh=self.apply_fresh, compute_even=self.allow_read_search,
                    device=dev,
                )
                xss.append(xs_m)
                As_tr.append(xs_m.transform(gv, apply_fresh=False))
            self.mtcca = MultiTableMultiRidgeCCA(
                g_names, xss, self.Y_space, As_tr, B_tr_sp,
                y_damping=self.y_damping,
                allow_read_search=self.allow_read_search,
                l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                cx_grid=arm_cfg.get("cx_grid", None),
                cy_grid=arm_cfg.get("cy_grid", None),
                simplex_weights=bool(arm_cfg.get("simplex_weights", False)),
                use_tx_knee=bool(arm_cfg.get("use_tx_knee", True)),
                adaptive_rcap=bool(arm_cfg.get("adaptive_rcap", True)),
            )
            self.X_sp = None
            self.meta = {
                "bridge": "multitable_cca",
                "table_groups": tg,
                "n_tables": len(g_names),
                "table_weights": self.mtcca.table_weights,
                "simplex_weights": self.mtcca.simplex_weights,
                "use_tx_knee": self.mtcca.use_tx_knee,
                "adaptive_rcap": self.mtcca.adaptive_rcap,
                "r_cap": round(self.mtcca.r_cap, 4),
                "y_damping": self.y_damping,
                "y_dims": int(self.Y_space.V.shape[1]),
                "n_active": len(self.mtcca.active_weights),
                "a_sum": round(self.mtcca.a_sum, 4),
                "top_weights": self.mtcca.active_weights[:6],
                "w_norm2_mean": round(self.mtcca.operator_spectral_norm("mean"), 2),
                "oof_cond_nll": round(self.mtcca.oof_cond_nll, 3),
                "oof_mse": round(self.mtcca.oof_mse, 4),
            }
            return

        if self.bridge_type == "stacked_cca":
            sg = str(arm_cfg.get("stack_groups", "dual"))
            if sg == "dual":
                assert self.view_mode in ("dual_bz_px", "dual_ml3_px"), "stack_groups=dual requires dual view_mode"
                n_bz_actual = len(v_bz)
                g_names = ["BZ_ML3" if self.view_mode == "dual_ml3_px" else "BZ", "PX_Base"]
                g_idxs = [list(range(0, n_bz_actual)), list(range(n_bz_actual, len(v_tr)))]
            elif sg == "layers":
                assert self.view_mode == "multilayer", "stack_groups=layers requires multilayer view_mode"
                g_names = [f"L{li}" for li in self.layers]
                g_idxs = [[3 * j, 3 * j + 1, 3 * j + 2] for j in range(len(self.layers))]
            elif sg == "blocks":
                assert self.view_mode == "multilayer", "stack_groups=blocks requires multilayer view_mode"
                g_names = ["s_lig", "s_pkt", "z_pl"]
                g_idxs = [
                    [3 * j + 2 for j in range(len(self.layers))],
                    [3 * j + 1 for j in range(len(self.layers))],
                    [3 * j for j in range(len(self.layers))],
                ]
            elif sg == "lig_vs_ctx":
                if self.view_mode == "multilayer":
                    g_names = ["s_lig", "z_pl+s_pkt"]
                    g_idxs = [
                        [3 * j + 2 for j in range(len(self.layers))],
                        [idx for j in range(len(self.layers)) for idx in (3 * j, 3 * j + 1)],
                    ]
                else:
                    g_names = ["s_lig", "z_pl+s_pkt"]
                    g_idxs = [[2], [0, 1]]
            elif sg == "dual_blocks":
                assert self.view_mode == "dual_ml3_px", "stack_groups=dual_blocks requires dual_ml3_px"
                n_bz_actual = len(v_bz)
                g_names = ["BZ_slig", "BZ_ctx", "PX_slig", "PX_ctx"]
                g_idxs = [
                    [3 * j + 2 for j in range(len(self.layers))],
                    [idx for j in range(len(self.layers)) for idx in (3 * j, 3 * j + 1)],
                    [n_bz_actual + 2],
                    [n_bz_actual, n_bz_actual + 1],
                ]
            elif sg == "dual_6blk":
                assert self.view_mode == "dual_ml3_px", "stack_groups=dual_6blk requires dual_ml3_px"
                n_bz_actual = len(v_bz)
                g_names = ["BZ_slig", "BZ_spkt", "BZ_zpl", "PX_slig", "PX_spkt", "PX_zpl"]
                g_idxs = [
                    [3 * j + 2 for j in range(len(self.layers))],
                    [3 * j + 1 for j in range(len(self.layers))],
                    [3 * j for j in range(len(self.layers))],
                    [n_bz_actual + 2],
                    [n_bz_actual + 1],
                    [n_bz_actual],
                ]
            else:
                raise ValueError(f"Unknown stack_groups: {sg}")

            self.stack_view_dims = [int(v.shape[1]) for v in v_tr]
            self.stack_view_sizes = []
            for v in v_tr:
                vd = v.to(dev, torch.float64)
                vc = vd - vd.mean(0, keepdim=True)
                sc = float(vc.pow(2).sum(1).mean().sqrt().item())
                if v.shape[1] == 1:
                    sc = sc * 4.0
                self.stack_view_sizes.append(max(sc, 1e-6))
            self.stack_view_offs = []
            cur_off = 0
            for d_v in self.stack_view_dims:
                self.stack_view_offs.append(cur_off)
                cur_off += d_v
            self.stack_group_idxs = g_idxs

            cap_per = int(arm_cfg.get("cap", min(2048, self.n_a - 1)))
            xss, As_tr = [], []
            for idxs in g_idxs:
                gv = [v_tr[k] for k in idxs]
                c_m = min(cap_per, self.n_a - 1, sum(int(x.shape[1]) for x in gv))
                xs_m = GenerativeSpace(
                    gv, cap=c_m, view_scale_mode="per_block",
                    compute_fresh=self.apply_fresh, compute_even=self.allow_read_search,
                    device=dev,
                )
                xss.append(xs_m)
                As_tr.append(xs_m.transform(gv, apply_fresh=False))
            self.stacked_cca = StackedKneeCCA(
                g_names, xss, self.Y_space, As_tr, B_tr_sp,
                allow_read_search=self.allow_read_search,
                cv_metric=str(arm_cfg.get("cv_metric", "prob")),
                B_strangers_sp=self.B_bank_sp,
            )
            bk_info = self.stacked_cca.fit_bank_softmax_temp(self.B_bank_sp)
            self.X_sp = None
            self.meta = {
                "stack_groups": sg,
                "weights": {k: round(float(w), 3) for k, w in zip(self.stacked_cca.group_names, self.stacked_cca.weights)},
                "kalman_alphas": {k: round(float(a), 3) for k, a in zip(self.stacked_cca.group_names, self.stacked_cca.kalman_alphas)},
                "alone_probs": self.stacked_cca.alone_probs,
                "oof_prob": round(self.stacked_cca.oof_prob, 4),
                "oof_mse": round(self.stacked_cca.oof_mse, 4),
                **bk_info,
            }
            return

        cap = int(arm_cfg.get("cap", min(2048, self.n_a - 1)))
        self.X_sp = GenerativeSpace(
            v_tr, cap=cap, view_scale_mode="per_block",
            compute_fresh=self.apply_fresh, compute_even=self.allow_read_search,
            device=dev,
        )
        self.A_tr_sp = self.X_sp.transform(v_tr, apply_fresh=False)

        if self.bridge_type == "knee_cca":
            self.kcca = KneeCCA(
                self.X_sp, self.Y_space, self.A_tr_sp, B_tr_sp,
                y_exact_pop=(self.y_damping == "exact"),
                y_damping=self.y_damping,
                allow_read_search=self.allow_read_search,
                cv_metric=str(arm_cfg.get("cv_metric", "prob")),
            )
            bk_info = self.kcca.fit_bank_softmax_temp(self.B_bank_sp)
            self.meta = {
                "set": [str(x) for x in self.kcca.best_set],
                "read_x": self.kcca.read_x,
                "cv_metric": str(arm_cfg.get("cv_metric", "prob")),
                "y_damping": self.y_damping,
                "y_dims": int(self.Y_space.V.shape[1]),
                "bank_n": int(len(self.Z_bank_raw)),
                "n_dirs": int(len(self.kcca.r)),
                "top5_r": [round(float(x), 3) for x in self.kcca.r[:5]],
                "w_norm2": round(self.kcca.operator_spectral_norm(self.gain_mode), 2),
                "temp": self.kcca.temp,
                "oof_prob": round(self.kcca.oof_prob, 4),
                "oof_loss": round(getattr(self.kcca, "oof_loss", float("nan")), 4),
                "oof_cond_nll": round(getattr(self.kcca, "oof_cond_nll", float("nan")), 3),
                "oof_mse": round(self.kcca.oof_mse, 4),
                **bk_info,
            }
            return

        if self.bridge_type == "multiridge_cca":
            self.mrcca = MultiRidgeCCA(
                self.X_sp, self.Y_space, self.A_tr_sp, B_tr_sp,
                y_damping=self.y_damping,
                allow_read_search=self.allow_read_search,
                l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                cx_grid=arm_cfg.get("cx_grid", None),
                cy_grid=arm_cfg.get("cy_grid", None),
                weight_mode=str(arm_cfg.get("weight_mode", "joint_nll")),
                B_strangers_sp=self.B_bank_sp,
                simplex_weights=bool(arm_cfg.get("simplex_weights", True)),
                use_tx_knee=bool(arm_cfg.get("use_tx_knee", True)),
                adaptive_rcap=bool(arm_cfg.get("adaptive_rcap", False)),
                use_near=bool(arm_cfg.get("use_near", False)),
                near_k=int(arm_cfg.get("near_k", 256)),
                near_asked=int(arm_cfg.get("near_asked", 600)),
            )
            self.meta = {
                "bridge": "multiridge_cca",
                "weight_mode": self.mrcca.weight_mode,
                "simplex_weights": self.mrcca.simplex_weights,
                "use_tx_knee": self.mrcca.use_tx_knee,
                "adaptive_rcap": self.mrcca.adaptive_rcap,
                "r_cap": round(self.mrcca.r_cap, 4),
                "use_near": self.mrcca.use_near,
                "near_enabled": self.mrcca.near_enabled,
                "near_told": round(self.mrcca.near_told, 4),
                "near_at": self.mrcca.near_at,
                "y_damping": self.y_damping,
                "y_dims": int(self.Y_space.V.shape[1]),
                "n_active": len(self.mrcca.active_weights),
                "a_sum": round(self.mrcca.a_sum, 4),
                "raw_w_sum": round(getattr(self.mrcca, "raw_w_sum", self.mrcca.a_sum), 4),
                "oof_joint_loss": round(getattr(self.mrcca, "oof_joint_loss", float("nan")), 4),
                "top_weights": self.mrcca.active_weights[:5],
                "w_norm2_mean": round(self.mrcca.operator_spectral_norm("mean"), 2),
                "w_norm2_gain2": round(self.mrcca.operator_spectral_norm("gain2"), 2),
                "oof_cond_nll": round(self.mrcca.oof_cond_nll, 3),
                "oof_mse": round(self.mrcca.oof_mse, 4),
            }
            return

        if self.bridge_type == "knee_ridge":
            use_bw = bool(arm_cfg.get("use_bw", True))
            self.use_bw = use_bw
            self.kridge = KneeRidgeBW(
                self.X_sp, self.A_tr_sp, self.Y_tr, Sigma_coati.to(dev),
                with_bw=use_bw, allow_read_search=self.allow_read_search,
            )
            self.meta = {
                "t": str(self.kridge.t_best),
                "c": self.kridge.c_best,
                "read_x": self.kridge.read_x,
                "use_bw": use_bw,
                "w_norm2": round(self.kridge.operator_spectral_norm(use_bw), 2),
                "oof_mse": round(self.kridge.oof_mse, 4),
            }
            return

        if self.bridge_type in ("added_prior", "pooled_cov_prior", "stacked_pooled_cov", "multiridge_stacked_prior", "zeroshot_prior", "trres_2prot", "hour11_seen"):
            assert helper_trunks and len(helper_trunks) >= 1, f"{self.bridge_type} requires helper trunks!"
            tgt_smis = {trunks["smiles"][p] for p in pos}
            val_smis = {trunks["smiles"][p] for p in trunks["val_500_union_pos"] if ok[p]}
            excl = tgt_smis | val_smis

            prior_feat = str(arm_cfg.get("prior_feat", "slig"))
            self.prior_feat = prior_feat
            is_dual_zmean = (prior_feat == "dual_zmean")
            use_ml3_h = (self.view_mode == "multilayer") or is_dual_zmean
            if is_dual_zmean:
                assert self.view_mode == "dual_ml3_pxml3" and trunks_px is not None and helper_px_trunks, (
                    "prior_feat=dual_zmean requires view_mode=dual_ml3_pxml3, --trunks-px-pt, and --helper-px-trunks"
                )
                sl_layer_lists = [[] for _ in range(len(self.layers) + len(self.px_layers))]
            else:
                sl_layer_lists = [[] for _ in (self.layers if use_ml3_h else [0])]
            b_chunks = []
            helper_per_prot = []
            helper_full_ccas = []
            def _extract_prior_feat(src_dict: dict, idx_pos: list[int]) -> torch.Tensor:
                if prior_feat in ("zmean", "dual_zmean"):
                    zp = src_dict["z_pl"][idx_pos].float()
                    k_pkt = zp.shape[1] // 256
                    return zp.reshape(len(idx_pos), k_pkt, 256).mean(dim=1)
                return src_dict["s_lig"][idx_pos].float()

            for hname, trh, h_max in helper_trunks:
                ok_h = trh["ok_mask"].numpy()
                if is_dual_zmean:
                    if hname not in helper_px_trunks:
                        print(f"    [WARN] dual_zmean helper {hname} missing in --helper-px-trunks; skipping.", flush=True)
                        continue
                    trh_px, h_max_px = helper_px_trunks[hname]
                    ok_hpx = trh_px["ok_mask"].numpy()
                    smi2hbz = {s: i for i, s in enumerate(trh["smiles"]) if ok_h[i]}
                    hpairs = [
                        (smi2hbz[trh_px["smiles"][p]], p)
                        for p in trh_px["rand_10k_union_pos"]
                        if ok_hpx[p] and trh_px["smiles"][p] in smi2hbz and trh_px["smiles"][p] not in excl
                    ][: min(h_max, h_max_px)]
                    if not hpairs:
                        print(f"    [WARN] dual_zmean helper {hname} has 0 disjoint paired rows; skipping.", flush=True)
                        continue
                    h_pbz = [a for a, _ in hpairs]
                    h_ppx = [b for _, b in hpairs]
                    hbidx = [trh_px["bank_indices"][b] for b in h_ppx]
                    h_views_this = []
                    for j, li in enumerate(self.layers):
                        sl = _extract_prior_feat(trh["layers"][li], h_pbz)
                        sl = (sl - sl.mean(0, keepdim=True)) / max(float((sl - sl.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6)
                        sl_layer_lists[j].append(sl)
                        h_views_this.append(sl)
                    off_px = len(self.layers)
                    for j, li in enumerate(self.px_layers):
                        sl = _extract_prior_feat(trh_px["layers"][li], h_ppx)
                        sl = (sl - sl.mean(0, keepdim=True)) / max(float((sl - sl.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6)
                        sl_layer_lists[off_px + j].append(sl)
                        h_views_this.append(sl)
                    b_chunks.append(B_50k_sp[hbidx])
                    helper_per_prot.append((h_views_this, B_50k_sp[hbidx]))
                    continue

                hpos = [p for p in trh["rand_10k_union_pos"] if ok_h[p] and trh["smiles"][p] not in excl][:h_max]
                if not hpos:
                    print(f"    [WARN] helper {hname} has 0 disjoint rows after excluding target+val ({len(excl)} smis); skipping.", flush=True)
                    continue
                hbidx = [trh["bank_indices"][p] for p in hpos]
                h_views_this = []
                if use_ml3_h and "layers" in trh:
                    for j, li in enumerate(self.layers):
                        sl = _extract_prior_feat(trh["layers"][li], hpos)
                        sl = (sl - sl.mean(0, keepdim=True)) / max(float((sl - sl.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6)
                        sl_layer_lists[j].append(sl)
                        h_views_this.append(sl)
                else:
                    sl = _extract_prior_feat(trh, hpos)
                    sl = (sl - sl.mean(0, keepdim=True)) / max(float((sl - sl.mean(0)).pow(2).sum(1).mean().sqrt()), 1e-6)
                    sl_layer_lists[0].append(sl)
                    h_views_this.append(sl)
                b_chunks.append(B_50k_sp[hbidx])
                helper_per_prot.append((h_views_this, B_50k_sp[hbidx]))
                if self.bridge_type == "hour11_seen":
                    vh = extract_ml3_views(trh, hpos[:2500], self.layers) if (use_ml3_h and "layers" in trh) else extract_trunk_views(trh, hpos[:2500], include_c_mean=True)
                    Xh = GenerativeSpace(vh, cap=min(1536, len(hpos[:2500]) - 1), view_scale_mode="per_block", compute_fresh=False, compute_even=False, device=dev)
                    helper_full_ccas.append(KneeCCA(Xh, self.Y_space, Xh.transform(vh, apply_fresh=False), B_50k_sp[hbidx[:2500]], y_exact_pop=True, allow_read_search=False))

            if self.bridge_type == "hour11_seen":
                ky_y = self.Y_space.axes.shape[1]
                W_imp = torch.zeros((ky_y, ky_y), dtype=torch.float64, device=dev)
                for hcca in helper_full_ccas:
                    W_imp += (hcca.Q.double() * (hcca.r.double() ** 2)[None, :]) @ hcca.Q.double().T
                W_imp /= float(len(helper_full_ccas))
                e_imp, V_imp = torch.linalg.eigh(0.5 * (W_imp + W_imp.T))
                e_imp = e_imp.clamp_min(0.0)
                self.M_seen = (V_imp * (e_imp + 0.10 * e_imp.mean()).sqrt()[None, :]) @ V_imp.T
                self.M_seen_inv = (V_imp * (e_imp + 0.10 * e_imp.mean()).rsqrt()[None, :]) @ V_imp.T
                self.Y_seen_sp = GenerativeSpace([B_50k_sp.double() @ self.M_seen], cap=ky_y, least=1e-9, view_scale_mode="per_coord", compute_fresh=False, compute_even=False, device=dev)
                self.B_bank_seen_sp = self.Y_seen_sp.transform([(self.B_bank_sp.double() @ self.M_seen).float()], apply_fresh=False)
                B_t_seen = self.Y_seen_sp.transform([(B_tr_sp.double() @ self.M_seen).float()], apply_fresh=False)
                self.kcca_seen = KneeCCA(self.X_sp, self.Y_seen_sp, self.A_tr_sp, B_t_seen, y_exact_pop=False, allow_read_search=self.allow_read_search)
                bk_info = self.kcca_seen.fit_bank_softmax_temp(self.B_bank_seen_sp)
                self.meta = {"n_helpers": len(helper_full_ccas), "view": self.view_mode, "set": [str(x) for x in self.kcca_seen.best_set], "read_x": self.kcca_seen.read_x, "n_dirs": len(self.kcca_seen.r), **bk_info}
                return

            # Shared s_lig Space across helpers (supports both 768-d single-layer and 2304-d ML3 L21+L42+L63!)
            h_sl_views = [torch.cat(lst, dim=0).to(dev) for lst in sl_layer_lists]
            B_prior = torch.cat(b_chunks, dim=0).to(dev)
            tot_sl_d = sum(v.shape[1] for v in h_sl_views)
            sl_cap_default = 512 if self.bridge_type in ("multiridge_stacked_prior", "zeroshot_prior") else 1536
            sl_cap = min(int(arm_cfg.get("slig_cap", sl_cap_default)), tot_sl_d)
            self.Slig_space = GenerativeSpace(
                h_sl_views, cap=sl_cap,
                view_scale_mode=("per_block" if len(h_sl_views) > 1 else "per_coord"),
                compute_fresh=False, compute_even=False, device=dev,
            )
            A_sl_prior = self.Slig_space.transform(h_sl_views, apply_fresh=False)
            self.prior_slig_cca = None
            if self.bridge_type not in ("multiridge_stacked_prior", "zeroshot_prior") or bool(arm_cfg.get("place_adapt", False)):
                self.prior_slig_cca = KneeCCA(self.Slig_space, self.Y_space, A_sl_prior, B_prior, y_exact_pop=(self.y_damping == "exact"), y_damping=self.y_damping, allow_read_search=False)

            t_sl_views = []
            self.sl_specs = []
            v_off_in_layer = 0 if prior_feat in ("zmean", "dual_zmean") else 2
            if is_dual_zmean:
                for j, li in enumerate(self.layers):
                    v_idx = 3 * j
                    off = int(sum(self.X_sp.view_dims[:v_idx]))
                    dim = int(self.X_sp.view_dims[v_idx])
                    sc_x = float(self.X_sp.size[v_idx])
                    sl_tr = _extract_prior_feat(trunks["layers"][li], pos).to(dev)
                    mu_t = sl_tr.mean(0, keepdim=True)
                    sc_t = max(float((sl_tr - mu_t).pow(2).sum(1).mean().sqrt()), 1e-6)
                    t_sl_views.append((sl_tr - mu_t) / sc_t)
                    self.sl_specs.append((off, dim, sc_x, mu_t, sc_t))
                for j, li in enumerate(self.px_layers):
                    v_idx = n_bz_views + 3 * j
                    off = int(sum(self.X_sp.view_dims[:v_idx]))
                    dim = int(self.X_sp.view_dims[v_idx])
                    sc_x = float(self.X_sp.size[v_idx])
                    sl_tr = _extract_prior_feat(trunks_px["layers"][li], pos_px).to(dev)
                    mu_t = sl_tr.mean(0, keepdim=True)
                    sc_t = max(float((sl_tr - mu_t).pow(2).sum(1).mean().sqrt()), 1e-6)
                    t_sl_views.append((sl_tr - mu_t) / sc_t)
                    self.sl_specs.append((off, dim, sc_x, mu_t, sc_t))
            elif use_ml3_h:
                for j, li in enumerate(self.layers):
                    v_idx = 3 * j + v_off_in_layer
                    off = int(sum(self.X_sp.view_dims[:v_idx]))
                    dim = int(self.X_sp.view_dims[v_idx])
                    sc_x = float(self.X_sp.size[v_idx])
                    sl_tr = _extract_prior_feat(trunks["layers"][li], pos).to(dev)
                    mu_t = sl_tr.mean(0, keepdim=True)
                    sc_t = max(float((sl_tr - mu_t).pow(2).sum(1).mean().sqrt()), 1e-6)
                    t_sl_views.append((sl_tr - mu_t) / sc_t)
                    self.sl_specs.append((off, dim, sc_x, mu_t, sc_t))
            else:
                v_idx = v_off_in_layer
                off = int(sum(self.X_sp.view_dims[:v_idx]))
                dim = int(self.X_sp.view_dims[v_idx])
                sc_x = float(self.X_sp.size[v_idx])
                sl_tr = _extract_prior_feat(trunks, pos).to(dev)
                mu_t = sl_tr.mean(0, keepdim=True)
                sc_t = max(float((sl_tr - mu_t).pow(2).sum(1).mean().sqrt()), 1e-6)
                t_sl_views.append((sl_tr - mu_t) / sc_t)
                self.sl_specs.append((off, dim, sc_x, mu_t, sc_t))
            A_sl_tr = self.Slig_space.transform(t_sl_views, apply_fresh=False)
            self.place_adapter = None
            if bool(arm_cfg.get("place_adapt", False)):
                self.place_adapter = PlaceAdapter(self.prior_slig_cca.P, A_sl_prior, A_sl_tr)
                A_sl_tr = self.place_adapter(A_sl_tr)
            self.sl_offset = self.sl_specs[0][0]
            self.sl_dim = self.sl_specs[0][1]
            self.mu_sl_t = self.sl_specs[0][3]
            self.sc_sl_t = self.sl_specs[0][4]

            if self.bridge_type == "zeroshot_prior":
                # Pure ZERO target-label foundation bridge: fit MultiRidgeCCA v2 100% on the helper proteins!
                # Zero target Z_COATI labels are ever touched during bridge fitting; target trunks are only used
                # unsupervised for mean/scale standardization (and optional unsupervised PlaceAdapter).
                self.mr_zeroshot = MultiRidgeCCA(
                    self.Slig_space, self.Y_space, A_sl_prior, B_prior,
                    y_damping=self.y_damping,
                    allow_read_search=False,
                    l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                    weight_mode=str(arm_cfg.get("weight_mode", "joint_nll")),
                    B_strangers_sp=self.B_bank_sp,
                    simplex_weights=bool(arm_cfg.get("simplex_weights", True)),
                    use_tx_knee=bool(arm_cfg.get("use_tx_knee", True)),
                    adaptive_rcap=bool(arm_cfg.get("adaptive_rcap", False)),
                    seed=3,
                )
                self.meta = {
                    "bridge": "zeroshot_prior",
                    "prior_feat": prior_feat,
                    "n_helpers": len(helper_per_prot),
                    "n_h_tot": int(len(A_sl_prior)),
                    "n_tgt_labels_used": 0,
                    "n_tgt_unlabeled_norm": int(len(pos)),
                    "oof_joint_loss": round(self.mr_zeroshot.oof_joint_loss, 4),
                    "oof_cond_nll": round(self.mr_zeroshot.oof_cond_nll, 3),
                    "oof_mse": round(self.mr_zeroshot.oof_mse, 4),
                    "top_weights": self.mr_zeroshot.active_weights[:4],
                    **(self.place_adapter.meta if getattr(self, "place_adapter", None) is not None else {}),
                }
                return

            if self.bridge_type in ("pooled_cov_prior", "stacked_pooled_cov", "multiridge_stacked_prior"):
                # Claude LOG.md Point 12: Earlier domains are samples -> pour mean-centered helper covariances into the fit!
                kx_s = self.Slig_space.axes.shape[1]
                ky_s = B_tr_sp.shape[1]
                Cxx_o = torch.zeros((kx_s, kx_s), dtype=torch.float64, device=dev)
                Cyy_o = torch.zeros((ky_s, ky_s), dtype=torch.float64, device=dev)
                Cxy_o = torch.zeros((kx_s, ky_s), dtype=torch.float64, device=dev)
                n_h_tot = 0
                for h_vs, Bh in helper_per_prot:
                    Ah = self.Slig_space.transform([v.to(dev) for v in h_vs], apply_fresh=False).double()
                    Bh_d = Bh.to(dev, torch.float64)
                    Ah_c = Ah - Ah.mean(0, keepdim=True)
                    Bh_c = Bh_d - Bh_d.mean(0, keepdim=True)
                    nh = float(max(len(Ah_c), 1))
                    Cxx_o += (Ah_c.T @ Ah_c) / nh
                    Cyy_o += (Bh_c.T @ Bh_c) / nh
                    Cxy_o += (Ah_c.T @ Bh_c) / nh
                    n_h_tot += len(Ah_c)
                inv_h = 1.0 / float(len(helper_per_prot))
                old_cov = (Cxx_o * inv_h, Cyy_o * inv_h, Cxy_o * inv_h)
                if self.bridge_type == "multiridge_stacked_prior":
                    old_betas = tuple(float(b) for b in arm_cfg.get("old_cov_betas", (0.0, 0.40, 0.80, 0.96, 1.0)))
                    self.mr_prior = MultiRidgeCCA(
                        self.Slig_space, self.Y_space, A_sl_tr, B_tr_sp,
                        y_damping=self.y_damping,
                        allow_read_search=False,
                        l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                        weight_mode=str(arm_cfg.get("weight_mode", "joint_nll")),
                        B_strangers_sp=self.B_bank_sp,
                        simplex_weights=bool(arm_cfg.get("simplex_weights", True)),
                        use_tx_knee=bool(arm_cfg.get("use_tx_knee", True)),
                        adaptive_rcap=bool(arm_cfg.get("adaptive_rcap", False)),
                        old_cov=old_cov,
                        old_cov_betas=old_betas,
                        return_oof_cache=True,
                        seed=3,
                    )
                    self.mr_tgt = MultiRidgeCCA(
                        self.X_sp, self.Y_space, self.A_tr_sp, B_tr_sp,
                        y_damping=self.y_damping,
                        allow_read_search=self.allow_read_search,
                        l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                        weight_mode=str(arm_cfg.get("weight_mode", "joint_nll")),
                        B_strangers_sp=self.B_bank_sp,
                        simplex_weights=bool(arm_cfg.get("simplex_weights", True)),
                        use_tx_knee=bool(arm_cfg.get("use_tx_knee", True)),
                        adaptive_rcap=bool(arm_cfg.get("adaptive_rcap", False)),
                        use_near=bool(arm_cfg.get("use_near", False)),
                        return_oof_cache=True,
                        seed=3,
                    )
                    self.mr_stacked = MultiRidgeStackedPrior(
                        self.mr_prior, self.mr_tgt,
                        l1_reg=float(arm_cfg.get("l1_reg", 1e-4)),
                        simplex_weights=bool(arm_cfg.get("simplex_weights", True)),
                    )
                    self.meta = {
                        "bridge": "multiridge_stacked_prior",
                        "prior_feat": prior_feat,
                        "n_helpers": len(helper_per_prot),
                        "n_h_tot": n_h_tot,
                        "w_prior": round(self.mr_stacked.w_prior, 4),
                        "w_tgt": round(self.mr_stacked.w_tgt, 4),
                        "raw_w_sum": round(self.mr_stacked.raw_w_sum, 4),
                        "oof_joint_loss": round(self.mr_stacked.oof_joint_loss, 4),
                        "oof_cond_nll": round(self.mr_stacked.oof_cond_nll, 3),
                        "oof_mse": round(self.mr_stacked.oof_mse, 4),
                        "prior_joint_loss": round(self.mr_prior.oof_joint_loss, 4),
                        "tgt_joint_loss": round(self.mr_tgt.oof_joint_loss, 4),
                        "prior_top_w": self.mr_prior.active_weights[:3],
                        "tgt_top_w": self.mr_tgt.active_weights[:3],
                        **(self.place_adapter.meta if getattr(self, "place_adapter", None) is not None else {}),
                    }
                    return
                self.pooled_cca = KneeCCA(
                    self.Slig_space, self.Y_space, A_sl_tr, B_tr_sp,
                    y_exact_pop=(self.y_damping == "exact"),
                    y_damping=self.y_damping,
                    allow_read_search=self.allow_read_search,
                    cv_metric=str(arm_cfg.get("cv_metric", "prob")),
                    old_cov=old_cov, seed=3,
                )
                if self.bridge_type == "stacked_pooled_cov":
                    # Claude Point 31 exact law: pool same-space helper evidence (s_lig), stack target full-pocket as log odds!
                    self.full_tgt_cca = KneeCCA(
                        self.X_sp, self.Y_space, self.A_tr_sp, B_tr_sp,
                        y_exact_pop=(self.y_damping == "exact"),
                        y_damping=self.y_damping,
                        allow_read_search=self.allow_read_search,
                        cv_metric=str(arm_cfg.get("cv_metric", "prob")),
                        seed=3,
                    )
                    self.stacked_pooled = StackedKneeCCA(
                        ["PooledCov_slig", "Target_FullPkt"],
                        [self.Slig_space, self.X_sp],
                        self.Y_space,
                        [A_sl_tr, self.A_tr_sp],
                        B_tr_sp,
                        pre_ccas=[self.pooled_cca, self.full_tgt_cca],
                        B_strangers_sp=self.B_bank_sp,
                    )
                    bk_info = self.stacked_pooled.fit_bank_softmax_temp(self.B_bank_sp)
                    self.meta = {
                        "w_old": self.pooled_cca.w_old, "n_helpers": len(helper_per_prot), "n_h_tot": n_h_tot,
                        "weights": {k: round(float(w), 3) for k, w in zip(self.stacked_pooled.group_names, self.stacked_pooled.weights)},
                        "kalman_alphas": {k: round(float(a), 3) for k, a in zip(self.stacked_pooled.group_names, self.stacked_pooled.kalman_alphas)},
                        "alone_probs": self.stacked_pooled.alone_probs,
                        "oof_prob": round(self.stacked_pooled.oof_prob, 4),
                        "oof_mse": round(self.stacked_pooled.oof_mse, 4),
                        **bk_info,
                    }
                    return
                bk_info = self.pooled_cca.fit_bank_softmax_temp(self.B_bank_sp)
                self.add_full_res = bool(arm_cfg.get("add_full_res", True))
                self.kr_res = None
                if self.add_full_res:
                    P_tr_y = self.pooled_cca.predict_y_space(A_sl_tr, mode="mean")
                    ky_y = self.Y_space.axes.shape[1]
                    self.kr_res = KneeRidgeBW(self.X_sp, self.A_tr_sp, (B_tr_sp - P_tr_y), torch.eye(ky_y, device=dev), with_bw=False, allow_read_search=False)
                self.meta = {
                    "w_old": self.pooled_cca.w_old, "n_helpers": len(helper_per_prot), "n_h_tot": n_h_tot,
                    "add_full_res": self.add_full_res, "n_dirs": len(self.pooled_cca.r),
                    "oof_prob": round(self.pooled_cca.oof_prob, 4), "set": [str(x) for x in self.pooled_cca.best_set],
                    **(self.place_adapter.meta if getattr(self, "place_adapter", None) is not None else {}),
                    **bk_info,
                }
                return

            if self.bridge_type == "added_prior":
                tgt_slig_cca = KneeCCA(self.Slig_space, self.Y_space, A_sl_tr, B_tr_sp, y_exact_pop=True, allow_read_search=False)
                self.added = AddedPriorFusion(tgt_slig_cca, self.prior_slig_cca)
                self.add_full_res = bool(arm_cfg.get("add_full_res", True))
                self.kr_res = None
                if self.add_full_res:
                    P_tr_y = self.added.predict_y_space(A_sl_tr, mode="mean")
                    ky_y = self.Y_space.axes.shape[1]
                    self.kr_res = KneeRidgeBW(self.X_sp, self.A_tr_sp, (B_tr_sp - P_tr_y), torch.eye(ky_y, device=dev), with_bw=False, allow_read_search=False)
                self.meta = {"b": self.added.b, "add_full_res": self.add_full_res, "n_dirs": len(self.added.r), "oof_prob": round(self.added.oof_prob, 4)}
                return

            if self.bridge_type == "trres_2prot":
                P0_tr = self.Y_space.unmap_single_view(self.prior_slig_cca.predict_y_space(A_sl_tr, mode="mean"))
                svd_f = compute_anchor_svd(self.A_tr_sp)
                Yc_t = self.Y_tr.double() - self.Y_tr.double().mean(0, keepdim=True)
                self.my_trres = self.Y_tr.double().mean(0, keepdim=True).float()
                self.p0_mu = P0_tr.double().mean(0, keepdim=True)
                Pc_tr = P0_tr.double() - self.p0_mu
                best_wp = None
                for wp in (0.25, 0.5, 0.75, 0.9, 1.0):
                    sol = _solve_wsrc_loo_given_gamma(svd_f, Yc_t - wp * Pc_tr, gamma=1.0)
                    mse = float(((Yc_t - (wp * Pc_tr + sol["loo_pred_c"])) ** 2).sum().item())
                    if best_wp is None or mse < best_wp["mse"]:
                        best_wp = {"mse": mse, "wp": wp, "sol": sol}
                wp, sol = best_wp["wp"], best_wp["sol"]
                Y_oof = wp * Pc_tr + sol["loo_pred_c"]
                C_oof = ((Y_oof - Y_oof.mean(0)).T @ (Y_oof - Y_oof.mean(0))) / float(max(self.n_a - 1, 1))
                T_bw = _bw_transport_matrix(C_oof, Sigma_coati.to(dev), reg_src=min(0.35, 256.0 / (256.0 + self.n_a)), reg_tgt=1e-4)
                cm_b = 0.65 if self.n_a <= 64 else 0.85
                self.T_eff_trres = ((1.0 - cm_b) * torch.eye(256, dtype=torch.float64, device=dev) + cm_b * T_bw).float()
                self.wp_trres = float(wp)
                self.svd_mu_trres = svd_f.mu_x.float()
                self.W_res_trres = sol["W_lin"].float()
                self.meta = {"wp": wp, "n_prior": int(len(Sl_prior)), "n_tgt": self.n_a}
                return

        raise ValueError(f"Unknown bridge_type: {self.bridge_type}")

    def refit_with_active(
        self,
        v_cold: list[torch.Tensor],
        B_cold_sp: torch.Tensor,
        v_onp: list[torch.Tensor],
        B_onp_sp: torch.Tensor,
        fit_device: Optional[torch.device] = None,
    ) -> dict:
        """Closed-loop online bridge adaptation: refit GenerativeSpace + KneeCCA + bank_temp
        on cold_anchors U unique on-policy screened/folded molecules (1x weight, zero duplicates)."""
        assert self.bridge_type == "knee_cca", "online_refit requires bridge_type=knee_cca"
        dev = fit_device or torch.device("cpu")
        v_aug = [torch.cat([a.float(), b.float()], dim=0) for a, b in zip(v_cold, v_onp)]
        B_aug = torch.cat([B_cold_sp.float(), B_onp_sp.float()], dim=0).to(dev)
        n_tot = int(v_aug[0].shape[0])
        cap = min(int(self.cfg.get("cap", 2048)), n_tot - 1)
        X_sp_new = GenerativeSpace(
            v_aug, cap=cap, view_scale_mode="per_block",
            compute_fresh=self.apply_fresh, compute_even=self.allow_read_search,
            device=dev,
        )
        A_aug = X_sp_new.transform(v_aug, apply_fresh=False)
        self.Y_space.to(dev)
        B_bank_dev = self.B_bank_sp.to(dev)
        kcca_new = KneeCCA(
            X_sp_new, self.Y_space, A_aug, B_aug,
            y_exact_pop=(getattr(self, "y_damping", "exact") == "exact"),
            y_damping=getattr(self, "y_damping", "exact"),
            allow_read_search=self.allow_read_search,
            cv_metric=str(self.cfg.get("cv_metric", "prob")),
        )
        bk_info = kcca_new.fit_bank_softmax_temp(B_bank_dev)
        self.X_sp = X_sp_new
        self.A_tr_sp = A_aug
        self.kcca = kcca_new
        self.meta = {
            "set": [str(x) for x in kcca_new.best_set],
            "read_x": kcca_new.read_x,
            "n_dirs": int(len(kcca_new.r)),
            "top5_r": [round(float(x), 3) for x in kcca_new.r[:5]],
            "w_norm2": round(kcca_new.operator_spectral_norm(self.gain_mode), 2),
            "temp": kcca_new.temp,
            "oof_prob": round(kcca_new.oof_prob, 4),
            "n_total_fit": n_tot,
            **bk_info,
        }
        self.to_cpu_slim()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return self.meta

    def to_cpu_slim(self) -> "UnifiedStitchModel":
        """Move all fitted tensors to CPU and drop heavy training moment caches for tiny fast serialization."""
        cpu = torch.device("cpu")
        def _mv(obj):
            if obj is None:
                return
            if hasattr(obj, "to") and isinstance(obj, GenerativeSpace):
                obj.to(cpu)
                return
            for k, v in list(vars(obj).items()):
                if k in ("C_tr", "C_va", "left_folds", "own_moments", "probe", "fold", "A", "B", "W_fold", "tgt", "prior"):
                    setattr(obj, k, None)
                elif torch.is_tensor(v):
                    setattr(obj, k, v.to(cpu))
                elif isinstance(v, GenerativeSpace):
                    v.to(cpu)
                elif isinstance(v, (KneeCCA, KneeRidgeBW, AddedPriorFusion, StackedKneeCCA, MultiRidgeCCA, MultiRidgeStackedPrior, MultiTableMultiRidgeCCA)):
                    _mv(v)
                elif isinstance(v, PlaceAdapter):
                    v.to(cpu)
                elif isinstance(v, list) and v and isinstance(v[0], (GenerativeSpace, KneeCCA)):
                    for item in v:
                        _mv(item)
                elif isinstance(v, list) and v and torch.is_tensor(v[0]):
                    setattr(obj, k, [t.to(cpu) for t in v])
                elif isinstance(v, dict) and k == "_kalman_cache":
                    setattr(obj, k, {ck: [t.to(cpu) for t in cv] for ck, cv in v.items()})
        for k, v in list(vars(self).items()):
            if k == "sl_specs":
                self.sl_specs = [(off, dim, sc_x, mu_t.to(cpu), sc_t) for (off, dim, sc_x, mu_t, sc_t) in v]
            elif k in ("Z_bank_raw", "B_bank_sp", "B_bank_seen_sp"):
                if torch.is_tensor(v):
                    setattr(self, k, v.to(cpu))
            elif torch.is_tensor(v):
                setattr(self, k, v.to(cpu))
            elif isinstance(v, (GenerativeSpace, KneeCCA, KneeRidgeBW, AddedPriorFusion, StackedKneeCCA, MultiRidgeCCA, MultiRidgeStackedPrior, MultiTableMultiRidgeCCA)):
                _mv(v)
            elif isinstance(v, PlaceAdapter):
                v.to(cpu)
            elif hasattr(v, "to") and k == "tfm_legacy":
                setattr(self, k, v.to(cpu))
        if self.bridge_type == "legacy_v2":
            self.br_legacy_state = {k: (v.to(cpu) if torch.is_tensor(v) else v) for k, v in self.br_legacy.state.items()}
            self.br_legacy_op = self.br_legacy.name
            self.br_legacy_meta = dict(self.br_legacy.meta)
            self.br_legacy = None
        return self

    def _ensure_legacy_bridge(self):
        if self.br_legacy is None:
            from v2_wide_bridges import rebuild_bridge_from_state
            self.br_legacy = rebuild_bridge_from_state(self.br_legacy_state, device=torch.device("cpu"))
        return self.br_legacy

    def views_to_u(self, views: list[torch.Tensor]) -> torch.Tensor:
        """Convert raw views into RMS-scaled concatenated feature matrix U_cat [B, D_cat]."""
        if self.bridge_type == "legacy_v2":
            return self.tfm_legacy.transform_blocks(views[0], views[1], views[2], views[3].reshape(-1))
        if self.bridge_type in ("stacked_cca", "multitable_cca"):
            return torch.cat([v.float() / s for v, s in zip(views, self.stack_view_sizes)], dim=1)
        return torch.cat([v.float() / s for v, s in zip(views, self.X_sp.size)], dim=1)

    def u_to_stacked_xspaces(self, U_cat: torch.Tensor) -> list[torch.Tensor]:
        """Slice U_cat back into per-group raw views and map into each group's GenerativeSpace."""
        raw_views = [
            U_cat[:, off : off + dim].float() * float(sc)
            for off, dim, sc in zip(self.stack_view_offs, self.stack_view_dims, self.stack_view_sizes)
        ]
        xs_list = self.mtcca.x_spaces if self.bridge_type == "multitable_cca" else self.stacked_cca.x_spaces
        return [
            xs.transform([raw_views[k] for k in idxs], apply_fresh=self.apply_fresh)
            for xs, idxs in zip(xs_list, self.stack_group_idxs)
        ]

    def u_to_xspace(self, U_cat: torch.Tensor) -> torch.Tensor:
        """Map RMS-scaled concatenated feature vector U_cat [B, D_cat] -> X_space coords [B, kx]."""
        z = (U_cat.float() - self.X_sp.mean[None, :]) @ self.X_sp.axes
        if self.apply_fresh and self.X_sp.new_var is not None:
            z = z * self.X_sp.new_var.clamp_min(0.05).rsqrt().float()[None, :]
        return z

    def _u_to_slig_space(self, U_cat: torch.Tensor) -> torch.Tensor:
        """Extract single-layer or multi-layer prior feature slice(s) (s_lig, pocket-mean z_pl, or dual BZ+PX zmean) from U_cat and map to Slig_space."""
        prior_feat = getattr(self, "prior_feat", "slig")
        specs = getattr(self, "sl_specs", None)
        if specs:
            vs = []
            for off, dim, sc_x, mu_t, sc_t in specs:
                sl_raw = U_cat[:, off : off + dim] * float(sc_x)
                if prior_feat in ("zmean", "dual_zmean"):
                    sl_raw = sl_raw.reshape(len(U_cat), dim // 256, 256).mean(dim=1)
                vs.append((sl_raw - mu_t.to(U_cat.device)) / float(sc_t))
            A_sl = self.Slig_space.transform(vs, apply_fresh=False)
            if getattr(self, "place_adapter", None) is not None:
                A_sl = self.place_adapter(A_sl)
            return A_sl
        sl_raw = U_cat[:, self.sl_offset : self.sl_offset + self.sl_dim] * float(self.X_sp.size[2])
        if prior_feat in ("zmean", "dual_zmean"):
            sl_raw = sl_raw.reshape(len(U_cat), self.sl_dim // 256, 256).mean(dim=1)
        sl_n = (sl_raw - self.mu_sl_t) / self.sc_sl_t
        A_sl = self.Slig_space.transform([sl_n], apply_fresh=False)
        if getattr(self, "place_adapter", None) is not None:
            A_sl = self.place_adapter(A_sl)
        return A_sl

    @torch.no_grad()
    def predict_direct(self, U_cat: torch.Tensor) -> torch.Tensor:
        if self.bridge_type == "legacy_v2":
            return self._ensure_legacy_bridge()(U_cat).float()
        if self.bridge_type == "stacked_cca":
            return self.stacked_cca.predict_coati(self.u_to_stacked_xspaces(U_cat), mode=self.gain_mode).float()
        if self.bridge_type == "multitable_cca":
            return self.mtcca.predict_coati(self.u_to_stacked_xspaces(U_cat), mode=self.gain_mode).float()
        X_q = self.u_to_xspace(U_cat)
        if self.bridge_type == "knee_cca":
            return self.kcca.predict_coati(X_q, mode=self.gain_mode).float()
        if self.bridge_type == "multiridge_cca":
            return self.mrcca.predict_coati(X_q, mode=self.gain_mode).float()
        if self.bridge_type == "zeroshot_prior":
            return self.mr_zeroshot.predict_coati(self._u_to_slig_space(U_cat), mode=self.gain_mode).float()
        if self.bridge_type == "multiridge_stacked_prior":
            A_sl = self._u_to_slig_space(U_cat)
            return self.mr_stacked.predict_coati(X_q, A_sl, mode=self.gain_mode).float()
        if self.bridge_type == "knee_ridge":
            return self.kridge.predict(X_q, use_bw=self.use_bw).float()
        if self.bridge_type == "stacked_pooled_cov":
            A_sl = self._u_to_slig_space(U_cat)
            return self.stacked_pooled.predict_coati([A_sl, X_q], mode=self.gain_mode).float()
        if self.bridge_type == "pooled_cov_prior":
            A_sl = self._u_to_slig_space(U_cat)
            if self.add_full_res and self.kr_res is not None:
                y_sp = self.pooled_cca.predict_y_space(A_sl, mode="mean") + self.kr_res.predict(X_q, use_bw=False)
                return self.Y_space.unmap_single_view(y_sp).float()
            return self.pooled_cca.predict_coati(A_sl, mode=self.gain_mode).float()
        if self.bridge_type == "added_prior":
            A_sl = self._u_to_slig_space(U_cat)
            if self.add_full_res and self.kr_res is not None:
                y_sp = self.added.predict_y_space(A_sl, mode="mean") + self.kr_res.predict(X_q, use_bw=False)
                return self.Y_space.unmap_single_view(y_sp).float()
            return self.added.predict_coati(A_sl, mode=self.gain_mode).float()
        if self.bridge_type == "trres_2prot":
            A_sl = self._u_to_slig_space(U_cat)
            P0 = self.Y_space.unmap_single_view(self.prior_slig_cca.predict_y_space(A_sl, mode="mean"))
            Pc = P0 - self.p0_mu.float()
            res = (X_q - self.svd_mu_trres) @ self.W_res_trres
            return (self.my_trres + (self.wp_trres * Pc + res) @ self.T_eff_trres).float()
        if self.bridge_type == "hour11_seen":
            B_hat = self.Y_seen_sp.unmap_single_view(self.kcca_seen.predict_y_space(X_q, mode=self.gain_mode))
            return self.Y_space.unmap_single_view((B_hat.double() @ self.M_seen_inv).float()).float()
        raise ValueError(self.bridge_type)

    def ellipsoid_linear_params(self) -> Optional[dict]:
        """Exact linear (W, mx, my) mapping U_cat -> COATI 256-d for ellipsoid_multi GP ascent."""
        if self.bridge_type == "legacy_v2":
            br = self._ensure_legacy_bridge()
            if br.state.get("kind") == "linear":
                return {"W": br.state["W"].float(), "mx": br.state["mx"].float(), "my": br.state["my"].float()}
            return None
        if self.bridge_type in ("stacked_cca", "multitable_cca"):
            return None
        # Compute exact linear action U_cat -> COATI for knee_cca and knee_ridge!
        fresh_scale = self.X_sp.new_var.clamp_min(0.05).rsqrt().float() if (self.apply_fresh and self.X_sp.new_var is not None) else torch.ones(self.X_sp.axes.shape[1])
        Ax = self.X_sp.axes * fresh_scale[None, :]  # [D_cat, kx]
        mx = self.X_sp.mean[None, :]  # [1, D_cat]
        if self.bridge_type == "knee_cca":
            W_xy = self.kcca.linear_map_in_space(self.gain_mode)  # [kx, 256]
            Vy_s = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
            W_full = (Ax @ W_xy) @ Vy_s.T  # [D_cat, 256]
            # Exact intercept at U_cat = mx (so X_q = 0 -> y_sp = mu_b - mu_a @ W_xy)
            y0 = self.Y_space.unmap_single_view(self.kcca.mu_b.float() - self.kcca.mu_a.float() @ W_xy)
            return {"W": W_full.float(), "mx": mx.float(), "my": y0.float()}
        if self.bridge_type == "multiridge_cca":
            W_xy = self.mrcca.linear_map_in_space(self.gain_mode)
            Vy_s = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
            W_full = (Ax @ W_xy) @ Vy_s.T
            y0 = self.Y_space.unmap_single_view(self.mrcca.mu_b.float() - self.mrcca.mu_a.float() @ W_xy)
            return {"W": W_full.float(), "mx": mx.float(), "my": y0.float()}
        if self.bridge_type == "knee_ridge":
            W_x = self.kridge.W if self.use_bw else self.kridge.W_base
            W_full = Ax @ W_x
            y0 = self.kridge.mu_y.float() - self.kridge.mu_a.float() @ W_x
            return {"W": W_full.float(), "mx": mx.float(), "my": y0.float()}
        if self.bridge_type == "hour11_seen":
            W_xy_s = self.kcca_seen.linear_map_in_space(self.gain_mode)  # [kx, ky_seen]
            Vy_seen = (self.Y_seen_sp.V.double() * self.Y_seen_sp.var.sqrt()[None, :]).float() * float(self.Y_seen_sp.size[0])
            Vy_coati = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
            M_inv_f = self.M_seen_inv.float()
            W_full = (((Ax @ W_xy_s) @ Vy_seen.T) @ M_inv_f) @ Vy_coati.T
            b0_seen = self.Y_seen_sp.unmap_single_view(self.kcca_seen.mu_b.float() - self.kcca_seen.mu_a.float() @ W_xy_s)
            y0 = self.Y_space.unmap_single_view((b0_seen.double() @ self.M_seen_inv).float())
            return {"W": W_full.float(), "mx": mx.float(), "my": y0.float()}
        if self.bridge_type == "added_prior":
            # Exact linear action on single- or multi-layer s_lig block(s) inside U_cat -> COATI 256-d!
            W_sl_y = self.added.P @ (self.added.r[:, None] * self.added.S_y)  # [kx_sl, ky]
            Vy_coati = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
            W_sl_cat = (self.Slig_space.axes @ W_sl_y) @ Vy_coati.T  # [tot_sl_d, 256]
            W_full = torch.zeros((self.X_sp.axes.shape[0], 256), dtype=torch.float32)
            specs = getattr(self, "sl_specs", None)
            if specs:
                cur = 0
                for j, (off, dim, sc_x, _, sc_t) in enumerate(specs):
                    sc_view = float(self.Slig_space.size[j])
                    W_full[off : off + dim, :] = (float(sc_x) / (float(sc_t) * sc_view)) * W_sl_cat[cur : cur + dim, :]
                    cur += dim
            else:
                scale_sl = float(self.X_sp.size[2]) / (float(self.sc_sl_t) * float(self.Slig_space.size[0]))
                W_full[self.sl_offset : self.sl_offset + self.sl_dim, :] = scale_sl * W_sl_cat
            y0 = self.predict_direct(mx)
            return {"W": W_full.float(), "mx": mx.float(), "my": y0.float()}
        return None

    @torch.no_grad()
    def decode_targets(
        self,
        U_opt: torch.Tensor,
        U_anc_r: torch.Tensor,
        Z_anc_r: torch.Tensor,
        dZ_chem_raw: torch.Tensor,
        z_step_scale: float,
        excl_smis: Optional[set[str]] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Generate target COATI latent proposals according to self.decode_mode."""
        dm = self.decode_mode
        interleave = bool(getattr(self, "interleave_props", False))
        r0_shell = float(getattr(self, "y_shell_r0", 7.392))

        def _combine_blocks(blks: list[torch.Tensor]) -> torch.Tensor:
            if interleave and len(blks) > 1 and all(b.shape == blks[0].shape for b in blks):
                return torch.stack(blks, dim=1).reshape(-1, blks[0].shape[1])
            return torch.cat(blks, dim=0)

        if dm == "direct_global":
            Z_g = self.predict_direct(U_opt)
            Z_props = _combine_blocks([Z_g, Z_g + 0.25 * dZ_chem_raw, Z_g + 0.50 * dZ_chem_raw])
            return Z_props, {"rel_norm_glob": round(float(Z_g.norm(dim=1).mean().item() / r0_shell), 3)}

        if dm == "direct_shell":
            # 100% pure training-free, bank-free, softmax-free geometric stitching onto unpaired shell!
            def _proj_shell(Z_in: torch.Tensor) -> torch.Tensor:
                return Z_in * (r0_shell / Z_in.norm(dim=1, keepdim=True).clamp_min(1e-6))
            if self.bridge_type == "knee_cca":
                X_q = self.u_to_xspace(U_opt)
                Z_bw = self.kcca.predict_coati(X_q, mode="bw").float()
                Z_g2 = self.kcca.predict_coati(X_q, mode="gain2").float()
            else:
                Z_bw = self.predict_direct(U_opt)
                Z_g2 = Z_bw
            Z_bw_sh = _proj_shell(Z_bw)
            Z_g2_sh = _proj_shell(Z_g2)
            blks = [
                Z_bw_sh,
                Z_g2_sh,
                _proj_shell(Z_bw_sh + 0.30 * dZ_chem_raw),
                _proj_shell(Z_g2_sh + 0.50 * dZ_chem_raw),
            ]
            Z_props = _combine_blocks(blks)
            return Z_props, {
                "rel_norm_bw_raw": round(float(Z_bw.norm(dim=1).mean().item() / r0_shell), 3),
                "rel_norm_g2_raw": round(float(Z_g2.norm(dim=1).mean().item() / r0_shell), 3),
                "bank_free": True,
            }

        if dm == "local_geodesic":
            # 100% pure training-free, bank-free, softmax-free exact spherical geodesic retraction!
            r_anc = Z_anc_r.norm(dim=1, keepdim=True).clamp_min(1e-6)
            z_hat = Z_anc_r / r_anc
            dZ_fold = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
            rms_f = dZ_fold.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
            def _geodesic_step(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * z_hat).sum(dim=1, keepdim=True) * z_hat
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_anc).clamp(max=1.25)
                return r_anc * (torch.cos(theta) * z_hat + torch.sin(theta) * v_hat)
            dZ_comb = (dZ_fold / rms_f) + 0.50 * (dZ_chem_raw / rms_c)
            blks = [
                _geodesic_step(dZ_comb, 0.50),
                _geodesic_step(dZ_comb, 0.90),
                _geodesic_step(dZ_comb, 1.35),
                _geodesic_step(dZ_fold / rms_f, 0.90),
            ]
            Z_props = _combine_blocks(blks)
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_fold.norm(dim=1).mean().item()), 3),
                "bank_free": True,
            }

        if dm in ("centered_geodesic", "kalman_geodesic", "origin_kalman_geodesic", "diff_kalman_geodesic", "auto_local_geodesic"):
            # 100% pure training-free, bank-free, generator-agnostic spherical geodesic retraction inside smooth P_act_y!
            # Auto-sphere modes ('origin_kalman_geodesic', 'diff_kalman_geodesic', 'auto_local_geodesic') choose the
            # tighter shell center (origin when CV(||Z||) < CV(||Z - mu_Y||), e.g. COATI 0.024 vs 0.049; mu_Y on VAEs).
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            use_origin_sphere = bool(getattr(self, "y_sphere_is_origin", True)) if dm in ("origin_kalman_geodesic", "diff_kalman_geodesic", "auto_local_geodesic") else False
            c_sph = torch.zeros_like(mu_y) if use_origin_sphere else mu_y
            z_c = Z_anc_r - c_sph
            r_c = z_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_c = z_c / r_c
            if dm in ("kalman_geodesic", "origin_kalman_geodesic", "diff_kalman_geodesic"):
                assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires knee_cca, multiridge_cca, pooled_cov_prior, multiridge_stacked_prior, or zeroshot_prior"
                kh = float(self.cfg.get("kalman_h", 0.60))
                if self.bridge_type == "multiridge_stacked_prior":
                    X_q = self.u_to_xspace(U_opt)
                    X_sl_q = self._u_to_slig_space(U_opt)
                    if dm == "diff_kalman_geodesic":
                        dZ_fold_raw = self.mr_stacked.diff_kalman_coati(X_q, X_sl_q, self.u_to_xspace(U_anc_r), self._u_to_slig_space(U_anc_r), h=kh).float()
                    else:
                        dZ_fold_raw = (self.mr_stacked.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=kh) - Z_anc_r).float()
                else:
                    if self.bridge_type == "knee_cca":
                        kcca_obj = self.kcca
                        X_q = self.u_to_xspace(U_opt)
                        X_anc_q = self.u_to_xspace(U_anc_r)
                    elif self.bridge_type == "multiridge_cca":
                        kcca_obj = self.mrcca
                        X_q = self.u_to_xspace(U_opt)
                        X_anc_q = self.u_to_xspace(U_anc_r)
                    elif self.bridge_type == "zeroshot_prior":
                        kcca_obj = self.mr_zeroshot
                        X_q = self._u_to_slig_space(U_opt)
                        X_anc_q = self._u_to_slig_space(U_anc_r)
                    else:
                        kcca_obj = self.pooled_cca
                        X_q = self._u_to_slig_space(U_opt)
                        X_anc_q = self._u_to_slig_space(U_anc_r)
                    if dm == "diff_kalman_geodesic":
                        dZ_fold_raw = kcca_obj.diff_kalman_coati(X_q, X_anc_q, h=kh).float()
                    else:
                        dZ_fold_raw = (kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=kh) - Z_anc_r).float()
            else:
                dZ_fold_raw = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
            dZ_f = dZ_fold_raw @ P_act
            dZ_c = dZ_chem_raw.float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            def _cgeo_step(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * u_c).sum(dim=1, keepdim=True) * u_c
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_c).clamp(max=1.25)
                return c_sph + r_c * (torch.cos(theta) * u_c + torch.sin(theta) * v_hat)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)
            blks = [
                _cgeo_step(dZ_comb, 0.50),
                _cgeo_step(dZ_comb, 0.90),
                _cgeo_step(dZ_comb, 1.35),
                _cgeo_step(dZ_f / rms_f, 0.90),
            ]
            Z_props = _combine_blocks(blks)
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "sphere_center": "origin" if use_origin_sphere else "mean",
                "centered_geo": not use_origin_sphere,
                "bank_free": True,
            }

        if dm in ("centered_cond_gauss", "geom_unified"):
            # 100% pure training-free, bank-free, generator-agnostic Centered-Shell Conditional Gaussian
            # (+ optional CenteredGeodesic local refinement in 'geom_unified'):
            # Projects ONLY the centered residual (Z - mu_Y) through smooth active subspace P_act_y onto
            # exact population centered shell r_c0, preserving mu_Y intact even under strong GP extrapolation!
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires knee_cca, multiridge_cca, pooled_cov_prior, multiridge_stacked_prior, or zeroshot_prior"
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            r_c0 = float(getattr(self, "y_centered_r0", 6.337))
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj = self.mr_stacked
                X_q = self.u_to_xspace(U_opt)
                X_sl_q = self._u_to_slig_space(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj = self.kcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj = self.mrcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj = self.mr_zeroshot
                X_q = self._u_to_slig_space(U_opt)
            else:
                kcca_obj = self.pooled_cca
                X_q = self._u_to_slig_space(U_opt)
            dZ_c = dZ_chem_raw.float() @ P_act

            def _proj_centered_shell(Z_in: torch.Tensor) -> torch.Tensor:
                zc = (Z_in - mu_y) @ P_act
                return mu_y + zc * (r_c0 / zc.norm(dim=1, keepdim=True).clamp_min(1e-6))

            cg_betas = [float(b) for b in self.cfg.get("cg_betas", [0.70, 0.85, 1.00])]
            assert len(cg_betas) == 3, f"cg_betas must have 3 floats, got {cg_betas}"
            def _cg_draw(b_val: float) -> torch.Tensor:
                if X_sl_q is not None:
                    if b_val <= 0.0:
                        return kcca_obj.predict_coati(X_q, X_sl_q, mode="mean").float()
                    return kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=b_val).float()
                if b_val <= 0.0:
                    return kcca_obj.predict_coati(X_q, mode="mean").float()
                return kcca_obj.cond_gauss_coati(X_q, beta=b_val).float()
            Z_cg_raw = _cg_draw(cg_betas[1])
            Z_ccg1 = _proj_centered_shell(_cg_draw(cg_betas[0]))
            Z_ccg2 = _proj_centered_shell(Z_cg_raw)
            Z_ccg3 = _proj_centered_shell(_cg_draw(cg_betas[2]))
            Z_ccg4 = _proj_centered_shell(Z_ccg2 + 0.30 * dZ_c)
            if dm == "centered_cond_gauss":
                Z_props = _combine_blocks([Z_ccg1, Z_ccg2, Z_ccg3, Z_ccg4])
                return Z_props, {
                    "raw_cg_rel": round(float((Z_cg_raw - mu_y).norm(dim=1).mean().item() / r_c0), 3),
                    "cg_betas": cg_betas,
                    "centered_cg": True,
                    "bank_free": True,
                }
            # Unified global+local bank-free geometry: 2 CenteredCondGauss + 2 CenteredGeodesic blocks!
            z_c = Z_anc_r - mu_y
            r_c = z_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_c = z_c / r_c
            dZ_f = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)
            def _u_cgeo(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * u_c).sum(dim=1, keepdim=True) * u_c
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_c).clamp(max=1.25)
                return mu_y + r_c * (torch.cos(theta) * u_c + torch.sin(theta) * v_hat)
            Z_props = _combine_blocks([Z_ccg2, Z_ccg4, _u_cgeo(dZ_comb, 0.65), _u_cgeo(dZ_comb, 1.15)])
            return Z_props, {
                "raw_cg_rel": round(float((Z_cg_raw - mu_y).norm(dim=1).mean().item() / r_c0), 3),
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "geom_unified": True,
                "bank_free": True,
            }

        if dm == "unified_bayes":
            # Single clean bank-free Bayesian decoder unifying Global Posterior (CenteredCG beta=0.0, 0.35)
            # + Local Bayes-Kalman Geodesic Refinement (OriginKalmanGeo scale=0.65, 1.15) under the exact same 4-block budget.
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires knee_cca, multiridge_cca, pooled_cov_prior, multiridge_stacked_prior, or zeroshot_prior"
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            r_c0 = float(getattr(self, "y_centered_r0", 6.337))
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj = self.mr_stacked
                X_q = self.u_to_xspace(U_opt)
                X_sl_q = self._u_to_slig_space(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj = self.kcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj = self.mrcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj = self.mr_zeroshot
                X_q = self._u_to_slig_space(U_opt)
            else:
                kcca_obj = self.pooled_cca
                X_q = self._u_to_slig_space(U_opt)

            def _proj_cs(Z_in: torch.Tensor) -> torch.Tensor:
                zc = (Z_in - mu_y) @ P_act
                return mu_y + zc * (r_c0 / zc.norm(dim=1, keepdim=True).clamp_min(1e-6))

            cg_b = [float(b) for b in self.cfg.get("cg_betas", [0.0, 0.35])]
            if X_sl_q is not None:
                Z_g0 = _proj_cs(kcca_obj.predict_coati(X_q, X_sl_q, mode="mean").float() if cg_b[0] <= 0.0 else kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=cg_b[0]).float())
                Z_g1 = _proj_cs(kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=cg_b[1]).float())
            else:
                Z_g0 = _proj_cs(kcca_obj.predict_coati(X_q, mode="mean").float() if cg_b[0] <= 0.0 else kcca_obj.cond_gauss_coati(X_q, beta=cg_b[0]).float())
                Z_g1 = _proj_cs(kcca_obj.cond_gauss_coati(X_q, beta=cg_b[1]).float())

            use_origin_sphere = bool(getattr(self, "y_sphere_is_origin", True))
            c_sph = torch.zeros_like(mu_y) if use_origin_sphere else mu_y
            z_c = Z_anc_r - c_sph
            r_c = z_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_c = z_c / r_c
            kh = float(self.cfg.get("kalman_h", 0.60))
            if X_sl_q is not None:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            else:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            dZ_c = dZ_chem_raw.float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)

            def _okg_step(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * u_c).sum(dim=1, keepdim=True) * u_c
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_c).clamp(max=1.25)
                return c_sph + r_c * (torch.cos(theta) * u_c + torch.sin(theta) * v_hat)

            Z_props = _combine_blocks([Z_g0, Z_g1, _okg_step(dZ_comb, 0.65), _okg_step(dZ_comb, 1.15)])
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "sphere_center": "origin" if use_origin_sphere else "mean",
                "unified_bayes": True,
                "bank_free": True,
            }

        if dm == "unified_orthoshell":
            # Zero-hyperparameter, 100% bank-free, generator-agnostic Exact Orthogonal-Shell Bayes Completion
            # + Local Bayes-Kalman Geodesic Refinement — ALL 4 blocks live on the exact auto-detected tighter
            # generator shell ||Z - c_sph|| = r_sph (origin shell on COATI, mean shell on Gaussian VAEs):
            #   Given Bayes posterior mean m_act = mu_y + (E[Z|X_q] - mu_y) @ P_act, never radially stretch m_act
            #   past 1.0x amplitude; instead fill the exact Pythagorean squared-norm deficit
            #   sqrt(max(r_sph^2 - ||m_act - c_sph||^2, 0)) along an orthogonal conditional-Gaussian posterior
            #   residual eps_perp ~ N(0, Sigma_{Y|X}) inside P_act (pulling radially back to r_sph only if ||d_m|| > r_sph).
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires knee_cca, multiridge_cca, pooled_cov_prior, multiridge_stacked_prior, or zeroshot_prior"
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            use_origin_sphere = bool(getattr(self, "y_sphere_is_origin", True))
            c_sph = torch.zeros_like(mu_y) if use_origin_sphere else mu_y
            r_sph = float(r0_shell) if use_origin_sphere else float(getattr(self, "y_centered_r0", 6.337))
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj = self.mr_stacked
                X_q = self.u_to_xspace(U_opt)
                X_sl_q = self._u_to_slig_space(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj = self.kcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj = self.mrcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj = self.mr_zeroshot
                X_q = self._u_to_slig_space(U_opt)
            else:
                kcca_obj = self.pooled_cca
                X_q = self._u_to_slig_space(U_opt)

            m_raw = (kcca_obj.predict_coati(X_q, X_sl_q, mode="mean") if X_sl_q is not None else kcca_obj.predict_coati(X_q, mode="mean")).float()
            m_act = mu_y + (m_raw - mu_y) @ P_act
            d_m = m_act - c_sph
            r_m = d_m.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_m = d_m / r_m
            deficit = (r_sph * r_sph - r_m * r_m).clamp_min(0.0).sqrt()
            over_shell = r_m > r_sph
            m_clamped = torch.where(over_shell, c_sph + r_sph * u_m, m_act)

            dZ_c = dZ_chem_raw.float() @ P_act

            def _ortho_complete(add_chem: float = 0.0) -> torch.Tensor:
                z_cg = (kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=1.0) if X_sl_q is not None else kcca_obj.cond_gauss_coati(X_q, beta=1.0)).float()
                eps = (z_cg - m_raw) @ P_act
                if add_chem > 0.0:
                    eps = eps + add_chem * dZ_c
                eps_perp = eps - (eps * u_m).sum(dim=1, keepdim=True) * u_m
                eps_hat = eps_perp / eps_perp.norm(dim=1, keepdim=True).clamp_min(1e-6)
                return m_clamped + deficit * eps_hat

            Z_os0 = _ortho_complete(add_chem=0.0)
            Z_os1 = _ortho_complete(add_chem=0.30)

            z_c = Z_anc_r - c_sph
            r_c = z_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_c = z_c / r_c
            kh = float(self.cfg.get("kalman_h", 0.60))
            if X_sl_q is not None:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            else:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)

            def _os_okg_step(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * u_c).sum(dim=1, keepdim=True) * u_c
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_c).clamp(max=1.25)
                return c_sph + r_c * (torch.cos(theta) * u_c + torch.sin(theta) * v_hat)

            Z_props = _combine_blocks([Z_os0, Z_os1, _os_okg_step(dZ_comb, 0.65), _os_okg_step(dZ_comb, 1.15)])
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "mean_rm_rel": round(float((r_m / r_sph).mean().item()), 3),
                "sphere_center": "origin" if use_origin_sphere else "mean",
                "unified_orthoshell": True,
                "bank_free": True,
            }

        if dm == "unified_originshell":
            # Upgraded zero-hyperparameter, 100% bank-free, generator-agnostic Tightest-Shell Bayesian Decoder:
            #   Block 1: Deterministic tightest-shell Bayes MAP (c_sph + r_sph * u_m) — never diluted when r_m < r_sph!
            #   Block 2: On-shell Bayesian posterior completion (exact Pythagorean OrthoShell when r_m < r_sph;
            #            on-shell geodesic tangent perturbation along eps_perp + 0.30*dZ_chem when r_m >= r_sph,
            #            so Block 2 never duplicates Block 1).
            #   Blocks 3 & 4: Exact OriginKalmanGeo (0.65, 1.15) on the identical tightest shell ||Z - c_sph|| = r_sph.
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires knee_cca, multiridge_cca, pooled_cov_prior, multiridge_stacked_prior, or zeroshot_prior"
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            use_origin_sphere = bool(getattr(self, "y_sphere_is_origin", True))
            c_sph = torch.zeros_like(mu_y) if use_origin_sphere else mu_y
            r_sph = float(r0_shell) if use_origin_sphere else float(getattr(self, "y_centered_r0", 6.337))
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj = self.mr_stacked
                X_q = self.u_to_xspace(U_opt)
                X_sl_q = self._u_to_slig_space(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj = self.kcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj = self.mrcca
                X_q = self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj = self.mr_zeroshot
                X_q = self._u_to_slig_space(U_opt)
            else:
                kcca_obj = self.pooled_cca
                X_q = self._u_to_slig_space(U_opt)

            m_raw = (kcca_obj.predict_coati(X_q, X_sl_q, mode="mean") if X_sl_q is not None else kcca_obj.predict_coati(X_q, mode="mean")).float()
            m_act = mu_y + (m_raw - mu_y) @ P_act
            d_m = m_act - c_sph
            r_m = d_m.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_m = d_m / r_m
            Z_map = c_sph + r_sph * u_m

            dZ_c = dZ_chem_raw.float() @ P_act
            z_cg = (kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=1.0) if X_sl_q is not None else kcca_obj.cond_gauss_coati(X_q, beta=1.0)).float()
            eps = (z_cg - m_raw) @ P_act + 0.30 * dZ_c
            eps_perp = eps - (eps * u_m).sum(dim=1, keepdim=True) * u_m
            eps_hat = eps_perp / eps_perp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            # Inside shell: exact Pythagorean completion (c_sph + d_m + sqrt(r_sph^2 - r_m^2)*eps_hat)
            # Outside shell: exact geodesic tangent step on the shell from Z_map along eps_hat
            deficit = (r_sph * r_sph - r_m * r_m).clamp_min(0.0).sqrt()
            Z_in = m_act + deficit * eps_hat
            th_tan = min(0.60, 0.35 * float(z_step_scale) / max(r_sph, 1e-6))
            Z_out = c_sph + r_sph * (math.cos(th_tan) * u_m + math.sin(th_tan) * eps_hat)
            Z_div = torch.where(r_m < r_sph, Z_in, Z_out)

            z_c = Z_anc_r - c_sph
            r_c = z_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            u_c = z_c / r_c
            kh = float(self.cfg.get("kalman_h", 0.60))
            if X_sl_q is not None:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            else:
                dZ_f = (kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=kh) - Z_anc_r).float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)

            def _ors_okg_step(dZ_dir: torch.Tensor, scale_mult: float) -> torch.Tensor:
                v_tan = dZ_dir - (dZ_dir * u_c).sum(dim=1, keepdim=True) * u_c
                v_norm = v_tan.norm(dim=1, keepdim=True).clamp_min(1e-6)
                v_hat = v_tan / v_norm
                rel_mag = (v_norm / v_norm.mean().clamp_min(1e-6)).clamp(min=0.35, max=1.80)
                theta = (scale_mult * z_step_scale * rel_mag / r_c).clamp(max=1.25)
                return c_sph + r_c * (torch.cos(theta) * u_c + torch.sin(theta) * v_hat)

            Z_props = _combine_blocks([Z_map, Z_div, _ors_okg_step(dZ_comb, 0.65), _ors_okg_step(dZ_comb, 1.15)])
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "mean_rm_rel": round(float((r_m / r_sph).mean().item()), 3),
                "sphere_center": "origin" if use_origin_sphere else "mean",
                "unified_originshell": True,
                "bank_free": True,
            }

        if dm == "cond_gauss":
            # 100% pure training-free, bank-free, softmax-free analytical Conditional-Gaussian posterior sampling!
            assert self.bridge_type == "knee_cca", "cond_gauss requires knee_cca"
            X_q = self.u_to_xspace(U_opt)
            Z_cg1 = self.kcca.cond_gauss_coati(X_q, beta=0.65).float()
            Z_cg2 = self.kcca.cond_gauss_coati(X_q, beta=0.85).float()
            Z_cg3 = self.kcca.cond_gauss_coati(X_q, beta=1.00).float()
            Z_cg4 = self.kcca.cond_gauss_coati(X_q, beta=0.85).float() + 0.30 * dZ_chem_raw
            Z_props = _combine_blocks([Z_cg1, Z_cg2, Z_cg3, Z_cg4])
            return Z_props, {
                "rel_norm_cg085": round(float(Z_cg2.norm(dim=1).mean().item() / r0_shell), 3),
                "rel_norm_cg100": round(float(Z_cg3.norm(dim=1).mean().item() / r0_shell), 3),
                "bank_free": True,
            }

        if dm == "lead_kalman":
            # 100% pure training-free, bank-free, softmax-free Bayes-Kalman anchored on folded leads Z_anc!
            assert self.bridge_type == "knee_cca", "lead_kalman requires knee_cca"
            X_q = self.u_to_xspace(U_opt)
            Z_lk1 = self.kcca.lead_kalman_coati(X_q, Z_anc_r, h=0.35).float()
            Z_lk2 = self.kcca.lead_kalman_coati(X_q, Z_anc_r, h=0.60).float()
            Z_lk3 = self.kcca.lead_kalman_coati(X_q, Z_anc_r, h=0.90).float()
            Z_lk4 = Z_lk2 + 0.30 * dZ_chem_raw
            Z_props = _combine_blocks([Z_lk1, Z_lk2, Z_lk3, Z_lk4])
            return Z_props, {
                "rel_norm_lk060": round(float(Z_lk2.norm(dim=1).mean().item() / r0_shell), 3),
                "rel_norm_lk090": round(float(Z_lk3.norm(dim=1).mean().item() / r0_shell), 3),
                "bank_free": True,
            }

        if dm == "flow_kalman":
            # Exploratory folding-agnostic unpaired Rectified Flow prior guided analytically by KneeCCA Bayes-Kalman
            assert self.bridge_type == "knee_cca", "flow_kalman requires knee_cca"
            if getattr(self, "_flow_prior", None) is None:
                from v2_unpaired_coati_flow import UnpairedCOATIFlow
                fckpt = Path(self.cfg["flow_ckpt"])
                self._flow_prior = UnpairedCOATIFlow(torch.load(fckpt, map_location="cpu", weights_only=False), device="cpu")
            X_q = self.u_to_xspace(U_opt)
            Z_f1 = self._flow_prior.sample_kalman_guided(self.kcca, X_q, n_steps=24, guide_scale=0.65).float()
            Z_f2 = self._flow_prior.sample_kalman_guided(self.kcca, X_q, n_steps=24, guide_scale=0.90).float()
            Z_f3 = self._flow_prior.sample_kalman_guided(self.kcca, X_q, n_steps=24, guide_scale=1.15).float()
            Z_f4 = Z_f2 + 0.30 * dZ_chem_raw
            Z_props = _combine_blocks([Z_f1, Z_f2, Z_f3, Z_f4])
            return Z_props, {
                "rel_norm_fl090": round(float(Z_f2.norm(dim=1).mean().item() / r0_shell), 3),
                "bank_free": True,
                "unpaired_flow": True,
            }

        if dm in ("bank_kalman_match", "bank_kalman_top16", "bank_kalman_div16", "hybrid_kalman_div16", "bank_kalman_fullsoft", "bank_kalman_fullsoft_div", "bank_kalman_own"):
            X_q = None if self.bridge_type == "stacked_cca" else self.u_to_xspace(U_opt)
            is_div = dm in ("bank_kalman_div16", "hybrid_kalman_div16", "bank_kalman_fullsoft_div")
            is_fullsoft = dm in ("bank_kalman_fullsoft", "bank_kalman_fullsoft_div", "bank_kalman_own")
            k_alpha = float(getattr(self, "kalman_alpha", 1.0))
            k_mode = str(getattr(self, "kalman_mode", "linear"))
            s_temp = getattr(self, "softmax_temp", None)
            m_keff = float(getattr(self, "min_keff", 0.0))
            mask_folded = bool(getattr(self, "mask_folded_bank", True))
            excl_mask = None
            if (is_div or (is_fullsoft and mask_folded)) and excl_smis and getattr(self, "bank_smiles", None):
                excl_mask = torch.tensor([s in excl_smis for s in self.bank_smiles], dtype=torch.bool)
            if dm == "bank_kalman_fullsoft":
                bm = "fullsoft"
            elif dm == "bank_kalman_fullsoft_div":
                bm = "fullsoft_div"
            elif dm == "bank_kalman_own":
                bm = "fullsoft_own"
            elif is_div:
                bm = "div16"
            elif dm == "bank_kalman_match":
                bm = "match_top64"
            else:
                bm = "top16"
            keff_val = None
            if self.bridge_type == "stacked_cca":
                Xs_q = self.u_to_stacked_xspaces(U_opt)
                Z_bk = self.stacked_cca.bank_kalman_coati(
                    Xs_q, self.B_bank_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp, min_keff=m_keff,
                ).float()
                keff_val = getattr(self.stacked_cca, "last_keff", None)
            elif self.bridge_type == "knee_cca":
                Z_bk = self.kcca.bank_kalman_coati(
                    X_q, self.B_bank_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp, min_keff=m_keff,
                ).float()
                keff_val = getattr(self.kcca, "last_keff", None)
            elif self.bridge_type == "knee_ridge":
                Z_bk = self.kridge.bank_kalman(X_q, self.Z_bank_raw, top_k=16, div_mode=is_div, exclude_mask=excl_mask).float()
            elif self.bridge_type == "hour11_seen":
                B_bk_seen = self.kcca_seen.bank_kalman_coati(
                    X_q, self.B_bank_seen_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp,
                ).float()
                keff_val = getattr(self.kcca_seen, "last_keff", None)
                Z_bk = self.Y_space.unmap_single_view((B_bk_seen.double() @ self.M_seen_inv).float()).float()
            elif self.bridge_type == "stacked_pooled_cov":
                A_sl = self._u_to_slig_space(U_opt)
                Z_bk = self.stacked_pooled.bank_kalman_coati(
                    [A_sl, X_q], self.B_bank_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp, min_keff=m_keff,
                ).float()
                keff_val = getattr(self.stacked_pooled, "last_keff", None)
            elif self.bridge_type == "pooled_cov_prior":
                A_sl = self._u_to_slig_space(U_opt)
                Z_bk = self.pooled_cca.bank_kalman_coati(
                    A_sl, self.B_bank_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp,
                ).float()
                keff_val = getattr(self.pooled_cca, "last_keff", None)
                if self.add_full_res and self.kr_res is not None:
                    d_y = self.kr_res.predict(X_q, use_bw=False)
                    Vy_s = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
                    d_z = d_y @ Vy_s.T
                    n_blk = max(1, Z_bk.shape[0] // d_z.shape[0])
                    Z_bk = Z_bk + d_z.repeat(n_blk, 1)
            elif self.bridge_type == "added_prior":
                A_sl = self._u_to_slig_space(U_opt)
                Z_bk = self.added.bank_kalman_coati(
                    A_sl, self.B_bank_sp, base_mode=bm, exclude_mask=excl_mask,
                    kalman_alpha=k_alpha, kalman_mode=k_mode, softmax_temp=s_temp,
                ).float()
                keff_val = getattr(self.added, "last_keff", None)
                if self.add_full_res and self.kr_res is not None:
                    d_y = self.kr_res.predict(X_q, use_bw=False)
                    Vy_s = (self.Y_space.V.double() * self.Y_space.var.sqrt()[None, :]).float() * float(self.Y_space.size[0])
                    d_z = d_y @ Vy_s.T
                    n_blk = max(1, Z_bk.shape[0] // d_z.shape[0])
                    Z_bk = Z_bk + d_z.repeat(n_blk, 1)
            else:
                Z_bk = self.predict_direct(U_opt)
            n_blk = max(1, Z_bk.shape[0] // dZ_chem_raw.shape[0])
            dZ_rep = dZ_chem_raw.repeat(n_blk, 1)
            diag_info = {"rel_norm_bk": round(float(Z_bk[: U_opt.shape[0]].norm(dim=1).mean().item() / 7.392), 3)}
            if keff_val is not None:
                diag_info["keff"] = round(float(keff_val), 1)
            if dm == "hybrid_kalman_div16":
                # Unified GP-screened proposal pool: global BankKalman_Div16 + lead-anchored local_delta_magpres
                dZ_fold = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
                rms_f = dZ_fold.norm(dim=1).mean().clamp_min(1e-6)
                rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
                dZ_comb = (dZ_fold / rms_f) + 0.50 * (dZ_chem_raw / rms_c)
                dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
                vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
                dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
                Z_loc = torch.cat([Z_anc_r + (a * z_step_scale) * dZ_step for a in (0.60, 1.05)], dim=0)
                # Interleave global BankKalman & local delta so both halves get fair COATI decode slots!
                b0 = U_opt.shape[0]
                Z_props = torch.cat([Z_bk[:b0], Z_loc[:b0], Z_bk[b0 : 2 * b0], Z_loc[b0:], Z_bk[2 * b0 :], Z_bk[:b0] + 0.30 * dZ_chem_raw], dim=0)
                diag_info["hybrid"] = True
                return Z_props, diag_info
            if is_div:
                if interleave and n_blk >= 1 and Z_bk.shape[0] == n_blk * U_opt.shape[0]:
                    b0 = U_opt.shape[0]
                    Z_bk_chem = Z_bk + 0.30 * dZ_rep
                    blks = []
                    for bi in range(n_blk):
                        blks.append(Z_bk[bi * b0 : (bi + 1) * b0])
                        blks.append(Z_bk_chem[bi * b0 : (bi + 1) * b0])
                    Z_props = _combine_blocks(blks)
                else:
                    Z_props = torch.cat([Z_bk, Z_bk + 0.30 * dZ_rep], dim=0)
            else:
                Z_props = _combine_blocks([Z_bk, Z_bk + 0.25 * dZ_rep, Z_bk + 0.50 * dZ_rep])
            return Z_props, diag_info

        if dm in ("multi_anc_k16", "multi_anc_w32", "multi_anc_w32_a125"):
            assert self.bridge_type == "knee_cca", "multi_anc_* uses KneeCCA canonical neighbor search"
            X_q = self.u_to_xspace(U_opt)
            if dm == "multi_anc_k16":
                Z_m = self.kcca.multi_anchor_disp_coati(X_q, self.A_tr_sp, self.Y_tr, base_gain=self.gain_mode, k_nn=16, rebuilding=False, alpha=1.0).float()
            elif dm == "multi_anc_w32":
                Z_m = self.kcca.multi_anchor_disp_coati(X_q, self.A_tr_sp, self.Y_tr, base_gain=self.gain_mode, k_nn=32, rebuilding=True, alpha=1.0).float()
            else:
                Z_m = self.kcca.multi_anchor_disp_coati(X_q, self.A_tr_sp, self.Y_tr, base_gain=self.gain_mode, k_nn=32, rebuilding=True, alpha=1.25).float()
            Z_props = torch.cat([Z_m, Z_m + 0.25 * dZ_chem_raw, Z_m + 0.50 * dZ_chem_raw], dim=0)
            return Z_props, {"rel_norm_ma": round(float(Z_m.norm(dim=1).mean().item() / 7.392), 3)}

        if dm == "euclid_kalman":
            # 100% geometry-free, sphere-free, bank-free, training-free Euclidean Bayes-Kalman anchored on folded leads!
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires a CCA bridge"
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj, X_q, X_sl_q = self.mr_stacked, self.u_to_xspace(U_opt), self._u_to_slig_space(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj, X_q = self.mrcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj, X_q = self.kcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj, X_q = self.mr_zeroshot, self._u_to_slig_space(U_opt)
            else:
                kcca_obj, X_q = self.pooled_cca, self._u_to_slig_space(U_opt)
            hs = [float(x) for x in self.cfg.get("kalman_hs", [0.35, 0.65, 1.00])]
            def _lk(hv: float) -> torch.Tensor:
                if X_sl_q is not None:
                    return kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=hv).float()
                return kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=hv).float()
            Z1, Z2, Z3 = _lk(hs[0]), _lk(hs[1]), _lk(hs[2])
            dZ_c = dZ_chem_raw.float() @ P_act
            Z4 = Z2 + 0.30 * dZ_c
            Z_props = _combine_blocks([Z1, Z2, Z3, Z4])
            return Z_props, {
                "rel_norm_ek": round(float(Z2.norm(dim=1).mean().item() / max(r0_shell, 1e-6)), 3),
                "step_norm_ek": round(float((Z2 - Z_anc_r).norm(dim=1).mean().item()), 3),
                "euclid_kalman": True,
                "bank_free": True,
            }

        if dm == "euclid_diff_kalman":
            # 100% geometry-free, sphere-free, bank-free, bias-free Differential Bayes-Kalman Euclidean displacement!
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires a CCA bridge"
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            kh = float(self.cfg.get("kalman_h", 0.65))
            if self.bridge_type == "multiridge_stacked_prior":
                dZ_f = self.mr_stacked.diff_kalman_coati(self.u_to_xspace(U_opt), self._u_to_slig_space(U_opt), self.u_to_xspace(U_anc_r), self._u_to_slig_space(U_anc_r), h=kh).float() @ P_act
            elif self.bridge_type == "multiridge_cca":
                dZ_f = self.mrcca.diff_kalman_coati(self.u_to_xspace(U_opt), self.u_to_xspace(U_anc_r), h=kh).float() @ P_act
            elif self.bridge_type == "knee_cca":
                dZ_f = self.kcca.diff_kalman_coati(self.u_to_xspace(U_opt), self.u_to_xspace(U_anc_r), h=kh).float() @ P_act
            elif self.bridge_type == "zeroshot_prior":
                dZ_f = self.mr_zeroshot.diff_kalman_coati(self._u_to_slig_space(U_opt), self._u_to_slig_space(U_anc_r), h=kh).float() @ P_act
            else:
                dZ_f = self.pooled_cca.diff_kalman_coati(self._u_to_slig_space(U_opt), self._u_to_slig_space(U_anc_r), h=kh).float() @ P_act
            dZ_c = dZ_chem_raw.float() @ P_act
            rms_f = dZ_f.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_c.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_f / rms_f) + 0.50 * (dZ_c / rms_c)
            dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
            vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
            dZ_f_u = dZ_f / rms_f
            vn_f = dZ_f_u.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dZ_f_step = dZ_f_u * (vn_f.clamp(min=0.35, max=2.20) / vn_f)
            blks = [
                Z_anc_r + (0.45 * z_step_scale) * dZ_step,
                Z_anc_r + (0.85 * z_step_scale) * dZ_step,
                Z_anc_r + (1.30 * z_step_scale) * dZ_step,
                Z_anc_r + (0.85 * z_step_scale) * dZ_f_step,
            ]
            Z_props = _combine_blocks(blks)
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_f.norm(dim=1).mean().item()), 3),
                "euclid_diff_kalman": True,
                "bank_free": True,
            }

        if dm == "euclid_cov_post":
            # 100% geometry-free, sphere-free, bank-free Euclidean Empirical-Covariance Global+Local Posterior:
            # Global blocks draw from exact conditional-Gaussian N(E[Z|X], beta^2 * Sigma_{Y|X}) with ZERO sphere
            # projection; local blocks apply exact Euclidean Bayes-Kalman anchored on folded leads Z_anc.
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires a CCA bridge"
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj, X_q, X_sl_q = self.mr_stacked, self.u_to_xspace(U_opt), self._u_to_slig_space(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj, X_q = self.mrcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj, X_q = self.kcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj, X_q = self.mr_zeroshot, self._u_to_slig_space(U_opt)
            else:
                kcca_obj, X_q = self.pooled_cca, self._u_to_slig_space(U_opt)
            cg_beta = float(self.cfg.get("cg_beta", 0.75))
            dZ_c = dZ_chem_raw.float() @ P_act
            if X_sl_q is not None:
                Z_g0 = kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=cg_beta).float()
                Z_g1 = kcca_obj.cond_gauss_coati(X_q, X_sl_q, beta=cg_beta).float() + 0.30 * dZ_c
                Z_l0 = kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=0.50).float() + 0.25 * dZ_c
                Z_l1 = kcca_obj.lead_kalman_coati(X_q, X_sl_q, Z_anc_r, h=0.90).float() + 0.35 * dZ_c
            else:
                Z_g0 = kcca_obj.cond_gauss_coati(X_q, beta=cg_beta).float()
                Z_g1 = kcca_obj.cond_gauss_coati(X_q, beta=cg_beta).float() + 0.30 * dZ_c
                Z_l0 = kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=0.50).float() + 0.25 * dZ_c
                Z_l1 = kcca_obj.lead_kalman_coati(X_q, Z_anc_r, h=0.90).float() + 0.35 * dZ_c
            Z_props = _combine_blocks([Z_g0, Z_g1, Z_l0, Z_l1])
            return Z_props, {
                "rel_norm_g": round(float(Z_g0.norm(dim=1).mean().item() / max(r0_shell, 1e-6)), 3),
                "rel_norm_l": round(float(Z_l0.norm(dim=1).mean().item() / max(r0_shell, 1e-6)), 3),
                "euclid_cov_post": True,
                "bank_free": True,
            }

        if dm == "euclid_mahal_hybrid":
            # 100% geometry-free, sphere-free, bank-free, training-free hybrid:
            # 2 pure Euclidean local-delta blocks + 2 upper-only Mahalanobis-clamped conditional-Gaussian global jumps
            # (never stretches interior Gaussian vectors upward; only clips GP boundary extrapolations > 1.0x Mahalanobis radius).
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires a CCA bridge"
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            # 1) Local Euclidean delta blocks (identical geometry-free formulation to local_delta)
            dZ_fold = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
            rms_f = dZ_fold.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_fold / rms_f) + 0.50 * (dZ_chem_raw / rms_c)
            dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
            vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
            Z_l0 = Z_anc_r + (0.55 * z_step_scale) * dZ_step
            Z_l1 = Z_anc_r + (1.05 * z_step_scale) * dZ_step
            # 2) Upper-only Mahalanobis-clamped conditional-Gaussian global blocks in whitened y_space
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj, X_q, X_sl_q = self.mr_stacked, self.u_to_xspace(U_opt), self._u_to_slig_space(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj, X_q = self.mrcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj, X_q = self.kcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj, X_q = self.mr_zeroshot, self._u_to_slig_space(U_opt)
            else:
                kcca_obj, X_q = self.pooled_cca, self._u_to_slig_space(U_opt)
            y_mean = (kcca_obj.predict_y_space(X_q, X_sl_q, mode="mean") if X_sl_q is not None else kcca_obj.predict_y_space(X_q, mode="mean")).float()
            ky_eff = float(max(y_mean.shape[1], 1))
            r_mahal = y_mean.norm(dim=1, keepdim=True) / math.sqrt(ky_eff)
            mahal_cap = float(self.cfg.get("mahal_cap", 1.0))
            shrink = (mahal_cap / r_mahal.clamp_min(1e-6)).clamp(max=1.0)
            y_clamped = y_mean * shrink
            cg_beta = float(self.cfg.get("cg_beta", 0.65))
            L_res = kcca_obj.L_res_y.to(y_clamped.device)
            Z_g0 = kcca_obj.y_space.unmap_single_view(y_clamped + cg_beta * (torch.randn_like(y_clamped) @ L_res)).float()
            Z_g1 = kcca_obj.y_space.unmap_single_view(y_clamped + cg_beta * (torch.randn_like(y_clamped) @ L_res)).float() + 0.30 * (dZ_chem_raw.float() @ P_act)
            Z_props = _combine_blocks([Z_l0, Z_l1, Z_g0, Z_g1])
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_fold.norm(dim=1).mean().item()), 3),
                "mahal_r_raw": round(float(r_mahal.mean().item()), 3),
                "rel_norm_g": round(float(Z_g0.norm(dim=1).mean().item() / max(r0_shell, 1e-6)), 3),
                "euclid_mahal_hybrid": True,
                "bank_free": True,
            }

        if dm == "euclid_energy_hybrid":
            # 100% geometry-free, sphere-free, bank-free, training-free Exact-Energy Conditional-Gaussian Hybrid:
            # Fixes V5B's sqrt(d) anisotropic overshoot by clamping y_mean to the exact explained-signal energy
            # sqrt(tr(I - Sigma_res)) and upper-clamping unmapped global samples to the exact target RMS radius
            # sqrt(tr(Sigma_Z)) around mu_Z (upper-only: never stretches interior Gaussian vectors outward).
            assert self.bridge_type in ("knee_cca", "multiridge_cca", "pooled_cov_prior", "multiridge_stacked_prior", "zeroshot_prior"), f"{dm} requires a CCA bridge"
            mu_y = self.mu_coati.float().reshape(1, -1).to(Z_anc_r.device)
            rms_z = math.sqrt(max(float(torch.trace(self.Sigma_coati).item()), 1e-12))
            P_act = getattr(self, "P_act_y", None)
            if P_act is None:
                _ey, _Vy = torch.linalg.eigh(0.5 * (self.Sigma_coati + self.Sigma_coati.T))
                _ey = _ey.clamp_min(0.0)
                _wy = _ey / (_ey + 1e-3 * _ey.mean().clamp_min(1e-12))
                P_act = ((_Vy * _wy[None, :]) @ _Vy.T).float()
            P_act = P_act.to(Z_anc_r.device)
            # 1) Local Euclidean delta blocks (identical to local_delta)
            dZ_fold = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
            rms_f = dZ_fold.norm(dim=1).mean().clamp_min(1e-6)
            rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
            dZ_comb = (dZ_fold / rms_f) + 0.50 * (dZ_chem_raw / rms_c)
            dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
            vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
            Z_l0 = Z_anc_r + (0.55 * z_step_scale) * dZ_step
            Z_l1 = Z_anc_r + (1.05 * z_step_scale) * dZ_step
            # 2) Exact-energy upper-clamped conditional-Gaussian global blocks
            X_sl_q = None
            if self.bridge_type == "multiridge_stacked_prior":
                kcca_obj, X_q, X_sl_q = self.mr_stacked, self.u_to_xspace(U_opt), self._u_to_slig_space(U_opt)
            elif self.bridge_type == "multiridge_cca":
                kcca_obj, X_q = self.mrcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "knee_cca":
                kcca_obj, X_q = self.kcca, self.u_to_xspace(U_opt)
            elif self.bridge_type == "zeroshot_prior":
                kcca_obj, X_q = self.mr_zeroshot, self._u_to_slig_space(U_opt)
            else:
                kcca_obj, X_q = self.pooled_cca, self._u_to_slig_space(U_opt)
            y_mean = (kcca_obj.predict_y_space(X_q, X_sl_q, mode="mean") if X_sl_q is not None else kcca_obj.predict_y_space(X_q, mode="mean")).float()
            L_res = kcca_obj.L_res_y.to(y_mean.device)
            ky_eff = float(max(y_mean.shape[1], 1))
            tr_res = float((L_res * L_res).sum().item())
            tr_sig = max(ky_eff - tr_res, 1.0)
            r_sig = y_mean.norm(dim=1, keepdim=True) / math.sqrt(tr_sig)
            sig_cap = float(self.cfg.get("sig_cap", 1.05))
            y_clamped = y_mean * (sig_cap / r_sig.clamp_min(1e-6)).clamp(max=1.0)
            cg_beta = float(self.cfg.get("cg_beta", 0.65))
            z_cap = float(self.cfg.get("z_cap", 1.05))
            Z_g0_raw = kcca_obj.y_space.unmap_single_view(y_clamped + cg_beta * (torch.randn_like(y_clamped) @ L_res)).float()
            Z_g1_raw = kcca_obj.y_space.unmap_single_view(y_clamped + cg_beta * (torch.randn_like(y_clamped) @ L_res)).float() + 0.30 * (dZ_chem_raw.float() @ P_act)
            def _upper_energy_clamp(Zg: torch.Tensor) -> torch.Tensor:
                dz = Zg - mu_y
                rz = dz.norm(dim=1, keepdim=True) / max(rms_z, 1e-6)
                return mu_y + dz * (z_cap / rz.clamp_min(1e-6)).clamp(max=1.0)
            Z_g0 = _upper_energy_clamp(Z_g0_raw)
            Z_g1 = _upper_energy_clamp(Z_g1_raw)
            Z_props = _combine_blocks([Z_l0, Z_l1, Z_g0, Z_g1])
            return Z_props, {
                "raw_dZ_norm": round(float(dZ_fold.norm(dim=1).mean().item()), 3),
                "sig_r_raw": round(float(r_sig.mean().item()), 3),
                "rel_norm_g_raw": round(float((Z_g0_raw - mu_y).norm(dim=1).mean().item() / max(rms_z, 1e-6)), 3),
                "rel_norm_g": round(float((Z_g0 - mu_y).norm(dim=1).mean().item() / max(rms_z, 1e-6)), 3),
                "euclid_energy_hybrid": True,
                "bank_free": True,
            }

        if dm in ("local_delta", "local_delta_magpres"):
            rms_c = dZ_chem_raw.norm(dim=1).mean().clamp_min(1e-6)
            if bool(self.cfg.get("no_bridge", False)):
                dZ_fold = torch.zeros_like(dZ_chem_raw)
                dZ_comb = dZ_chem_raw / rms_c
            else:
                dZ_fold = (self.predict_direct(U_opt) - self.predict_direct(U_anc_r)).float()
                rms_f = dZ_fold.norm(dim=1).mean().clamp_min(1e-6)
                dZ_comb = (dZ_fold / rms_f) + 0.50 * (dZ_chem_raw / rms_c)
            dZ_vec = dZ_comb / dZ_comb.norm(dim=1).mean().clamp_min(1e-6)
            vn = dZ_vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dZ_step = dZ_vec * (vn.clamp(min=0.35, max=2.20) / vn)
            Z_props = torch.cat([Z_anc_r + (a * z_step_scale) * dZ_step for a in (0.45, 0.85, 1.30)], dim=0)
            return Z_props, {"raw_dZ_norm": round(float(dZ_fold.norm(dim=1).mean().item()), 3)}

        raise ValueError(f"Unknown decode_mode: {dm}")


# ---------------------------------------------------------------------------
# Active Closed-Loop Runner
# ---------------------------------------------------------------------------

def run_v3_arm(
    arm_cfg: dict,
    target: str,
    trunk_mode: str,
    seq: str,
    bank: dict,
    trunks: dict,
    trunks_px: Optional[dict],
    helper_trunks: list[tuple[str, dict, int]],
    cold_rows: list[dict],
    excl_base: set[str],
    enc,
    tok,
    embed_fn,
    pcat,
    bcat,
    mfg,
    work_dir: Path,
    trunk_cache_pt: Path,
    px_trunk_cache_pt: Path,
    ml3_trunk_cache_pt: Path,
    fold_cache: dict,
    rounds: int = 3,
    per_round: int = 10,
    boltz_msa_dir: str = "",
    boltz_msa_path: Optional[str] = None,
    pocket_idx: Optional[list[int]] = None,
    helper_px_trunks: Optional[dict[str, tuple[dict, int]]] = None,
    run_seed: int = 0,
    trunks_chai1: Optional[dict] = None,
    boltz_worker=None,
    px_worker=None,
    chai1_worker=None,
) -> tuple[list[dict], dict]:
    t0 = time.time()
    arm_label = arm_cfg["arm_name"]
    use_pkt_ipsae = bool(arm_cfg.get("use_pkt_ipsae", False))
    use_pkt_occ = bool(arm_cfg.get("use_pkt_occ", False))
    use_dual_active = bool(arm_cfg.get("use_dual_active", False))
    use_cofold_gnina = bool(arm_cfg.get("use_cofold_gnina", False))
    w_cofold_gnina = float(arm_cfg.get("w_cofold_gnina", 0.75))
    w_cofold_vina = float(arm_cfg.get("w_cofold_vina", 0.08))
    use_chai1_active = bool(arm_cfg.get("use_chai1_active", False))
    w_chai1 = float(arm_cfg.get("w_chai1", 1.25))
    use_boltz_active = bool(arm_cfg.get("use_boltz_active", True))
    medchem_mode = str(arm_cfg.get("medchem_mode", "standard"))
    vdw_scale = float(arm_cfg.get("vdw_scale", 0.65))
    require_g3_75 = vdw_scale >= 0.74
    diverse_top5 = bool(arm_cfg.get("diverse_top5", False))
    w_qed_def = 0.75 if medchem_mode == "lead_like" else (0.50 if medchem_mode == "clean" else 0.35)
    w_qed = float(arm_cfg.get("w_qed", w_qed_def))
    gp_opt = str(arm_cfg.get("gp_opt", "exact_span_multi"))
    diverse_starts = bool(arm_cfg.get("diverse_starts", True))
    max_radius = float(arm_cfg.get("max_radius", 2.0))
    view_mode = str(arm_cfg.get("view_mode", "single"))
    layers = [int(x) for x in arm_cfg.get("layers", [21, 42, 63])]
    px_layers = [int(x) for x in arm_cfg.get("px_layers", [15, 31, 47])]
    px_ml3_trunk_cache_pt = px_trunk_cache_pt.with_name(px_trunk_cache_pt.stem + "_ml3.pt")
    chai1_trunk_cache_pt = px_trunk_cache_pt.with_name(f"active_trunks_{target}_chai1.pt")

    prefit_p = work_dir / f"prefit_{arm_label}.pt"
    if prefit_p.exists():
        print(f"\n>>> LOADING GPU-prefitted StitchV3 arm={arm_label} from {prefit_p.name} ...", flush=True)
        model = torch.load(prefit_p, map_location="cpu", weights_only=False)
        print(f"    loaded in {time.time()-t0:.2f}s | meta={model.meta}", flush=True)
    else:
        print(f"\n>>> FITTING StitchV3 arm={arm_label} (type={arm_cfg['bridge_type']}, view={view_mode}, dec={arm_cfg.get('decode_mode')}, gp={gp_opt}) ...", flush=True)
        model = UnifiedStitchModel(arm_cfg, trunks, bank, trunks_px=trunks_px, helper_trunks=helper_trunks, helper_px_trunks=helper_px_trunks, fit_device=torch.device("cpu"), trunks_chai1=trunks_chai1)
        print(f"    fitted in {time.time()-t0:.1f}s | meta={model.meta}", flush=True)

    # Optional COATI-ellipsoid barrier context (only if gp_opt == 'ellipsoid_multi')
    ellipsoid_base = None
    if gp_opt == "ellipsoid_multi":
        lp = model.ellipsoid_linear_params()
        if lp is not None:
            Sigma_coati = bank["Sigma_coati"].double()
            mu_coati = bank["mu_coati"].double()
            Z_50k = bank["Z_50k"].float()
            ec_m, Vc_m = torch.linalg.eigh(0.5 * (Sigma_coati + Sigma_coati.T))
            ec_m = ec_m.clamp_min(1e-6)
            W_mah = ((Vc_m * (ec_m + 1e-2 * ec_m.mean()).rsqrt()[None, :]) @ Vc_m.T).float()
            mu_cf = mu_coati.float().reshape(1, -1)
            R_mah = float(torch.quantile(((Z_50k[:5000] - mu_cf) @ W_mah).norm(dim=1), 0.90))
            ellipsoid_base = {
                **lp, "W_mah": W_mah, "mu_cf": mu_cf, "R_mah": R_mah,
                "r_z": float(arm_cfg.get("r_z", 3.5)),
            }

    n_lo = float(bank["norm_stats"]["p05"])
    n_hi = float(bank["norm_stats"]["p95"])
    z_std = float(bank["norm_stats"]["z_std"])
    z_step_scale = 0.25 * float(bank["norm_stats"]["mean"])
    cov_noise = bool(arm_cfg.get("cov_noise", False))
    n_cands_screen = int(arm_cfg.get("n_cands_screen", 40))
    cov_noise_L = None
    if cov_noise:
        Sc_d = bank["Sigma_coati"].double()
        ec_n, Vc_n = torch.linalg.eigh(0.5 * (Sc_d + Sc_d.T))
        ec_n = ec_n.clamp_min(0.0)
        tr_sc = math.sqrt(float(Sc_d.shape[0])) * z_std / math.sqrt(max(float(ec_n.sum().item()), 1e-12))
        cov_noise_L = ((Vc_n * ec_n.sqrt()[None, :]) @ Vc_n.T * tr_sc).float()

    c_aff = float(np.percentile([-r["aff_val"] for r in cold_rows], 85)) if cold_rows else 1.0
    px_fold_cache_p = work_dir.parent / f"px_fold_cache_{target.lower()}.json"
    px_fold_cache = json.loads(px_fold_cache_p.read_text()) if (use_dual_active and px_fold_cache_p.exists()) else {}
    ch_fold_cache_p = work_dir.parent / f"chai1_fold_cache_{target.lower()}.json"
    ch_fold_cache = json.loads(ch_fold_cache_p.read_text()) if (use_chai1_active and ch_fold_cache_p.exists()) else {}

    def _px_score_map(smis_q: list[str], seed_q: int = 17) -> dict:
        if not use_dual_active or not smis_q:
            return {}
        from v2_iter15_protenix_wide_active import fold_batch_protenix_3d
        rows_px = fold_batch_protenix_3d(
            target, smis_q, px_fold_cache_p, px_fold_cache, work_dir,
            n_cycle=2, n_step=25, seed=seed_q, require_pkt_occ=use_pkt_occ,
            px_worker=px_worker, msa_dir=boltz_msa_dir or str(MSA_DIR),
        )
        return {r["smiles"]: r for r in rows_px if r.get("ok")}

    def _chai1_score_map(smis_q: list[str], seed_q: int = 42) -> dict:
        if not use_chai1_active or not smis_q:
            return {}
        todo_c = [s for s in smis_q if s not in ch_fold_cache]
        if todo_c:
            if chai1_worker is not None:
                resp = chai1_worker.call({
                    "cmd": "fold",
                    "target": target,
                    "smiles": todo_c,
                    "n_recycles": 2,
                    "n_timesteps": 50,
                    "seed": int(seed_q),
                    "msa_dir": str(CHAI_MSA_DIR),
                }, timeout=1800.0)
                for s, row in resp.get("rows", {}).items():
                    ch_fold_cache[s] = row
                ch_fold_cache_p.write_text(json.dumps(ch_fold_cache, indent=2) + "\n")
            else:
                hid = hashlib.md5(("".join(todo_c) + str(seed_q)).encode()).hexdigest()[:10]
                in_p = work_dir / f"chfold_in_{hid}.json"
                out_p = work_dir / f"chfold_out_{hid}.json"
                in_p.write_text(json.dumps([{"target": target, "arm": "active", "smiles": s} for s in todo_c]))
                cmd = [
                    str(CHAI1_PY), "-u", str(HERE / "v2_chai1_audit.py"),
                    "--panel-json", str(in_p), "--output-json", str(out_p),
                    "--msa-dir", str(CHAI_MSA_DIR), "--n-recycles", "2", "--n-timesteps", "50", "--seed", str(seed_q),
                ]
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800)
                in_p.unlink(missing_ok=True)
                if proc.returncode == 0 and out_p.exists():
                    res_d = json.loads(out_p.read_text())
                    for row in res_d.get("rows", []):
                        ch_fold_cache[row["smiles"]] = row
                    ch_fold_cache_p.write_text(json.dumps(ch_fold_cache, indent=2) + "\n")
                else:
                    print(f"[CHAI1 ACTIVE WARN rc={proc.returncode}] {proc.stderr[-300:]}", flush=True)
                out_p.unlink(missing_ok=True)
        return {s: ch_fold_cache[s] for s in smis_q if s in ch_fold_cache and ch_fold_cache[s].get("chai1_ok")}

    def _score_row_J(rc: dict, px_r: Optional[dict] = None, ch_r: Optional[dict] = None) -> float:
        if use_boltz_active:
            ips_obj = float(rc.get("pkt_ipsae", rc["ipsae"])) if use_pkt_ipsae else float(rc["ipsae"])
            occ_arg = float(rc.get("pkt_occ", 1.0)) if use_pkt_occ else None
            g3_use = bool(rc.get("g3_75", rc["g3"])) if require_g3_75 else bool(rc["g3"])
            j_val = balanced_objective(ips_obj, rc["aff_prob"], rc["aff_val"], rc["qed"], rc["sa"], g3_use, c_aff=c_aff, pkt_occ=occ_arg, w_qed=w_qed)
        else:
            # Pure non-Boltz active objective (e.g. standalone Chai-1 -> COATI with zero Boltz-2 / Protenix!)
            j_val = float(w_qed) * float(rc.get("qed", 0.5)) - 0.15 * max(0.0, float(rc.get("sa", 3.0)) - 3.5)
        if use_dual_active:
            if px_r is None:
                j_val -= 2.5
            else:
                px_ip = float(px_r.get("px3d_pkt_ipsae", px_r.get("px3d_ipsae", 0.0))) if use_pkt_ipsae else float(px_r.get("px3d_ipsae", 0.0))
                j_val += 1.45 * math.log(max(0.05, min(0.995, px_ip)))
                if use_pkt_occ:
                    px_occ = float(px_r.get("px3d_pkt_occ", 0.0))
                    j_val += 0.60 * math.log(max(0.05, min(1.0, px_occ / 0.50)))
                if int(px_r.get("px3d_has_clash", 0)):
                    j_val -= 1.8
                rc["px_active_ipsae"] = round(float(px_r.get("px3d_ipsae", 0.0)), 4)
                rc["px_active_pkt_occ"] = round(float(px_r.get("px3d_pkt_occ", 0.0)), 4)
        if use_chai1_active:
            if ch_r is None:
                j_val -= 2.5
            else:
                ch_ip = float(ch_r.get("chai1_pkt_ipsae", ch_r.get("chai1_ipsae", 0.0))) if use_pkt_ipsae else float(ch_r.get("chai1_ipsae", 0.0))
                j_val += float(w_chai1) * math.log(max(0.05, min(0.995, ch_ip)))
                if use_pkt_occ:
                    ch_occ = float(ch_r.get("chai1_pkt_occ", 0.0))
                    j_val += 0.55 * math.log(max(0.05, min(1.0, ch_occ / 0.50)))
                if int(ch_r.get("chai1_has_clash", 0)):
                    j_val -= 1.8
                rc["chai1_active_ipsae"] = round(float(ch_r.get("chai1_ipsae", 0.0)), 4)
                rc["chai1_active_pkt_occ"] = round(float(ch_r.get("chai1_pkt_occ", 0.0)), 4)
        if use_cofold_gnina and "cofold_cnn" in rc:
            cf_cnn = float(rc["cofold_cnn"])
            cf_vina = float(rc.get("cofold_vina", 0.0))
            j_val += float(w_cofold_gnina) * math.log(max(0.05, min(0.995, cf_cnn)))
            j_val += float(w_cofold_vina) * max(0.0, min(12.0, -cf_vina))
        return float(j_val)

    cold_px_map = _px_score_map([r["smiles"] for r in cold_rows], seed_q=17 + 100 * int(run_seed))
    cold_ch_map = _chai1_score_map([r["smiles"] for r in cold_rows], seed_q=42 + 100 * int(run_seed))
    folded = []
    for r in cold_rows:
        rc = dict(r)
        rc["J"] = _score_row_J(rc, cold_px_map.get(rc["smiles"]), cold_ch_map.get(rc["smiles"]))
        rc["round"] = 0
        folded.append(rc)

    def _get_views_for_smis(smis: list[str]) -> tuple[dict, dict, dict, dict]:
        tc_bz, tc_px, tc_ml, tc_ch = {}, {}, {}, {}
        px_msa_dir = boltz_msa_dir or str(MSA_DIR)
        if view_mode == "chai1":
            tc_ch = extract_chai1_trunks_subprocess(target, smis, chai1_trunk_cache_pt, work_dir, n_recycles=1, chai1_worker=chai1_worker)
        elif view_mode == "tri_ml3_px_chai1":
            tc_ml = extract_ml3_trunks_subprocess(target, trunk_mode, smis, ml3_trunk_cache_pt, work_dir, layers, msa_dir=boltz_msa_dir, boltz_worker=boltz_worker)
            use_px_ml3 = (trunks_px is not None and "layers" in trunks_px)
            tc_px = extract_px_trunks_subprocess(target, smis, px_ml3_trunk_cache_pt if use_px_ml3 else px_trunk_cache_pt, work_dir, n_cycle=1, layers=px_layers if use_px_ml3 else None, px_worker=px_worker, msa_dir=px_msa_dir)
            tc_ch = extract_chai1_trunks_subprocess(target, smis, chai1_trunk_cache_pt, work_dir, n_recycles=1, chai1_worker=chai1_worker)
        elif view_mode in ("multilayer", "dual_ml3_px", "dual_ml3_pxml3"):
            tc_ml = extract_ml3_trunks_subprocess(target, trunk_mode, smis, ml3_trunk_cache_pt, work_dir, layers, msa_dir=boltz_msa_dir, boltz_worker=boltz_worker)
            if view_mode == "dual_ml3_px":
                tc_px = extract_px_trunks_subprocess(target, smis, px_trunk_cache_pt, work_dir, n_cycle=1, px_worker=px_worker, msa_dir=px_msa_dir)
            elif view_mode == "dual_ml3_pxml3":
                tc_px = extract_px_trunks_subprocess(target, smis, px_ml3_trunk_cache_pt, work_dir, n_cycle=1, layers=px_layers, px_worker=px_worker, msa_dir=px_msa_dir)
        else:
            tc_bz = extract_trunks_subprocess(target, trunk_mode, smis, trunk_cache_pt, work_dir, boltz_worker=boltz_worker, msa_path=boltz_msa_path)
            if view_mode == "dual_bz_px":
                tc_px = extract_px_trunks_subprocess(target, smis, px_trunk_cache_pt, work_dir, n_cycle=1, px_worker=px_worker, msa_dir=px_msa_dir)
        return tc_bz, tc_px, tc_ml, tc_ch

    def _rows_to_u(smis: list[str], tc_bz: dict, tc_px: dict, tc_ml: dict, tc_ch: Optional[dict] = None) -> tuple[torch.Tensor, list[int]]:
        us, ok_i = [], []
        tc_ch = tc_ch or {}
        bz_cm = bool(getattr(model, "bz_has_cmean", True))
        px_cm = bool(getattr(model, "px_has_cmean", True))
        for i, s in enumerate(smis):
            if view_mode == "chai1":
                if s not in tc_ch:
                    continue
                vs = extract_chai1_single_views(tc_ch[s])
            elif view_mode == "tri_ml3_px_chai1":
                if s not in tc_ml or s not in tc_px or s not in tc_ch:
                    continue
                v_px_s = extract_ml3_single_views(tc_px[s], px_layers, include_c_mean=px_cm) if "layers" in tc_px[s] else extract_single_dict_views(tc_px[s], include_c_mean=px_cm)
                vs = extract_ml3_single_views(tc_ml[s], layers, include_c_mean=bz_cm) + v_px_s + extract_chai1_single_views(tc_ch[s])
            elif view_mode == "multilayer":
                if s not in tc_ml:
                    continue
                vs = extract_ml3_single_views(tc_ml[s], layers, include_c_mean=bz_cm)
            elif view_mode == "dual_ml3_px":
                if s not in tc_ml or s not in tc_px:
                    continue
                vs = extract_ml3_single_views(tc_ml[s], layers, include_c_mean=bz_cm) + extract_single_dict_views(tc_px[s], include_c_mean=px_cm)
            elif view_mode == "dual_ml3_pxml3":
                if s not in tc_ml or s not in tc_px:
                    continue
                vs = extract_ml3_single_views(tc_ml[s], layers, include_c_mean=bz_cm) + extract_ml3_single_views(tc_px[s], px_layers, include_c_mean=px_cm)
            elif view_mode == "dual_bz_px":
                if s not in tc_bz or s not in tc_px:
                    continue
                vs = extract_single_dict_views(tc_bz[s], include_c_mean=bz_cm, extra_dicts=[tc_px[s]])
            else:
                if s not in tc_bz:
                    continue
                vs = extract_single_dict_views(tc_bz[s], include_c_mean=bz_cm)
            us.append(model.views_to_u(vs))
            ok_i.append(i)
        return (torch.cat(us, dim=0) if us else torch.zeros((0, 1))), ok_i

    tc_bz, tc_px, tc_ml, tc_ch = _get_views_for_smis([r["smiles"] for r in folded])
    excl_arm = set(excl_base) | {r["smiles"] for r in folded}
    round_logs = []
    arm_rounds = int(arm_cfg.get("rounds", rounds))
    snap_rounds = [int(x) for x in arm_cfg.get("snapshot_rounds", [])]

    online_refit = bool(arm_cfg.get("online_refit", False))
    cold_v_tr, cold_B_sp, cold_anc_smis = None, None, set()
    onp_seen_smis: list[str] = []
    onp_seen_set: set[str] = set()
    if online_refit:
        assert model.bridge_type == "knee_cca" and view_mode == "multilayer", "online_refit supports single-engine multilayer knee_cca"
        cold_v_tr = extract_ml3_views(trunks, model.pos, layers)
        Z_50k_f = bank["Z_50k"].float()
        tr_bidx_c = [trunks["bank_indices"][p] for p in model.pos]
        cold_B_sp = model.Y_space.transform([Z_50k_f[tr_bidx_c]], apply_fresh=False)
        cold_anc_smis = {trunks["smiles"][p] for p in model.pos}
        for r in folded:
            s_i = r["smiles"]
            if s_i not in cold_anc_smis and s_i not in onp_seen_set:
                onp_seen_set.add(s_i)
                onp_seen_smis.append(s_i)

    for rd in range(1, arm_rounds + 1):
        if online_refit and rd >= 2:
            avail_onp = [s for s in onp_seen_smis if s in tc_ml]
            if len(avail_onp) >= 20:
                t_ref = time.time()
                Z_onp, ok_oz = coati_encode(enc, tok, embed_fn, avail_onp, device="cpu")
                if len(ok_oz) >= 20:
                    ok_smis = [avail_onp[i] for i in ok_oz]
                    vl_onp = [extract_ml3_single_views(tc_ml[s], layers) for s in ok_smis]
                    v_onp = [torch.cat([v[k].float() for v in vl_onp], dim=0) for k in range(len(vl_onp[0]))]
                    B_onp_sp = model.Y_space.transform([Z_onp.float()], apply_fresh=False)
                    # Keep parent process strictly CPU-only so exclusive_process GPUs stay free for child Boltz/trunk subprocesses!
                    rmeta = model.refit_with_active(cold_v_tr, cold_B_sp, v_onp, B_onp_sp, fit_device=torch.device("cpu"))
                    print(
                        f"  [ONLINE-REFIT R{rd}] +{len(ok_smis)} on-policy -> n_tot={rmeta['n_total_fit']} "
                        f"oofP={rmeta['oof_prob']:.4f} w2={rmeta['w_norm2']} bkT={rmeta.get('bank_temp')} ({time.time()-t_ref:.1f}s)",
                        flush=True,
                    )
        f_smis = [r["smiles"] for r in folded]
        U_f, ok_u = _rows_to_u(f_smis, tc_bz, tc_px, tc_ml, tc_ch)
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

        H_anc = H_f[anc_idx]
        U_anc = U_f[anc_idx]
        Z_anc = Z_f[anc_idx]
        d_u_gp = U_f.shape[1]
        ectx = ({**ellipsoid_base, "u_rms": u_rms} if ellipsoid_base is not None else None)
        H_opt = optimize_gp_starts(
            gp_H, H_anc, steps=80, lr=0.06, kappa=0.35, max_radius=max_radius,
            opt_mode=gp_opt, d_u=d_u_gp, ellipsoid_ctx=ectx,
        )
        n_rep = max(1, H_opt.shape[0] // H_anc.shape[0])
        U_anc_r = U_anc.repeat(n_rep, 1)
        Z_anc_r = Z_anc.repeat(n_rep, 1)
        U_opt = H_opt[:, :d_u_gp] * u_rms
        dZ_chem_raw = (H_opt[:, d_u_gp:] - H_anc.repeat(n_rep, 1)[:, d_u_gp:]) * (z_rms / gamma_z)

        Z_props, step_diag = model.decode_targets(U_opt, U_anc_r, Z_anc_r, dZ_chem_raw, z_step_scale, excl_smis=excl_arm)
        # Clean non-truncating multi-noise COATI decode: runs each noise level cleanly with early-exit at target_n=40
        # so multi-snapshot Z_props (72 rows) NEVER truncate off sig_n=0.18/0.30 exploration!
        from v2_iter11_wide_anchor_active import coati_decode_batch, is_clean_drug
        rn = Z_props.norm(dim=1, keepdim=True).clamp_min(1e-6)
        Zb = Z_props * (rn.clamp(min=n_lo, max=n_hi) / rn)
        # Common random numbers across arms for deterministic, zero-PYTHONHASHSEED paired A/B comparisons!
        torch.manual_seed(1000 * rd + 100000 * int(run_seed))
        seen_d, cands, fps_d = set(), [], []
        dec_passes = [
            (1.8, [(0.0, 1), (0.08, 2), (0.18, 2), (0.30, 3)]),
            (1.4, [(0.22, 2), (0.38, 3)]),
        ]
        if model.decode_mode in ("bank_kalman_div16", "hybrid_kalman_div16", "bank_kalman_fullsoft_div"):
            dec_passes.append((1.2, [(0.42, 2)]))
        for inv_t, sched in dec_passes:
            for sig_n, reps in sched:
                if len(cands) >= n_cands_screen:
                    break
                for _ in range(reps):
                    if len(cands) >= n_cands_screen:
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
                        if len(cands) >= n_cands_screen:
                            break
            if len(cands) >= n_cands_screen:
                break
        if not cands:
            print(f"[{target.upper()} {arm_label} R{rd}] WARNING: 0 clean decodes!", flush=True)
            continue

        cand_smis = [c["smiles"] for c in cands]
        tc_bz, tc_px, tc_ml, tc_ch = _get_views_for_smis(cand_smis)
        if online_refit:
            for s_i in cand_smis:
                if s_i not in cold_anc_smis and s_i not in onp_seen_set:
                    onp_seen_set.add(s_i)
                    onp_seen_smis.append(s_i)
        U_c, ok_cu = _rows_to_u(cand_smis, tc_bz, tc_px, tc_ml, tc_ch)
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

        if use_boltz_active:
            new_rows = fold_batch_boltz2_blind(
                seq, chosen, work_dir, fold_cache, seed=17 + 100 * int(run_seed) + rd, rec=3, steps=25,
                msa_path=boltz_msa_path, pocket_idx=pocket_idx, require_pkt_ipsae=use_pkt_ipsae,
                require_pkt_occ=use_pkt_occ, require_g3_75=require_g3_75,
                require_cofold_gnina=use_cofold_gnina, boltz_worker=boltz_worker,
            )
        else:
            from rdkit.Chem import QED as _QED, Descriptors as _Desc
            from v2_iter11_wide_anchor_active import sascorer as _sa
            new_rows = []
            for s in chosen:
                m = Chem.MolFromSmiles(s)
                new_rows.append({
                    "ok": m is not None, "smiles": s, "ipsae": 0.0, "aff_prob": 0.0, "aff_val": 0.0,
                    "g3": True, "g3_75": True,
                    "qed": round(float(_QED.qed(m)), 3) if m else 0.0,
                    "sa": round(float(_sa.calculateScore(m)), 2) if m else 5.0,
                    "mw": round(float(_Desc.MolWt(m)), 1) if m else 0.0,
                })
        rd_px_map = _px_score_map(chosen, seed_q=17 + 100 * int(run_seed) + rd)
        rd_ch_map = _chai1_score_map(chosen, seed_q=42 + 100 * int(run_seed) + rd)
        rd_ips, rd_pips, rd_occ, rd_ap, rd_av, rd_g3, rd_J = [], [], [], [], [], [], []
        for r in new_rows:
            excl_arm.add(r["smiles"])
            if not r.get("ok"):
                continue
            rc = dict(r)
            rc["J"] = _score_row_J(rc, rd_px_map.get(rc["smiles"]), rd_ch_map.get(rc["smiles"]))
            rc["round"] = rd
            folded.append(rc)
            rd_ips.append(rc.get("chai1_active_ipsae", rc["ipsae"]) if not use_boltz_active else rc["ipsae"])
            rd_pips.append(float(rc.get("pkt_ipsae", rc["ipsae"])))
            rd_occ.append(float(rc.get("chai1_active_pkt_occ", rc.get("pkt_occ", 1.0)) if not use_boltz_active else rc.get("pkt_occ", 1.0)))
            rd_ap.append(rc["aff_prob"])
            rd_av.append(rc["aff_val"])
            rd_g3.append(float(rc["g3"]))
            rd_J.append(rc["J"])

        rlog = {
            "round": rd, "gpH_loo_r": round(gp_H.loo_r, 3), "n_dec": len(c_ok), "n_ok": len(rd_J),
            "mean_J": round(float(np.mean(rd_J)), 3) if rd_J else -9.0,
            "best_J": round(float(np.max(rd_J)), 3) if rd_J else -9.0,
            "mean_ipsae": round(float(np.mean(rd_ips)), 3) if rd_ips else 0.0,
            "mean_pkt_ipsae": round(float(np.mean(rd_pips)), 3) if rd_pips else 0.0,
            "mean_pkt_occ": round(float(np.mean(rd_occ)), 3) if rd_occ else 0.0,
            "mean_affp": round(float(np.mean(rd_ap)), 3) if rd_ap else 0.0,
            "mean_affv": round(float(np.mean(rd_av)), 3) if rd_av else 0.0,
            "pass3d": round(100.0 * float(np.mean(rd_g3)), 1) if rd_g3 else 0.0,
            **step_diag,
        }
        round_logs.append(rlog)
        pips_s = f" pktSAE={rlog['mean_pkt_ipsae']:.3f}" if use_pkt_ipsae else ""
        occ_s = f" occ={rlog['mean_pkt_occ']:.2f}" if use_pkt_occ else ""
        print(
            f"[{target.upper()} {arm_label:36s} R{rd}] gpH={rlog['gpH_loo_r']:+.2f} dec={rlog['n_dec']:2d} | "
            f"J={rlog['mean_J']:.3f} (best {rlog['best_J']:.3f}) ipSAE={rlog['mean_ipsae']:.3f}{pips_s}{occ_s} "
            f"AffP={rlog['mean_affp']:.3f} AffV={rlog['mean_affv']:.3f} 3D={rlog['pass3d']:.0f}% {step_diag}",
            flush=True,
        )

    def _pick_top5(rows_sub: list[dict]) -> list[dict]:
        rows_s = sorted(rows_sub, key=lambda x: -x["J"])
        if diverse_top5:
            picked, fps_p = [], []
            for r in rows_s:
                mol = Chem.MolFromSmiles(r["smiles"])
                if mol is None:
                    continue
                fp = mfg.GetFingerprint(mol)
                if any(DataStructs.TanimotoSimilarity(fp, pf) > 0.70 for pf in fps_p):
                    continue
                picked.append(r)
                fps_p.append(fp)
                if len(picked) >= 5:
                    break
            if len(picked) < 5:
                seen_p = {r["smiles"] for r in picked}
                for r in rows_s:
                    if r["smiles"] not in seen_p:
                        picked.append(r)
                        seen_p.add(r["smiles"])
                        if len(picked) >= 5:
                            break
            return picked
        return rows_s[:5]

    gen_rows = sorted([r for r in folded if r["round"] >= 1], key=lambda x: -x["J"])
    top5 = _pick_top5(gen_rows)
    panel_entries = []
    for i, r in enumerate(top5):
        e = dict(r)
        e["target"] = target
        e["arm"] = arm_label
        e["role"] = arm_label
        e["name"] = f"{target}_{arm_label}_top{i+1}"
        panel_entries.append(e)
    for sr in snap_rounds:
        if sr < arm_rounds:
            sub_sr = [r for r in folded if 1 <= r["round"] <= sr]
            s_label = f"{arm_label}_atR{sr}"
            for i, r in enumerate(_pick_top5(sub_sr)):
                e = dict(r)
                e["target"] = target
                e["arm"] = s_label
                e["role"] = s_label
                e["name"] = f"{target}_{s_label}_top{i+1}"
                panel_entries.append(e)

    summary = {
        "arm": arm_label,
        "config": arm_cfg,
        "bridge_meta": model.meta,
        "elapsed_s": round(time.time() - t0, 1),
        "n_gen_ok": len(gen_rows),
        "top5": {
            "mean_J": round(float(np.mean([r["J"] for r in top5])), 3) if top5 else -9.0,
            "mean_ipsae": round(float(np.mean([r["ipsae"] for r in top5])), 3) if top5 else 0.0,
            "mean_affp": round(float(np.mean([r["aff_prob"] for r in top5])), 3) if top5 else 0.0,
            "mean_affv": round(float(np.mean([r["aff_val"] for r in top5])), 3) if top5 else 0.0,
            "mean_qed": round(float(np.mean([r["qed"] for r in top5])), 3) if top5 else 0.0,
            "mean_sa": round(float(np.mean([r["sa"] for r in top5])), 2) if top5 else 0.0,
            "pass3d": round(100.0 * float(np.mean([float(r["g3"]) for r in top5])), 1) if top5 else 0.0,
        },
        "rounds": round_logs,
    }
    print(f"=== {target.upper()} {arm_label} DONE in {summary['elapsed_s']:.1f}s | top5={summary['top5']} ===", flush=True)
    return panel_entries, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="active", choices=["prefit-gpu", "active"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--trunk-mode", default="pocket", choices=["pocket", "blind"])
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--trunks-pt", required=True)
    ap.add_argument("--trunks-px-pt", default=None, help="Optional Protenix Base wide_trunks.pt for dual_bz_px view mode")
    ap.add_argument("--trunks-chai1-pt", default=None, help="Optional Chai-1 wide_trunks.pt for chai1 or tri_ml3_px_chai1 view modes")
    ap.add_argument("--helper-trunks", nargs="*", default=[], help="Optional helper trunks as name:path:max_n for cross-protein priors")
    ap.add_argument("--helper-px-trunks", nargs="*", default=[], help="Optional matching Protenix ML3 helper trunks as name:path:max_n for dual_zmean priors")
    ap.add_argument("--arms-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="v3_run")
    ap.add_argument("--cold-seeds-json", default=None)
    ap.add_argument("--n-cold-seeds", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="Independent run seed (0=default pilot1 cold seeds; 1,2,...=disjoint ZINC Wave-0 seeds & RNG offsets)")
    ap.add_argument("--boltz-msa-dir", default="", help="Optional directory containing <target>.a3m for MSA-conditioned Boltz-2 trunks & active folding")
    ap.add_argument("--resident-workers", dest="resident_workers", action="store_true", default=True, help="Keep long-lived Boltz-2 & Protenix GPU workers alive across rounds (default ON)")
    ap.add_argument("--no-resident-workers", dest="resident_workers", action="store_false", help="Disable resident GPU workers (legacy per-round subprocess reload)")
    ap.add_argument("--no-kernels", action="store_true", help="Force disable Boltz-2 cuEquivariance kernels")
    ap.add_argument("--offload-idle", choices=["auto", "true", "false"], default="auto", help="Move resident worker weights to CPU between calls for multi-job GPU packing")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    seq, ppos = load_target_meta(args.target)
    p_idx = [p - 1 for p in ppos]
    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    trunks = torch.load(Path(args.trunks_pt), map_location="cpu", weights_only=False)
    trunks_px = torch.load(Path(args.trunks_px_pt), map_location="cpu", weights_only=False) if args.trunks_px_pt else None
    trunks_chai1 = torch.load(Path(args.trunks_chai1_pt), map_location="cpu", weights_only=False) if args.trunks_chai1_pt else None
    helper_trunks = []
    for spec in args.helper_trunks:
        hname, hpath, hmax = spec.split(":")
        helper_trunks.append((hname, torch.load(Path(hpath), map_location="cpu", weights_only=False), int(hmax)))
    helper_px_trunks = {}
    for spec in args.helper_px_trunks:
        hname, hpath, hmax = spec.split(":")
        helper_px_trunks[hname] = (torch.load(Path(hpath), map_location="cpu", weights_only=False), int(hmax))

    arm_specs = json.loads(Path(args.arms_json).read_text())

    if args.mode == "prefit-gpu":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[STITCH-V3 PREFIT-GPU] target={args.target} | dev={dev} | {len(arm_specs)} arms", flush=True)
        for cfg in arm_specs:
            aname = cfg["arm_name"]
            prefit_p = work_dir / f"prefit_{aname}.pt"
            if prefit_p.exists():
                print(f"  [SKIP] {aname} already prefitted", flush=True)
                continue
            ta = time.time()
            m = UnifiedStitchModel(cfg, trunks, bank, trunks_px=trunks_px, helper_trunks=helper_trunks, helper_px_trunks=helper_px_trunks, fit_device=dev, trunks_chai1=trunks_chai1)
            m.to_cpu_slim()
            tmp_p = prefit_p.with_suffix(".pt.tmp")
            torch.save(m, tmp_p)
            tmp_p.rename(prefit_p)
            print(f"  [PREFIT] {aname:42s} | {time.time()-ta:.1f}s | meta={m.meta}", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        print(f"ALL_PREFIT_DONE in {time.time()-t0:.1f}s", flush=True)
        return

    boltz_msa_dir = str(args.boltz_msa_dir or "")
    boltz_msa_path = None
    if boltz_msa_dir:
        cand_msa = Path(boltz_msa_dir) / f"{args.target.lower()}.a3m"
        if not (cand_msa.exists() and cand_msa.stat().st_size > 100):
            raise FileNotFoundError(f"--boltz-msa-dir specified but missing {cand_msa}")
        boltz_msa_path = str(cand_msa.resolve())
    msa_suf = "_msa" if boltz_msa_path else ""

    fold_cache_p = out_dir / f"fold_cache_{args.target}{msa_suf}.json"
    fold_cache = json.loads(fold_cache_p.read_text()) if fold_cache_p.exists() else {}
    trunk_cache_pt = out_dir / f"active_trunks_{args.target}_{args.trunk_mode}{msa_suf}.pt"
    px_trunk_cache_pt = out_dir / f"active_trunks_{args.target}_protenix_base.pt"
    ml3_trunk_cache_pt = out_dir / f"active_trunks_{args.target}_{args.trunk_mode}_ml3{msa_suf}.pt"

    any_pkt = any(bool(c.get("use_pkt_ipsae", False)) for c in arm_specs)
    any_occ = any(bool(c.get("use_pkt_occ", False)) for c in arm_specs)
    any_g3_75 = any(float(c.get("vdw_scale", 0.65)) >= 0.74 for c in arm_specs)
    any_cf_gnina = any(bool(c.get("use_cofold_gnina", False)) for c in arm_specs)
    any_boltz_act = any(bool(c.get("use_boltz_active", True)) for c in arm_specs)

    boltz_worker = None
    px_worker = None
    chai1_worker = None
    if args.resident_workers:
        bz_args = ["--offload-idle", args.offload_idle]
        if args.no_kernels:
            bz_args.append("--no-kernels")
        boltz_worker = ResidentWorkerClient("boltz-res", BOLTZ_PY, HERE / "v2_boltz_resident_worker.py", extra_args=bz_args)
        px_worker = ResidentWorkerClient("px-res", PROTENIX_PY, HERE / "v2_protenix_resident_worker.py", extra_args=["--offload-idle", args.offload_idle])
        chai1_worker = ResidentWorkerClient("chai1-res", CHAI1_PY, HERE / "v2_chai1_resident_worker.py")

    try:
        if any_boltz_act:
            cold_rows, excl_base = load_cold_seeds(
                args.target, seq, work_dir, fold_cache, n_cold=args.n_cold_seeds,
                extra_seed_json=args.cold_seeds_json, msa_path=boltz_msa_path,
                pocket_idx=p_idx, require_pkt_ipsae=any_pkt, require_pkt_occ=any_occ,
                run_seed=int(args.seed), bank_smiles=bank.get("smiles"), require_g3_75=any_g3_75,
                require_cofold_gnina=any_cf_gnina, boltz_worker=boltz_worker,
            )
        else:
            # Pure non-Boltz active cold seeds (e.g. standalone Chai-1 -> COATI with ZERO Boltz-2!)
            from v2_iter11_wide_anchor_active import get_fixture_dir, COATI_DIR, sascorer as _sa
            from rdkit.Chem import QED as _QED, Descriptors as _Desc
            fdir = get_fixture_dir(args.target)
            excl_base = set()
            pj = json.loads((fdir / "pocket.json").read_text())
            for k in ("crystal_smiles", "ligand_smiles", "smiles"):
                if pj.get(k):
                    m_x = Chem.MolFromSmiles(pj[k])
                    if m_x is not None:
                        excl_base.add(Chem.MolToSmiles(m_x, canonical=True, isomericSmiles=False))
            p1 = fdir / "pilot1_molecules.json"
            if not p1.exists():
                p1 = COATI_DIR / "pilot1_molecules.json"
            cold_rows = []
            for r in json.loads(p1.read_text()):
                s = r.get("smiles") if isinstance(r, dict) else r
                m_x = Chem.MolFromSmiles(s) if s else None
                if m_x is None:
                    continue
                can = Chem.MolToSmiles(m_x, canonical=True, isomericSmiles=False)
                if can in excl_base or any(x["smiles"] == can for x in cold_rows):
                    continue
                cold_rows.append({
                    "ok": True, "smiles": can, "ipsae": 0.0, "aff_prob": 0.0, "aff_val": 0.0,
                    "g3": True, "g3_75": True,
                    "qed": round(float(_QED.qed(m_x)), 3),
                    "sa": round(float(_sa.calculateScore(m_x)), 2),
                    "mw": round(float(_Desc.MolWt(m_x)), 1),
                })
                if len(cold_rows) >= args.n_cold_seeds:
                    break
        fold_cache_p.write_text(json.dumps(fold_cache, indent=2) + "\n")
        print(f"[STITCH-V3 ACTIVE] target={args.target} seed={args.seed} msa={'ON' if boltz_msa_path else 'OFF'} resident={args.resident_workers} | {len(cold_rows)} cold seeds | {len(arm_specs)} arms", flush=True)

        enc, tok, embed_fn = load_coati(device="cpu")
        pcat, bcat = build_cats()
        mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

        panel_p = out_dir / f"v3_panel_{args.tag}.json"
        sum_p = out_dir / f"v3_summary_{args.tag}.json"
        all_panel = json.loads(panel_p.read_text()) if panel_p.exists() else []
        all_summaries = json.loads(sum_p.read_text()) if sum_p.exists() else []
        done_arms = {s["arm"] for s in all_summaries}

        for cfg in arm_specs:
            if cfg["arm_name"] in done_arms:
                print(f"[SKIP] {cfg['arm_name']} already completed", flush=True)
                continue
            p_entries, summ = run_v3_arm(
                cfg, args.target, args.trunk_mode, seq, bank, trunks, trunks_px, helper_trunks,
                cold_rows, excl_base, enc, tok, embed_fn, pcat, bcat, mfg,
                work_dir, trunk_cache_pt, px_trunk_cache_pt, ml3_trunk_cache_pt, fold_cache,
                rounds=args.rounds, per_round=args.per_round,
                boltz_msa_dir=boltz_msa_dir, boltz_msa_path=boltz_msa_path, pocket_idx=p_idx,
                helper_px_trunks=helper_px_trunks, run_seed=int(args.seed), trunks_chai1=trunks_chai1,
                boltz_worker=boltz_worker, px_worker=px_worker, chai1_worker=chai1_worker,
            )
            all_panel.extend(p_entries)
            all_summaries.append(summ)
            panel_p.write_text(json.dumps(all_panel, indent=2) + "\n")
            sum_p.write_text(json.dumps(all_summaries, indent=2) + "\n")
            fold_cache_p.write_text(json.dumps(fold_cache, indent=2) + "\n")
    finally:
        if boltz_worker is not None:
            boltz_worker.close()
        if px_worker is not None:
            px_worker.close()
        if chai1_worker is not None:
            chai1_worker.close()

    print(f"\nALL_V3_ARMS_DONE tag={args.tag} ({len(all_summaries)} arms, {len(all_panel)} leads) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
