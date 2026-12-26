#!/usr/bin/env python3
"""Numerical Consistency & 1-Round Throughput Benchmark for Resident Workers + cuEquivariance.

Runs two clean checks on a single target (default `21er`):
  1. `--mode equiv`: Compares legacy CLI (`--no_kernels` Boltz-2 + cold Protenix subprocess) against
     Resident Boltz-2 (with cuEquivariance kernels on SM >= 8.0) + Resident Protenix on 2 test molecules:
       - Boltz-2 fold (`ipsae`, `pkt_ipsae`, `aff_prob`, `aff_val`, `g3`)
       - Boltz-2 ML3 trunks (`z_pl`, `s_pkt`, `s_lig`, `c_mean` cosine & relative L2)
       - Protenix fold (`px3d_ipsae`, `px3d_lig_plddt`, `px3d_pkt_occ`, `px3d_has_clash`)
       - Protenix ML3 trunks (`z_pl`, `s_pkt`, `s_lig`, `c_mean` cosine & relative L2)
  2. `--mode bench-round`: Times 1 full 10-molecule dual-active round (40-mol Boltz ML3 trunks +
     40-mol Protenix ML3 trunks + 10-mol Boltz fold + 10-mol Protenix fold) comparing:
       - BEFORE: legacy 4 cold subprocess reloads + `--no_kernels`
       - AFTER : resident Boltz-2 + resident Protenix + cuEquivariance + local MSAs
     while sampling `nvidia-smi` GPU utilization (%) and VRAM (MiB) every 2 seconds!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_extract_wide_anchor_trunks import boltz_use_kernels, load_target_meta
from v2_iter11_wide_anchor_active import BOLTZ_PY, fold_batch_boltz2_blind
from v2_iter15_protenix_wide_active import fold_batch_protenix_3d
from v2_iter17_v3_active import (
    PROTENIX_PY,
    extract_ml3_trunks_subprocess,
    extract_px_trunks_subprocess,
)
from v2_resident_client import ResidentWorkerClient


class GPUMonitor:
    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.utils: list[float] = []
        self.mems: list[float] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip().splitlines()[0]
                u, m = [float(x.strip()) for x in out.split(",")]
                self.utils.append(u)
                self.mems.append(m)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._th.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._th.join(timeout=5)
        if not self.utils:
            return {"n_samples": 0}
        return {
            "n_samples": len(self.utils),
            "gpu_util_mean_pct": round(statistics.mean(self.utils), 1),
            "gpu_util_med_pct": round(statistics.median(self.utils), 1),
            "gpu_util_gt10_pct": round(100.0 * sum(1 for u in self.utils if u >= 10.0) / len(self.utils), 1),
            "gpu_util_zero_pct": round(100.0 * sum(1 for u in self.utils if u < 1.0) / len(self.utils), 1),
            "vram_peak_mib": round(max(self.mems), 0),
            "vram_mean_mib": round(statistics.mean(self.mems), 0),
        }


def _vec_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af[None, :], bf[None, :]).item())
    rel_l2 = float((af - bf).norm().item() / max(af.norm().item(), 1e-8))
    return {"cos": round(cos, 6), "rel_l2": round(rel_l2, 6)}


def run_equiv(target: str, trunk_mode: str, msa_dir: str, smis: list[str], out_json: Path):
    seq, ppos = load_target_meta(target)
    p_idx = [p - 1 for p in ppos]
    msa_p = str((Path(msa_dir) / f"{target.lower()}.a3m").resolve())
    tmp = Path(tempfile.mkdtemp(prefix="bench_equiv_"))
    try:
        print(f"=== EQUIVALENCE TEST target={target} n={len(smis)} kernels_avail={boltz_use_kernels()} ===", flush=True)

        # 1) Legacy baseline (strictly --no_kernels via APTS_NO_KERNELS=1!)
        os.environ["APTS_NO_KERNELS"] = "1"
        t0 = time.time()
        fc_old = {}
        bz_old = fold_batch_boltz2_blind(
            seq, smis, tmp, fc_old, seed=17, rec=3, steps=25, msa_path=msa_p, pocket_idx=p_idx,
            require_pkt_ipsae=True, require_pkt_occ=True, require_g3_75=True,
        )
        dt_bz_old = time.time() - t0
        t0 = time.time()
        ml_old = extract_ml3_trunks_subprocess(target, trunk_mode, smis, tmp / "ml_old.pt", tmp, [21, 42, 63], msa_dir=msa_dir)
        dt_ml_old = time.time() - t0
        t0 = time.time()
        px_fc_old = {}
        px_old = fold_batch_protenix_3d(target, smis, tmp / "px_fc_old.json", px_fc_old, tmp, n_cycle=2, n_step=25, seed=17, require_pkt_occ=True)
        dt_px_old = time.time() - t0
        t0 = time.time()
        pxt_old = extract_px_trunks_subprocess(target, smis, tmp / "pxt_old.pt", tmp, n_cycle=1, layers=[15, 31, 47], msa_dir=msa_dir)
        dt_pxt_old = time.time() - t0

        # 2) Resident workers WITH cuEquivariance kernels!
        os.environ["APTS_NO_KERNELS"] = "0"
        bz_w = ResidentWorkerClient("boltz-eq", BOLTZ_PY, HERE / "v2_boltz_resident_worker.py")
        px_w = ResidentWorkerClient("px-eq", PROTENIX_PY, HERE / "v2_protenix_resident_worker.py")
        try:
            t0 = time.time()
            fc_new = {}
            bz_new = fold_batch_boltz2_blind(
                seq, smis, tmp, fc_new, seed=17, rec=3, steps=25, msa_path=msa_p, pocket_idx=p_idx,
                require_pkt_ipsae=True, require_pkt_occ=True, require_g3_75=True, boltz_worker=bz_w,
            )
            dt_bz_new = time.time() - t0
            t0 = time.time()
            ml_new = extract_ml3_trunks_subprocess(target, trunk_mode, smis, tmp / "ml_new.pt", tmp, [21, 42, 63], msa_dir=msa_dir, boltz_worker=bz_w)
            dt_ml_new = time.time() - t0
            t0 = time.time()
            px_fc_new = {}
            px_new = fold_batch_protenix_3d(target, smis, tmp / "px_fc_new.json", px_fc_new, tmp, n_cycle=2, n_step=25, seed=17, require_pkt_occ=True, px_worker=px_w, msa_dir=msa_dir)
            dt_px_new = time.time() - t0
            t0 = time.time()
            pxt_new = extract_px_trunks_subprocess(target, smis, tmp / "pxt_new.pt", tmp, n_cycle=1, layers=[15, 31, 47], px_worker=px_w, msa_dir=msa_dir)
            dt_pxt_new = time.time() - t0
        finally:
            bz_w.close()
            px_w.close()

        report = {
            "target": target,
            "kernels_enabled": boltz_use_kernels(),
            "timings_s": {
                "bz_fold_old": round(dt_bz_old, 2), "bz_fold_new": round(dt_bz_new, 2),
                "bz_ml3_old": round(dt_ml_old, 2), "bz_ml3_new": round(dt_ml_new, 2),
                "px_fold_old": round(dt_px_old, 2), "px_fold_new": round(dt_px_new, 2),
                "px_ml3_old": round(dt_pxt_old, 2), "px_ml3_new": round(dt_pxt_new, 2),
            },
            "per_mol": [],
        }
        bz_old_m = {r["smiles"]: r for r in bz_old}
        bz_new_m = {r["smiles"]: r for r in bz_new}
        px_old_m = {r["smiles"]: r for r in px_old}
        px_new_m = {r["smiles"]: r for r in px_new}
        for s in smis:
            bo, bn = bz_old_m[s], bz_new_m[s]
            po, pn = px_old_m[s], px_new_m[s]
            item = {
                "smiles": s,
                "bz_fold_diff": {
                    k: {"old": bo.get(k), "new": bn.get(k), "abs_diff": round(abs(float(bo.get(k, 0)) - float(bn.get(k, 0))), 5)}
                    for k in ("ipsae", "pkt_ipsae", "pkt_occ", "aff_prob", "aff_val")
                },
                "bz_g3_match": (bo.get("g3") == bn.get("g3"), bo.get("g3_75") == bn.get("g3_75")),
                "bz_ml3_diff": {
                    "z_pl": _vec_diff(ml_old[s]["z_pl"], ml_new[s]["z_pl"]),
                    "s_pkt": _vec_diff(ml_old[s]["s_pkt"], ml_new[s]["s_pkt"]),
                    "s_lig": _vec_diff(ml_old[s]["s_lig"], ml_new[s]["s_lig"]),
                    "c_mean_abs_diff": round(abs(ml_old[s]["c_mean"] - ml_new[s]["c_mean"]), 6),
                },
                "px_fold_diff": {
                    k: {"old": po.get(k), "new": pn.get(k), "abs_diff": round(abs(float(po.get(k, 0)) - float(pn.get(k, 0))), 5)}
                    for k in ("px3d_ipsae", "px3d_lig_plddt", "px3d_pkt_occ", "px3d_has_clash")
                },
                "px_ml3_diff": {
                    "z_pl": _vec_diff(pxt_old[s]["z_pl"], pxt_new[s]["z_pl"]),
                    "s_pkt": _vec_diff(pxt_old[s]["s_pkt"], pxt_new[s]["s_pkt"]),
                    "s_lig": _vec_diff(pxt_old[s]["s_lig"], pxt_new[s]["s_lig"]),
                    "c_mean_abs_diff": round(abs(pxt_old[s]["c_mean"] - pxt_new[s]["c_mean"]), 6),
                },
            }
            report["per_mol"].append(item)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_bench_round(target: str, trunk_mode: str, msa_dir_old: str, msa_dir_new: str, smis_40: list[str], out_json: Path):
    seq, ppos = load_target_meta(target)
    p_idx = [p - 1 for p in ppos]
    smis_10 = smis_40[:10]
    tmp = Path(tempfile.mkdtemp(prefix="bench_rd_"))
    try:
        # ---- BEFORE: legacy 4 cold subprocess reloads + --no_kernels + network MSA ----
        print(f"\n=== BENCHMARK BEFORE (4 cold reloads, --no_kernels, msa={msa_dir_old}) ===", flush=True)
        os.environ["APTS_NO_KERNELS"] = "1"
        os.environ["APTS_MSA_DIR"] = msa_dir_old
        msa_p_old = str((Path(msa_dir_old) / f"{target.lower()}.a3m").resolve())
        mon_old = GPUMonitor(2.0).start()
        t_start = time.time()
        t0 = time.time()
        extract_ml3_trunks_subprocess(target, trunk_mode, smis_40, tmp / "b_ml.pt", tmp, [21, 42, 63], msa_dir=msa_dir_old)
        dt_b_ml = time.time() - t0
        t0 = time.time()
        extract_px_trunks_subprocess(target, smis_40, tmp / "b_pxt.pt", tmp, n_cycle=1, layers=[15, 31, 47], msa_dir=msa_dir_old)
        dt_b_pxt = time.time() - t0
        t0 = time.time()
        fold_batch_boltz2_blind(seq, smis_10, tmp, {}, seed=18, rec=3, steps=25, msa_path=msa_p_old, pocket_idx=p_idx, require_pkt_ipsae=True, require_pkt_occ=True, require_g3_75=True)
        dt_b_bzf = time.time() - t0
        t0 = time.time()
        fold_batch_protenix_3d(target, smis_10, tmp / "b_pxf.json", {}, tmp, n_cycle=2, n_step=25, seed=18, require_pkt_occ=True)
        dt_b_pxf = time.time() - t0
        dt_b_tot = time.time() - t_start
        gpu_old = mon_old.stop()
        print(f"[BEFORE] total={dt_b_tot:.1f}s (bz_ml3={dt_b_ml:.1f}s px_ml3={dt_b_pxt:.1f}s bz_fold={dt_b_bzf:.1f}s px_fold={dt_b_pxf:.1f}s) | {gpu_old}", flush=True)

        # ---- AFTER: warm resident workers + cuEquivariance + local MSAs ----
        print(f"\n=== BENCHMARK AFTER (resident workers, cuEq kernels={boltz_use_kernels()}, msa={msa_dir_new}) ===", flush=True)
        os.environ["APTS_NO_KERNELS"] = "0"
        os.environ["APTS_MSA_DIR"] = msa_dir_new
        msa_p_new = str((Path(msa_dir_new) / f"{target.lower()}.a3m").resolve())
        bz_w = ResidentWorkerClient("boltz-bench", BOLTZ_PY, HERE / "v2_boltz_resident_worker.py")
        px_w = ResidentWorkerClient("px-bench", PROTENIX_PY, HERE / "v2_protenix_resident_worker.py")
        try:
            # One-time startup warmup (amortized over R=8..17 rounds!)
            t_wu = time.time()
            bz_w.call({"cmd": "ping"})
            px_w.call({"cmd": "ping"})
            # Prime CCD + aff_model + components.cif on 1 molecule to measure steady-state Round 2..N speed!
            extract_ml3_trunks_subprocess(target, trunk_mode, smis_40[:1], tmp / "wu_ml.pt", tmp, [21, 42, 63], msa_dir=msa_dir_new, boltz_worker=bz_w)
            fold_batch_boltz2_blind(seq, smis_40[:1], tmp, {}, seed=17, rec=3, steps=25, msa_path=msa_p_new, pocket_idx=p_idx, boltz_worker=bz_w)
            extract_px_trunks_subprocess(target, smis_40[:1], tmp / "wu_pxt.pt", tmp, n_cycle=1, layers=[15, 31, 47], px_worker=px_w, msa_dir=msa_dir_new)
            dt_warmup = time.time() - t_wu
            print(f"  [One-time startup+warmup] {dt_warmup:.1f}s", flush=True)

            mon_new = GPUMonitor(2.0).start()
            t_start = time.time()
            t0 = time.time()
            extract_ml3_trunks_subprocess(target, trunk_mode, smis_40, tmp / "a_ml.pt", tmp, [21, 42, 63], msa_dir=msa_dir_new, boltz_worker=bz_w)
            dt_a_ml = time.time() - t0
            t0 = time.time()
            extract_px_trunks_subprocess(target, smis_40, tmp / "a_pxt.pt", tmp, n_cycle=1, layers=[15, 31, 47], px_worker=px_w, msa_dir=msa_dir_new)
            dt_a_pxt = time.time() - t0
            t0 = time.time()
            fold_batch_boltz2_blind(seq, smis_10, tmp, {}, seed=18, rec=3, steps=25, msa_path=msa_p_new, pocket_idx=p_idx, require_pkt_ipsae=True, require_pkt_occ=True, require_g3_75=True, boltz_worker=bz_w)
            dt_a_bzf = time.time() - t0
            t0 = time.time()
            fold_batch_protenix_3d(target, smis_10, tmp / "a_pxf.json", {}, tmp, n_cycle=2, n_step=25, seed=18, require_pkt_occ=True, px_worker=px_w, msa_dir=msa_dir_new)
            dt_a_pxf = time.time() - t0
            dt_a_tot = time.time() - t_start
            gpu_new = mon_new.stop()
            print(f"[AFTER]  total={dt_a_tot:.1f}s (bz_ml3={dt_a_ml:.1f}s px_ml3={dt_a_pxt:.1f}s bz_fold={dt_a_bzf:.1f}s px_fold={dt_a_pxf:.1f}s) | {gpu_new}", flush=True)
        finally:
            bz_w.close()
            px_w.close()

        report = {
            "target": target,
            "n_screen": len(smis_40),
            "n_fold": len(smis_10),
            "kernels_enabled": boltz_use_kernels(),
            "one_time_warmup_s": round(dt_warmup, 1),
            "before": {
                "total_s": round(dt_b_tot, 1),
                "bz_ml3_s": round(dt_b_ml, 1), "px_ml3_s": round(dt_b_pxt, 1),
                "bz_fold_s": round(dt_b_bzf, 1), "px_fold_s": round(dt_b_pxf, 1),
                "gpu": gpu_old,
            },
            "after": {
                "total_s": round(dt_a_tot, 1),
                "bz_ml3_s": round(dt_a_ml, 1), "px_ml3_s": round(dt_a_pxt, 1),
                "bz_fold_s": round(dt_a_bzf, 1), "px_fold_s": round(dt_a_pxf, 1),
                "gpu": gpu_new,
            },
            "speedup_x": round(dt_b_tot / max(dt_a_tot, 1e-6), 2),
        }
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        print("\n=== BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["equiv", "bench-round"], required=True)
    ap.add_argument("--target", default="21er")
    ap.add_argument("--trunk-mode", default="blind")
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--msa-dir-old", default="/workspace-global/rep_stitching/msas")
    ap.add_argument("--msa-dir-new", default="/opt/rep_stitching/msas")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    bank = torch.load(Path(args.bank_pt), map_location="cpu", weights_only=False)
    strict = bank["strict_clean"].bool().tolist()
    smis = [bank["smiles"][i] for i, ok in enumerate(strict) if ok][:40]
    if args.mode == "equiv":
        run_equiv(args.target, args.trunk_mode, args.msa_dir_new, smis[:2], Path(args.out_json))
    else:
        run_bench_round(args.target, args.trunk_mode, args.msa_dir_old, args.msa_dir_new, smis[:40], Path(args.out_json))


if __name__ == "__main__":
    main()
