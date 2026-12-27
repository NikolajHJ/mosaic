#!/usr/bin/env python3
"""Long-lived Resident Boltz-2 GPU Worker (`venv-stitch`).

Eliminates cold Python/PyTorch/Boltz-2 checkpoint/CCD/MSA reloads between rounds:
  - Loads canonical CCD molecules (`load_canonicals`) ONCE at startup.
  - Parses each target's `.a3m` MSA file ONCE and reuses the pre-serialized `.npz` across all batches.
  - Loads `boltz2_conf.ckpt` ONCE and `boltz2_aff.ckpt` lazily ONCE (with automatic cuEquivariance
    kernel detection on SM >= 8.0 when `cuequivariance_torch` + `cuequivariance_ops_torch` are installed,
    automatically falling back to `use_kernels=False` on V100 / SM < 8.0 or absent kernels).
  - Supports `--offload-idle` (default ON for <=32 GB GPUs) so idle model weights sit in CPU RAM
    and move back onto GPU in ~0.25s over PCIe4, allowing 2-3 packed dual-active runs per 24 GB 4090!

Commands (newline-delimited JSON on stdin -> JSON response on original stdout fd):
  - `ping`
  - `ml3_trunks`    : extract multi-layer [21, 42, 63] rec=0 trunks into `cache_pt`
  - `single_trunks` : extract final-layer rec=0 trunks into `cache_pt`
  - `fold`          : run structure + affinity prediction (rec, steps, seed, msa_path, optional pdb save / cofold GNINA)
  - `quit`
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

# Isolate protocol stdout immediately so Boltz / Lightning / RDKit chatter can never corrupt JSON-lines!
_PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]
from pytorch_lightning import seed_everything
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
RDLogger.DisableLog("rdApp.*")

from v2_extract_wide_anchor_trunks import (
    BOLTZ_CACHE,
    boltz_use_kernels,
    load_target_meta,
)
from v2_iter11_wide_anchor_active import (
    check_3d_pass,
    compute_ipsae,
    compute_pkt_occ_pdb,
    score_cofold_gnina_pdb,
)


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


def _pool_sz(s_t: torch.Tensor, z_t: torch.Tensor, pt: torch.Tensor, lig_idx: torch.Tensor):
    z_pl = z_t[pt][:, lig_idx]
    z_pl_vec = torch.cat([z_pl.mean(1).reshape(-1), z_pl.max(1).values.reshape(-1)], dim=0).half().cpu()
    s_pkt_vec = s_t[pt].reshape(-1).half().cpu()
    s_lig_t = s_t[lig_idx]
    s_lig_vec = torch.cat([s_lig_t.mean(0), s_lig_t.max(0).values], dim=0).half().cpu()
    return z_pl_vec, s_pkt_vec, s_lig_vec


class ResidentBoltzWorker:
    def __init__(self, force_no_kernels: bool = False, offload_idle: Optional[bool] = None):
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("highest")
        torch.set_num_threads(4)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_kernels = boltz_use_kernels(force_no_kernels=force_no_kernels)
        self.amp_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        if offload_idle is None:
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
                if torch.cuda.is_available()
                else 0.0
            )
            self.offload_idle = bool(vram_gb > 0 and vram_gb <= 34.0)
        else:
            self.offload_idle = bool(offload_idle)

        t0 = time.time()
        from boltz.data.mol import load_canonicals
        self.mol_dir = BOLTZ_CACHE / "mols"
        self.ccd_path = BOLTZ_CACHE / "ccd.pkl"
        self.ccd = load_canonicals(self.mol_dir)
        self.msa_cache_dir = Path(tempfile.mkdtemp(prefix="boltz_res_msa_", dir="/tmp"))
        self._msa_npz_cache: dict[tuple[str, int], Path] = {}
        self._target_meta_cache: dict[str, tuple[str, list[int]]] = {}

        self.conf_model = self._load_conf_model()
        self.aff_model = None
        if not self.offload_idle and self.device.type == "cuda":
            self.conf_model.to(self.device)
        print(
            f"[RESIDENT-BOLTZ] Ready on {self.device} "
            f"(use_kernels={self.use_kernels}, amp={self.amp_dtype}, offload_idle={self.offload_idle}) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _load_conf_model(self):
        from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2
        from boltz.model.models.boltz2 import Boltz2

        dp = Boltz2DiffusionParams()
        dp.step_scale = 1.5
        pa = PairformerArgsV2()
        ma = MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)
        sa = BoltzSteeringParams()
        sa.fk_steering = False
        sa.physical_guidance_update = False
        model = Boltz2.load_from_checkpoint(
            BOLTZ_CACHE / "boltz2_conf.ckpt",
            strict=True,
            predict_args={
                "recycling_steps": 3,
                "sampling_steps": 25,
                "diffusion_samples": 1,
                "max_parallel_samples": 1,
                "write_confidence_summary": True,
                "write_full_pae": True,
                "write_full_pde": False,
            },
            map_location="cpu",
            diffusion_process_args=dataclasses.asdict(dp),
            ema=False,
            use_kernels=self.use_kernels,
            pairformer_args=dataclasses.asdict(pa),
            msa_args=dataclasses.asdict(ma),
            steering_args=dataclasses.asdict(sa),
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def _ensure_aff_model(self):
        if self.aff_model is not None:
            return self.aff_model
        from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2
        from boltz.model.models.boltz2 import Boltz2

        t0 = time.time()
        dp = Boltz2DiffusionParams()
        dp.step_scale = 1.5
        pa = PairformerArgsV2()
        ma = MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)
        sa = BoltzSteeringParams()
        sa.fk_steering = False
        sa.physical_guidance_update = False
        sa.contact_guidance_update = False
        model = Boltz2.load_from_checkpoint(
            BOLTZ_CACHE / "boltz2_aff.ckpt",
            strict=True,
            predict_args={
                "recycling_steps": 5,
                "sampling_steps": 25,
                "diffusion_samples": 1,
                "max_parallel_samples": 1,
                "write_confidence_summary": False,
                "write_full_pae": False,
                "write_full_pde": False,
            },
            map_location="cpu",
            diffusion_process_args=dataclasses.asdict(dp),
            ema=False,
            use_kernels=self.use_kernels,
            pairformer_args=dataclasses.asdict(pa),
            msa_args=dataclasses.asdict(ma),
            steering_args=dataclasses.asdict(sa),
            affinity_mw_correction=True,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.aff_model = model
        print(f"[RESIDENT-BOLTZ] Loaded boltz2_aff.ckpt (use_kernels={self.use_kernels}) in {time.time() - t0:.1f}s", flush=True)
        return self.aff_model

    def _activate(self, which: str):
        if self.device.type != "cuda":
            return
        if which == "conf":
            if self.aff_model is not None and self.offload_idle:
                self.aff_model.to("cpu")
                torch.cuda.empty_cache()
            self.conf_model.to(self.device)
        elif which == "aff":
            if self.offload_idle:
                self.conf_model.to("cpu")
                torch.cuda.empty_cache()
            self._ensure_aff_model().to(self.device)
        elif which == "none":
            if self.offload_idle:
                self.conf_model.to("cpu")
                if self.aff_model is not None:
                    self.aff_model.to("cpu")
                torch.cuda.empty_cache()

    def _get_cached_msa_npz(self, msa_path: Optional[str], max_msa_seqs: int) -> Optional[Path]:
        if not msa_path or msa_path == "empty":
            return None
        p = Path(msa_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"MSA file not found: {p}")
        key = (str(p), int(max_msa_seqs))
        cached = self._msa_npz_cache.get(key)
        if cached is not None and cached.exists():
            return cached
        from boltz.data.parse.a3m import parse_a3m
        from boltz.data.parse.csv import parse_csv

        t0 = time.time()
        if p.suffix == ".a3m":
            msa = parse_a3m(p, taxonomy=None, max_seqs=max_msa_seqs)
        elif p.suffix == ".csv":
            msa = parse_csv(p, max_seqs=max_msa_seqs)
        else:
            raise RuntimeError(f"Unsupported MSA suffix: {p.suffix}")
        h = hashlib.md5(f"{p}:{max_msa_seqs}".encode()).hexdigest()[:12]
        out_npz = self.msa_cache_dir / f"msa_{h}.npz"
        msa.dump(out_npz)
        self._msa_npz_cache[key] = out_npz
        print(f"[RESIDENT-BOLTZ] Cached parsed MSA {p.name} (max_seqs={max_msa_seqs}) in {time.time() - t0:.2f}s", flush=True)
        return out_npz

    def _preprocess_yamls(
        self,
        yaml_paths: list[Path],
        out_dir: Path,
        msa_path: Optional[str],
        max_msa_seqs: int,
    ) -> Path:
        from boltz.data.types import Manifest, Record
        from boltz.main import process_input

        msa_dir = out_dir / "msa"
        proc_dir = out_dir / "processed"
        records_dir = proc_dir / "records"
        structure_dir = proc_dir / "structures"
        processed_msa_dir = proc_dir / "msa"
        processed_constraints_dir = proc_dir / "constraints"
        processed_templates_dir = proc_dir / "templates"
        processed_mols_dir = proc_dir / "mols"
        predictions_dir = out_dir / "predictions"
        for d in (
            msa_dir, records_dir, structure_dir, processed_msa_dir,
            processed_constraints_dir, processed_templates_dir, processed_mols_dir, predictions_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        cached_msa_npz = self._get_cached_msa_npz(msa_path, max_msa_seqs=max_msa_seqs)
        if cached_msa_npz is not None:
            for yp in yaml_paths:
                dst = processed_msa_dir / f"{yp.stem}_0.npz"
                if not dst.exists():
                    try:
                        os.link(cached_msa_npz, dst)
                    except OSError:
                        shutil.copy2(cached_msa_npz, dst)

        with patch.object(AllChem, "Descriptors", Descriptors, create=True):
            for yp in yaml_paths:
                process_input(
                    path=yp,
                    ccd=self.ccd,
                    msa_dir=msa_dir,
                    mol_dir=self.mol_dir,
                    boltz2=True,
                    use_msa_server=False,
                    msa_server_url="",
                    msa_pairing_strategy="greedy",
                    msa_server_username=None,
                    msa_server_password=None,
                    api_key_header=None,
                    api_key_value=None,
                    max_msa_seqs=max_msa_seqs,
                    processed_msa_dir=processed_msa_dir,
                    processed_constraints_dir=processed_constraints_dir,
                    processed_templates_dir=processed_templates_dir,
                    processed_mols_dir=processed_mols_dir,
                    structure_dir=structure_dir,
                    records_dir=records_dir,
                )

        records = [Record.load(p) for p in sorted(records_dir.glob("*.json"))]
        Manifest(records).dump(proc_dir / "manifest.json")
        return proc_dir

    def _get_target_meta(self, target: str) -> tuple[str, list[int]]:
        key = target.lower()
        if key not in self._target_meta_cache:
            self._target_meta_cache[key] = load_target_meta(target)
        return self._target_meta_cache[key]

    @torch.no_grad()
    def handle_trunks(self, req: dict[str, Any], multilayer: bool) -> dict[str, Any]:
        from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
        from boltz.data.types import Manifest

        t0 = time.time()
        target = str(req["target"])
        trunk_mode = str(req.get("trunk_mode", "pocket"))
        smis = list(req["smiles"])
        cache_p = Path(req["cache_pt"])
        rec = int(req.get("rec", 0))
        msa_path = req.get("msa_path") or None
        layers = [int(x) for x in req.get("layers", [21, 42, 63])]

        cache = torch.load(cache_p, map_location="cpu", weights_only=False) if cache_p.exists() else {}
        if multilayer:
            todo = [s for s in smis if s not in cache or not all(li in cache[s].get("layers", {}) for li in layers)]
        else:
            todo = [s for s in smis if s not in cache]
        if not todo:
            return {"ok": True, "n_extracted": 0, "n_cached": len(cache), "elapsed_s": 0.0}

        seq, ppos = self._get_target_meta(target)
        tmp_dir = Path(tempfile.mkdtemp(prefix="res_bz_trk_", dir="/tmp"))
        hooks = []
        try:
            yd = tmp_dir / "y"
            od = tmp_dir / "o"
            yd.mkdir()
            msa_val = str(Path(msa_path).resolve()) if msa_path else "empty"
            cstr = ", ".join(f"[A, {p}]" for p in ppos)
            id2s = {}
            yaml_paths = []
            for i, s in enumerate(todo):
                rid = f"t_{i:04d}"
                id2s[rid] = s
                y = (
                    "version: 1\nsequences:\n"
                    f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                    f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                )
                if trunk_mode == "pocket":
                    y += (
                        "constraints:\n  - pocket:\n      binder: B\n"
                        f"      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
                    )
                yp = yd / f"{rid}.yaml"
                yp.write_text(y)
                yaml_paths.append(yp)

            t_pre = time.time()
            proc_dir = self._preprocess_yamls(
                yaml_paths, od, msa_path=msa_path, max_msa_seqs=1024 if msa_path else 1
            )
            dt_pre = time.time() - t_pre

            dm = Boltz2InferenceDataModule(
                manifest=Manifest.load(proc_dir / "manifest.json"),
                target_dir=proc_dir / "structures",
                msa_dir=proc_dir / "msa",
                mol_dir=self.mol_dir,
                num_workers=0,
                constraints_dir=proc_dir / "constraints" if (proc_dir / "constraints").exists() else None,
                template_dir=proc_dir / "templates" if (proc_dir / "templates").exists() else None,
                extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
            )
            dm.setup("predict")

            self._activate("conf")
            model = self.conf_model
            model.skip_run_structure = True
            model.confidence_prediction = False
            model.affinity_prediction = False
            model.msa_module.subsample_msa = False

            p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=self.device)
            cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=self.device) < 8.0

            pf_mod = model.pairformer_module._orig_mod if getattr(model, "is_pairformer_compiled", False) else model.pairformer_module
            n_blocks = len(pf_mod.layers)
            valid_layers = sorted(set(min(max(0, l), n_blocks - 1) for l in layers)) if multilayer else [n_blocks - 1]
            captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if multilayer:
                for l_idx in valid_layers:
                    if l_idx == n_blocks - 1:
                        continue

                    def _make_hook(li):
                        def _hook(_mod, _inp, out):
                            s_out, z_out = out
                            captured[li] = (s_out[0].detach().float(), z_out[0].detach().float())
                        return _hook

                    hooks.append(pf_mod.layers[l_idx].register_forward_hook(_make_hook(l_idx)))

            n_ok = 0
            for b in dm.predict_dataloader():
                rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
                s = id2s[rid]
                captured.clear()
                bd = _to_device(b, self.device)
                with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                    o = model(bd, recycling_steps=rec)
                s_fin, z_fin = o["s"][0].float(), o["z"][0].float()
                cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
                pad = bd["token_pad_mask"][0].bool()
                prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
                lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
                pt = prot_idx[p_idx]
                c_mean = float(cp[pt][:, lig_idx].max(0).values.mean().item())

                if multilayer:
                    layers_entry = dict(cache.get(s, {}).get("layers", {}))
                    for li in valid_layers:
                        s_l, z_l = (s_fin, z_fin) if li == n_blocks - 1 else captured[li]
                        zv, spv, slv = _pool_sz(s_l, z_l, pt, lig_idx)
                        layers_entry[li] = {"z_pl": zv, "s_pkt": spv, "s_lig": slv}
                    all_li = sorted(layers_entry.keys())
                    fin = layers_entry[all_li[-1]]
                    cache[s] = {
                        "z_pl": fin["z_pl"],
                        "s_pkt": fin["s_pkt"],
                        "s_lig": fin["s_lig"],
                        "c_mean": c_mean,
                        "layer_indices": all_li,
                        "layers": layers_entry,
                    }
                else:
                    zv, spv, slv = _pool_sz(s_fin, z_fin, pt, lig_idx)
                    cache[s] = {"z_pl": zv, "s_pkt": spv, "s_lig": slv, "c_mean": c_mean}
                captured.clear()
                n_ok += 1

            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_s = cache_p.with_suffix(".pt.tmp")
            torch.save(cache, tmp_s)
            tmp_s.rename(cache_p)
            return {
                "ok": True,
                "n_extracted": n_ok,
                "n_cached": len(cache),
                "preproc_s": round(dt_pre, 2),
                "elapsed_s": round(time.time() - t0, 2),
            }
        finally:
            for h in hooks:
                h.remove()
            self._activate("none")
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @torch.no_grad()
    def handle_fold(self, req: dict[str, Any]) -> dict[str, Any]:
        from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
        from boltz.data.types import Manifest
        from boltz.data.write.writer import BoltzAffinityWriter, BoltzWriter

        t0 = time.time()
        seq = str(req["seq"])
        smis = list(req["smiles"])
        seed = int(req.get("seed", 17))
        rec = int(req.get("rec", 3))
        steps = int(req.get("steps", 25))
        aff_steps = int(req.get("affinity_steps", steps))
        diff_samples = int(req.get("diffusion_samples", 1))
        diff_samples_aff = int(req.get("diffusion_samples_affinity", 1))
        msa_path = req.get("msa_path") or None
        pocket_idx = req.get("pocket_idx")
        require_cofold_gnina = bool(req.get("require_cofold_gnina", False))
        save_pdb_dir = Path(req["save_pdb_dir"]) if req.get("save_pdb_dir") else None
        pdb_prefix = str(req.get("pdb_prefix", ""))

        if not smis:
            return {"ok": True, "rows": {}, "elapsed_s": 0.0}

        tmp_dir = Path(tempfile.mkdtemp(prefix="res_bz_fold_", dir="/tmp"))
        try:
            yd = tmp_dir / "yamls"
            od = tmp_dir / "out"
            yd.mkdir()
            msa_val = str(Path(msa_path).resolve()) if msa_path else "empty"
            cid2s = {}
            yaml_paths = []
            for s in smis:
                cid = f"c_{hashlib.sha256(s.encode()).hexdigest()[:12]}"
                cid2s[cid] = s
                y = (
                    "version: 1\nsequences:\n"
                    f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: {msa_val}\n"
                    f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                    "properties:\n  - affinity:\n      binder: B\n"
                )
                yp = yd / f"{cid}.yaml"
                yp.write_text(y)
                yaml_paths.append(yp)

            t_pre = time.time()
            proc_dir = self._preprocess_yamls(
                yaml_paths, od, msa_path=msa_path, max_msa_seqs=8192 if msa_path else 1
            )
            dt_pre = time.time() - t_pre

            manifest = Manifest.load(proc_dir / "manifest.json")
            pred_root = od / "predictions"
            pred_root.mkdir(parents=True, exist_ok=True)

            # Phase 1: Structure + Confidence + PAE prediction
            t_st = time.time()
            seed_everything(seed)
            self._activate("conf")
            cm = self.conf_model
            cm.skip_run_structure = False
            cm.confidence_prediction = True
            cm.affinity_prediction = False
            cm.msa_module.subsample_msa = True
            cm.predict_args = {
                "recycling_steps": rec,
                "sampling_steps": steps,
                "diffusion_samples": diff_samples,
                "max_parallel_samples": 1,
                "write_confidence_summary": True,
                "write_full_pae": True,
                "write_full_pde": False,
            }
            dm_struct = Boltz2InferenceDataModule(
                manifest=manifest,
                target_dir=proc_dir / "structures",
                msa_dir=proc_dir / "msa",
                mol_dir=self.mol_dir,
                num_workers=0,
                constraints_dir=proc_dir / "constraints" if (proc_dir / "constraints").exists() else None,
                template_dir=proc_dir / "templates" if (proc_dir / "templates").exists() else None,
                extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
            )
            dm_struct.setup("predict")
            writer = BoltzWriter(
                data_dir=proc_dir / "structures",
                output_dir=pred_root,
                output_format="pdb",
                boltz2=True,
                write_embeddings=False,
            )
            for bi, b in enumerate(dm_struct.predict_dataloader()):
                bd = _to_device(b, self.device)
                with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                    pred = cm.predict_step(bd, bi)
                writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)
            dt_st = time.time() - t_st

            # Phase 2: Affinity prediction (reusing resident aff_model!)
            t_af = time.time()
            aff_records = [
                r for r in manifest.records
                if r.affinity and (pred_root / r.id / f"pre_affinity_{r.id}.npz").exists()
            ]
            if aff_records:
                self._activate("aff")
                am = self.aff_model
                am.msa_module.subsample_msa = True
                am.predict_args = {
                    "recycling_steps": 5,
                    "sampling_steps": aff_steps,
                    "diffusion_samples": diff_samples_aff,
                    "max_parallel_samples": 1,
                    "write_confidence_summary": False,
                    "write_full_pae": False,
                    "write_full_pde": False,
                }
                dm_aff = Boltz2InferenceDataModule(
                    manifest=Manifest(aff_records),
                    target_dir=pred_root,
                    msa_dir=proc_dir / "msa",
                    mol_dir=self.mol_dir,
                    num_workers=0,
                    constraints_dir=proc_dir / "constraints" if (proc_dir / "constraints").exists() else None,
                    template_dir=proc_dir / "templates" if (proc_dir / "templates").exists() else None,
                    extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
                    override_method="other",
                    affinity=True,
                )
                dm_aff.setup("predict")
                aff_writer = BoltzAffinityWriter(
                    data_dir=proc_dir / "structures",
                    output_dir=pred_root,
                )
                for bi, b in enumerate(dm_aff.predict_dataloader()):
                    bd = _to_device(b, self.device)
                    with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                        pred = am.predict_step(bd, bi)
                    aff_writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)
            dt_af = time.time() - t_af

            if save_pdb_dir is not None:
                save_pdb_dir.mkdir(parents=True, exist_ok=True)

            rows = {}
            for cid, s in cid2s.items():
                cdir = pred_root / cid
                conf_p = cdir / f"confidence_{cid}_model_0.json"
                aff_p = cdir / f"affinity_{cid}.json"
                pae_p = cdir / f"pae_{cid}_model_0.npz"
                pdb_p = cdir / f"{cid}_model_0.pdb"
                if conf_p.exists() and aff_p.exists() and pae_p.exists() and pdb_p.exists():
                    cf, af = json.loads(conf_p.read_text()), json.loads(aff_p.read_text())
                    m = Chem.MolFromSmiles(s)
                    row = {
                        "ok": True,
                        "smiles": s,
                        "ipsae": compute_ipsae(pae_p, len(seq)),
                        "iptm": round(float(cf.get("iptm", 0.0)), 4),
                        "aff_prob": round(float(af.get("affinity_probability_binary", 0.0)), 4),
                        "aff_val": round(float(af.get("affinity_pred_value", 0.0)), 4),
                        "g3": check_3d_pass(pdb_p, vdw_scale=0.65),
                        "g3_75": check_3d_pass(pdb_p, vdw_scale=0.75),
                        "qed": round(float(QED.qed(m)), 3) if m else 0.0,
                        "sa": round(float(sascorer.calculateScore(m)), 2) if m else 5.0,
                        "mw": round(float(Descriptors.MolWt(m)), 1) if m else 0.0,
                    }
                    if pocket_idx is not None:
                        row["pkt_ipsae"] = compute_ipsae(pae_p, len(seq), pocket_idx=pocket_idx)
                        row["pkt_occ"] = compute_pkt_occ_pdb(pdb_p, pocket_idx)
                    if require_cofold_gnina:
                        row.update(score_cofold_gnina_pdb(pdb_p, s))
                    if save_pdb_dir is not None:
                        dst_pdb = save_pdb_dir / f"{pdb_prefix}{cid}.pdb"
                        shutil.copy2(pdb_p, dst_pdb)
                        row["pdb_path"] = str(dst_pdb)
                    rows[s] = row
                else:
                    rows[s] = {"ok": False, "smiles": s}

            return {
                "ok": True,
                "rows": rows,
                "preproc_s": round(dt_pre, 2),
                "struct_s": round(dt_st, 2),
                "aff_s": round(dt_af, 2),
                "elapsed_s": round(time.time() - t0, 2),
            }
        finally:
            self._activate("none")
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def cleanup(self):
        shutil.rmtree(self.msa_cache_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--offload-idle", choices=["auto", "true", "false"], default="auto")
    args = ap.parse_args()

    offload = None if args.offload_idle == "auto" else (args.offload_idle == "true")
    worker = ResidentBoltzWorker(force_no_kernels=args.no_kernels, offload_idle=offload)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "ping":
                    resp = {
                        "ok": True,
                        "info": {
                            "device": str(worker.device),
                            "use_kernels": worker.use_kernels,
                            "offload_idle": worker.offload_idle,
                        },
                    }
                elif cmd == "ml3_trunks":
                    resp = worker.handle_trunks(req, multilayer=True)
                elif cmd == "single_trunks":
                    resp = worker.handle_trunks(req, multilayer=False)
                elif cmd == "fold":
                    resp = worker.handle_fold(req)
                elif cmd == "quit":
                    _PROTO_OUT.write(json.dumps({"ok": True}) + "\n")
                    _PROTO_OUT.flush()
                    break
                else:
                    resp = {"ok": False, "error": f"Unknown cmd: {cmd}"}
            except Exception as exc:
                resp = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
            _PROTO_OUT.write(json.dumps(resp) + "\n")
            _PROTO_OUT.flush()
    finally:
        worker.cleanup()


if __name__ == "__main__":
    main()
