#!/usr/bin/env python3
"""Long-lived Resident Protenix Base v1.0.0 GPU Worker (`venv-px`).

Eliminates cold Python/PyTorch/Protenix checkpoint/`components.cif` reloads between rounds:
  - Loads `protenix_base_default_v1.0.0.pt` ONCE into memory (with optional `--offload-idle`
    moving the ~1.6 GB weights to CPU RAM between calls so 2-3 packed dual-active jobs share
    one 24 GB RTX 4090 effortlessly!).
  - Keeps `components.cif` warm in Protenix's process-level CCD cache forever.
  - Handles both `trunks` (`N_cycle=1`, optional multi-layer `[15, 31, 47]`) and `fold`
    (full 3D diffusion `N_cycle`, `N_step`, `seed` with optional on-the-fly trunk capture on
    the already-featurized `feat` tensor!).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

# Isolate protocol stdout immediately so Protenix logs can never corrupt JSON-lines!
_PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

OFFICIAL_PX = Path(os.environ.get("APTS_PROTENIX_ROOT", "/opt/bachelor-latent-study-20261217/official-px"))
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

if (OFFICIAL_PX / "feature-deps").exists():
    sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import RDLogger
from rdkit.Chem import AllChem

from configs.configs_base import configs as px_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import Protenix, update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device

from mypc_gpu_oracle_worker import get_pocket_json
from mypc_protenix_full3d_audit import (
    compute_ipsae_from_pae,
    compute_pkt_ipsae_from_pae,
    exp_crystal_contacts,
)

RDLogger.DisableLog("rdApp.*")
MODEL_NAME = "protenix_base_default_v1.0.0"
CHECKPOINT = OFFICIAL_PX / "checkpoint" / f"{MODEL_NAME}.pt"

_ORIG_EMBED = AllChem.EmbedMolecule


class ResidentProtenixWorker:
    def __init__(self, offload_idle: Optional[bool] = None):
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.run_dtype = "bf16" if use_bf16 else "fp16"
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16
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
        config = parse_configs(
            {**px_base, "data": data_configs, **inference_configs, "model_name": MODEL_NAME},
            fill_required_with_null=True,
        )
        config.update(ConfigDict(model_configs[MODEL_NAME]))
        config.seeds = [17]
        config.model.N_cycle = 1
        config.sample_diffusion.N_sample = 1
        config.sample_diffusion.N_step = 25
        config.dtype = self.run_dtype
        config.use_msa = True
        config.use_template = False
        config.use_rna_msa = False
        config.use_seeds_in_json = False
        config.triangle_attention = "torch"
        config.triangle_multiplicative = "torch"
        config.enable_diffusion_shared_vars_cache = True
        config.enable_efficient_fusion = False

        model = Protenix(config)
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
        model.load_state_dict(params, strict=False)
        del ckpt, params
        gc.collect()
        model = model.eval().requires_grad_(False)
        if not self.offload_idle:
            model = model.to(self.device)
        self.model = model
        self.config = config
        self._target_cache: dict[str, dict[str, Any]] = {}
        print(
            f"[RESIDENT-PROTENIX] Ready on {self.device} "
            f"(dtype={self.run_dtype}, offload_idle={self.offload_idle}) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _to_gpu(self):
        if self.device.type == "cuda":
            self.model.to(self.device)

    def _offload(self):
        if self.offload_idle and self.device.type == "cuda":
            self.model.to("cpu")
            torch.cuda.empty_cache()

    def _get_target_info(self, target: str) -> dict[str, Any]:
        key = target.lower()
        if key not in self._target_cache:
            pkt = get_pocket_json(target)
            seq = pkt["protein_sequence"]
            ppos = sorted({int(r["sequence_position"]) for r in pkt["residues"]})
            exp_c = exp_crystal_contacts(target, cutoff=4.0)
            self._target_cache[key] = {
                "seq": seq,
                "n_protein": len(seq),
                "ppos": ppos,
                "pidx_list": [p - 1 for p in ppos],
                "exp_c": exp_c,
            }
        return self._target_cache[key]

    @torch.no_grad()
    def handle_trunks(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        target = str(req["target"])
        smis = list(req["smiles"])
        cache_p = Path(req["cache_pt"])
        n_cycle = int(req.get("n_cycle", 1))
        seed = int(req.get("seed", 17))
        layer_list = sorted({int(x) for x in (req.get("layers") or [])})
        msa_dir = Path(req.get("msa_dir") or os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))

        cache = torch.load(cache_p, map_location="cpu", weights_only=False) if cache_p.exists() else {}
        todo = [s for s in smis if s not in cache or (layer_list and not all(li in cache[s].get("layers", {}) for li in layer_list))]
        if not todo:
            return {"ok": True, "n_extracted": 0, "n_cached": len(cache), "elapsed_s": 0.0}

        tinfo = self._get_target_info(target)
        seq = tinfo["seq"]
        n_protein = tinfo["n_protein"]
        pidx = torch.tensor(tinfo["pidx_list"], dtype=torch.long, device=self.device)
        msa_p = msa_dir / f"{target.lower()}.a3m"
        use_msa = msa_p.exists() and msa_p.stat().st_size > 100

        bin_params = sample_confidence.get_bin_params(self.config.loss.distogram)
        pchain: dict[str, Any] = {"sequence": seq, "count": 1}
        if use_msa:
            pchain["unpairedMsaPath"] = str(msa_p)
        entries = [
            {
                "name": f"pxw_{i:04d}",
                "sequences": [
                    {"proteinChain": dict(pchain)},
                    {"ligand": {"ligand": s, "count": 1}},
                ],
            }
            for i, s in enumerate(todo)
        ]

        def _pack_sz(s_t: torch.Tensor, z_t: torch.Tensor, lig_idx: torch.Tensor) -> dict:
            s_f = s_t.detach().float().squeeze(0) if s_t.dim() == 3 else s_t.detach().float()
            z_f = z_t.detach().float().squeeze(0) if z_t.dim() == 4 else z_t.detach().float()
            z_sub = z_f[pidx][:, lig_idx]
            z_pl_vec = torch.cat(
                [z_sub.mean(1).reshape(-1), z_sub.max(1).values.reshape(-1)], dim=0
            ).half().cpu()
            s_pkt_vec = s_f[pidx].reshape(-1).half().cpu()
            s_lig_t = s_f[lig_idx]
            s_lig_vec = torch.cat([s_lig_t.mean(0), s_lig_t.max(0).values], dim=0).half().cpu()
            return {"z_pl": z_pl_vec, "s_pkt": s_pkt_vec, "s_lig": s_lig_vec}

        def _seeded_embed(mol, *args, **kwargs):
            kwargs["randomSeed"] = seed + int(bool(kwargs.get("useRandomCoords", False)))
            return _ORIG_EMBED(mol, *args, **kwargs)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(entries, tf)
            json_path = tf.name

        cur_state: dict[str, Any] = {"lig_idx": None, "cap": {}}
        hooks = []
        try:
            self._to_gpu()
            if layer_list:
                blocks = self.model.pairformer_stack.blocks
                for li in layer_list:
                    def _make_hook(l_idx: int):
                        def _hook(_mod, _inp, output):
                            lidx = cur_state["lig_idx"]
                            if lidx is None:
                                return
                            s_out, z_out = output
                            cur_state["cap"][l_idx] = _pack_sz(s_out, z_out, lidx)
                        return _hook
                    hooks.append(blocks[li].register_forward_hook(_make_hook(li)))

            self.config.input_json_path = json_path
            self.config.seeds = [seed]
            self.config.use_msa = use_msa
            self.config.model.N_cycle = n_cycle
            dataset = InferenceDataset(self.config)

            n_ok = 0
            with patch.object(AllChem, "EmbedMolecule", side_effect=_seeded_embed):
                for i, smi in enumerate(todo):
                    seed_everything(seed=seed, deterministic=False)
                    try:
                        data, _, err = dataset[i]
                        if err:
                            continue
                        feat = to_device(data["input_feature_dict"], self.device)
                        feat = self.model.relative_position_encoding.generate_relp(feat)
                        feat = update_input_feature_dict(feat)
                        n_tok = int(feat["residue_index"].shape[-1])
                        if n_tok <= n_protein:
                            continue
                        lig_idx = torch.arange(n_protein, n_tok, device=self.device)
                        cur_state["lig_idx"] = lig_idx
                        cur_state["cap"] = {}
                        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device.type == "cuda")):
                            _, s, z = self.model.get_pairformer_output(
                                input_feature_dict=feat, N_cycle=n_cycle, inplace_safe=True
                            )
                            dist_logits = self.model.distogram_head(z)
                            p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                        cur_state["lig_idx"] = None
                        p_f = p_cont.float().squeeze(0) if p_cont.dim() == 3 else p_cont.float()
                        c_mean = float(p_f[pidx][:, lig_idx].max(0).values.mean().item())
                        rec = _pack_sz(s, z, lig_idx)
                        rec["c_mean"] = c_mean
                        if layer_list:
                            if not all(li in cur_state["cap"] for li in layer_list):
                                continue
                            merged_px = dict(cache.get(smi, {}).get("layers", {}))
                            merged_px.update(cur_state["cap"])
                            rec["layers"] = merged_px
                        cache[smi] = rec
                        n_ok += 1
                    except Exception as exc:
                        cur_state["lig_idx"] = None
                        print(f"[RESIDENT-PROTENIX trunks] ERR mol {i}: {str(exc)[:140]}", flush=True)

            cache_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_p.with_suffix(".pt.tmp")
            torch.save(cache, tmp)
            tmp.rename(cache_p)
            return {
                "ok": True,
                "n_extracted": n_ok,
                "n_cached": len(cache),
                "elapsed_s": round(time.time() - t0, 2),
            }
        finally:
            for h in hooks:
                h.remove()
            if os.path.exists(json_path):
                os.remove(json_path)
            self._offload()

    @torch.no_grad()
    def handle_fold(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        target = str(req["target"])
        smis = list(req["smiles"])
        n_cycle = int(req.get("n_cycle", 2))
        n_step = int(req.get("n_step", 25))
        seed = int(req.get("seed", 17))
        msa_dir = Path(req.get("msa_dir") or os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
        if not smis:
            return {"ok": True, "rows": {}, "elapsed_s": 0.0}

        tinfo = self._get_target_info(target)
        seq = tinfo["seq"]
        n_protein = tinfo["n_protein"]
        pidx_list = tinfo["pidx_list"]
        pidx = torch.tensor(pidx_list, dtype=torch.long, device=self.device)
        exp_c = tinfo["exp_c"]
        pkt_1b = {int(p) + 1 for p in pidx_list}

        msa_p = msa_dir / f"{target.lower()}.a3m"
        use_msa = msa_p.exists() and msa_p.stat().st_size > 100
        pchain: dict[str, Any] = {"sequence": seq, "count": 1}
        if use_msa:
            pchain["unpairedMsaPath"] = str(msa_p)
        entries = [
            {
                "name": f"px3d_{target.lower()}_{i:03d}",
                "sequences": [
                    {"proteinChain": dict(pchain)},
                    {"ligand": {"ligand": s, "count": 1}},
                ],
            }
            for i, s in enumerate(smis)
        ]

        def _seeded_embed(mol, *args, **kwargs):
            kwargs["randomSeed"] = seed + int(bool(kwargs.get("useRandomCoords", False)))
            return _ORIG_EMBED(mol, *args, **kwargs)

        def _f(val, default=0.0):
            if val is None:
                return default
            if isinstance(val, torch.Tensor):
                return float(val.detach().cpu().reshape(-1)[0].item())
            return float(val)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(entries, tf)
            json_path = tf.name

        rows: dict[str, dict[str, Any]] = {}
        try:
            self._to_gpu()
            self.config.input_json_path = json_path
            self.config.seeds = [seed]
            self.config.use_msa = use_msa
            self.config.model.N_cycle = n_cycle
            self.config.sample_diffusion.N_step = n_step
            self.config.sample_diffusion.N_sample = 1
            dataset = InferenceDataset(self.config)

            with patch.object(AllChem, "EmbedMolecule", side_effect=_seeded_embed):
                for i, smi in enumerate(smis):
                    seed_everything(seed=seed, deterministic=False)
                    try:
                        data, _, err = dataset[i]
                        if err:
                            rows[smi] = {"px3d_ok": False, "px3d_err": str(err)[:120]}
                            continue
                        feat = to_device(data["input_feature_dict"], self.device)
                        feat = self.model.relative_position_encoding.generate_relp(feat)
                        feat = update_input_feature_dict(feat)
                        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device.type == "cuda")):
                            pred_dict, _, _ = self.model.main_inference_loop(
                                input_feature_dict=feat,
                                label_dict=None,
                                N_cycle=n_cycle,
                                mode="inference",
                                inplace_safe=True,
                            )
                        sc = pred_dict["summary_confidence"][0]
                        fd = pred_dict["full_data"][0]

                        pae = np.squeeze(fd["token_pair_pae"].detach().float().cpu().numpy())
                        ipsae = compute_ipsae_from_pae(pae, n_protein=n_protein, pae_cut=10.0)
                        pkt_ipsae = compute_pkt_ipsae_from_pae(pae, n_protein=n_protein, pocket_idx=pidx_list, pae_cut=10.0)
                        iptm = round(_f(sc.get("iptm")), 4)
                        ptm = round(_f(sc.get("ptm")), 4)
                        rscore = round(_f(sc.get("ranking_score")), 4)
                        has_clash = int(round(_f(sc.get("has_clash"))))

                        atom_is_poly = np.squeeze(fd["atom_is_polymer"].detach().cpu().numpy()).astype(bool)
                        atom_plddt = np.squeeze(fd["atom_plddt"].detach().float().cpu().numpy())
                        lig_mask = ~atom_is_poly
                        lig_plddt = round(float(atom_plddt[lig_mask].mean()) if lig_mask.any() else 0.0, 4)

                        coords = np.squeeze(fd["atom_coordinate"].detach().float().cpu().numpy())
                        a2t = np.squeeze(fd["atom_to_token_idx"].detach().cpu().numpy()).astype(int)
                        prot_xyz = coords[atom_is_poly]
                        prot_tok = a2t[atom_is_poly]
                        lig_xyz = coords[lig_mask]
                        if len(prot_xyz) > 0 and len(lig_xyz) > 0:
                            d2 = ((prot_xyz[:, None, :] - lig_xyz[None, :, :]) ** 2).sum(axis=-1)
                            hit_toks = set((prot_tok[d2.min(axis=1) <= 16.0] + 1).tolist())
                        else:
                            hit_toks = set()
                        pkt_jacc = round(len(hit_toks & exp_c) / max(len(hit_toks | exp_c), 1), 4)
                        pkt_occ = round(len(hit_toks & pkt_1b) / max(len(hit_toks), 1), 4)

                        cp = fd["contact_probs"].detach().float()
                        if cp.dim() == 3:
                            cp = cp[0]
                        lig_tok = torch.arange(n_protein, cp.shape[0], device=cp.device)
                        c_pl = cp[pidx.to(cp.device)][:, lig_tok]
                        px_c = round(float(c_pl.mean().item()), 4)

                        rows[smi] = {
                            "px3d_ok": True,
                            "px3d_ipsae": ipsae,
                            "px3d_pkt_ipsae": pkt_ipsae,
                            "px3d_iptm": iptm,
                            "px3d_ptm": ptm,
                            "px3d_lig_plddt": lig_plddt,
                            "px3d_ranking_score": rscore,
                            "px3d_has_clash": has_clash,
                            "px3d_pkt_jacc_exp": pkt_jacc,
                            "px3d_pkt_occ": pkt_occ,
                            "px3d_n_contacts": len(hit_toks),
                            "px_contact_3drun": px_c,
                        }
                    except Exception as exc:
                        rows[smi] = {"px3d_ok": False, "px3d_err": str(exc)[:180]}
                        print(f"[RESIDENT-PROTENIX fold] ERR mol {i}: {str(exc)[:140]}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            return {"ok": True, "rows": rows, "elapsed_s": round(time.time() - t0, 2)}
        finally:
            if os.path.exists(json_path):
                os.remove(json_path)
            self._offload()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offload-idle", choices=["auto", "true", "false"], default="auto")
    args = ap.parse_args()

    offload = None if args.offload_idle == "auto" else (args.offload_idle == "true")
    worker = ResidentProtenixWorker(offload_idle=offload)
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
                        "dtype": worker.run_dtype,
                        "offload_idle": worker.offload_idle,
                    },
                }
            elif cmd == "trunks":
                resp = worker.handle_trunks(req)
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


if __name__ == "__main__":
    main()
