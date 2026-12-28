#!/usr/bin/env python3
"""Incremental, multi-worker collector for 1,500 21ER Boltz-2 post-diffusion anchors.

Saves exact float32 post-diffusion readout features (`z_conf_pl`, `z_conf_lp`, `s_conf_lig`,
`g1_pre`, `g2_pre`, `x_pred`, plus max-pooled & pocket views and all scalar scores) in
atomic 25-molecule chunks so downstream scripts can read completed anchors live as they land.

Multiple GPU workers (e.g., V100 + A100 in parallel) share one lock-free POSIX `O_CREAT|O_EXCL`
chunk queue under `<out-dir>/claims/` and load Boltz-2 ONCE per worker job (zero reloads).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")

import numpy as np
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

from pytorch_lightning import seed_everything
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
RDLogger.DisableLog("rdApp.*")

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
sys.path.insert(0, str(APTS_ROOT / "scripts"))

from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.data.write.writer import BoltzAffinityWriter, BoltzWriter

_saved_stdout_fd = os.dup(1)
_saved_stdout_py = sys.stdout
try:
    from v2_boltz_resident_worker import ResidentBoltzWorker, _to_device
finally:
    os.dup2(_saved_stdout_fd, 1)
    os.close(_saved_stdout_fd)
    sys.stdout = _saved_stdout_py

from v2_extract_wide_anchor_trunks import load_target_meta
from v2_iter11_wide_anchor_active import check_3d_pass, compute_ipsae, compute_pkt_occ_pdb
from v2_iter17_v3_active import select_anchor_positions


def resolve_trunks_path(target: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    cands = [
        APTS_ROOT / "data" / "wide_trunks" / f"wide_trunks_{target}_blind_ml3_msa.pt",
        APTS_ROOT / "data" / "wide_trunks" / f"wide_trunks_{target}_pocket_ml3_msa.pt",
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find wide_trunks for {target}: {cands}")


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Any) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def probe_fs_clock_offset(probe_dir: Path) -> float:
    """Estimate (local_wall_clock - fs_mtime) to neutralize NAS/SMB clock skew."""
    probe = probe_dir / f".clock_probe_{os.getpid()}_{time.time_ns()}"
    try:
        probe.write_text("ok")
        st_m = probe.stat().st_mtime
        return float(time.time() - st_m)
    except OSError:
        return 0.0
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def try_claim_chunk(
    claim_path: Path,
    chunk_path: Path,
    worker_info: dict[str, Any],
    stale_secs: float,
    fs_clock_offset: float = 0.0,
) -> bool:
    if chunk_path.exists():
        return False
    for attempt in range(2):
        try:
            payload = dict(worker_info, claimed_at_epoch=time.time())
            fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, json.dumps(payload).encode("utf-8"))
            finally:
                os.close(fd)
            if chunk_path.exists():
                try:
                    claim_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return False
            return True
        except FileExistsError:
            if attempt == 0 and stale_secs > 0:
                try:
                    age = None
                    try:
                        raw = claim_path.read_text()
                        if raw.strip():
                            meta = json.loads(raw)
                            if "claimed_at_epoch" in meta:
                                age = time.time() - float(meta["claimed_at_epoch"])
                    except Exception:
                        age = None
                    if age is None:
                        # Fallback to FS mtime corrected for NAS/SMB clock skew
                        age = (time.time() - fs_clock_offset) - claim_path.stat().st_mtime
                    if age > stale_secs and not chunk_path.exists():
                        claim_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
            return False
    return False


class PostAnchorCollector:
    """Resident Boltz-2 engine capturing exact confidence + affinity readout features."""

    def __init__(self, seq: str, ppos: list[int], msa_path: str | None):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(f"[COLLECTOR] Initializing ResidentBoltzWorker on {self.gpu_name} ({vram_gb:.1f} GB VRAM)...", flush=True)
        self.worker = ResidentBoltzWorker(force_no_kernels=False, offload_idle=None)
        self.device = self.worker.device
        self.amp_dtype = self.worker.amp_dtype
        self.seq = seq
        self.ppos = list(ppos)
        self.p0 = [p - 1 for p in self.ppos]
        self.msa_path = msa_path
        self.p_idx = torch.tensor(self.p0, dtype=torch.long, device=self.device)
        # Warm-load both models once at startup so no checkpoint reload ever happens during chunk loops.
        self.worker._activate("conf")
        self.worker._activate("aff")
        self.worker._activate("conf")

    def _build_dm(self, smis: list[str], tmp_dir: Path, max_msa_seqs: int = 8192):
        yd = tmp_dir / "yamls"
        od = tmp_dir / "out"
        yd.mkdir(parents=True, exist_ok=True)
        msa_val = str(Path(self.msa_path).resolve()) if self.msa_path else "empty"
        cid2idx: dict[str, int] = {}
        cid2s: dict[str, str] = {}
        yaml_paths = []
        for local_i, s in enumerate(smis):
            cid = f"a{local_i:03d}_{hashlib.sha256(s.encode()).hexdigest()[:10]}"
            cid2idx[cid] = local_i
            cid2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {self.seq}\n      msa: {msa_val}\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
                "properties:\n  - affinity:\n      binder: B\n"
            )
            yp = yd / f"{cid}.yaml"
            yp.write_text(y)
            yaml_paths.append(yp)
        proc_dir = self.worker._preprocess_yamls(yaml_paths, od, msa_path=self.msa_path, max_msa_seqs=max_msa_seqs)
        manifest = Manifest.load(proc_dir / "manifest.json")
        return proc_dir, od, manifest, cid2idx, cid2s

    @torch.no_grad()
    def fold_chunk(
        self,
        smis: list[str],
        seed: int,
        rec: int = 3,
        steps: int = 25,
        aff_rec: int = 5,
    ) -> dict[str, Any]:
        seed_everything(int(seed), workers=False)
        n = len(smis)
        P = len(self.p0)
        tmp_dir = Path(tempfile.mkdtemp(prefix="anc_chk_"))
        hooks = []

        # Allocate aligned float32 outputs matching grad_stitch_tune_v5.py bit-for-bit.
        z_conf_pl = torch.zeros((n, P, 128), dtype=torch.float32)
        z_conf_lp = torch.zeros((n, P, 128), dtype=torch.float32)
        z_conf_pl_max = torch.zeros((n, P, 128), dtype=torch.float32)
        z_conf_lp_max = torch.zeros((n, P, 128), dtype=torch.float32)
        s_conf_lig = torch.zeros((n, 384), dtype=torch.float32)
        s_conf_lig_max = torch.zeros((n, 384), dtype=torch.float32)
        s_conf_pkt = torch.zeros((n, P, 384), dtype=torch.float16)
        g1_pre = torch.zeros((n, 128), dtype=torch.float32)
        g2_pre = torch.zeros((n, 128), dtype=torch.float32)
        n_lig_tokens = torch.zeros((n,), dtype=torch.int32)
        has_conf = [False] * n
        has_aff = [False] * n
        x_preds: list[torch.Tensor | None] = [None] * n
        lig_plddt_vals = [0.0] * n
        pkt_plddt_vals = [0.0] * n

        try:
            proc_dir, od, manifest, cid2idx, cid2s = self._build_dm(smis, tmp_dir, max_msa_seqs=8192)
            pred_root = od / "predictions"
            pred_root.mkdir(parents=True, exist_ok=True)

            if manifest.records:
                # --- 1. Structure + Confidence pass ---
                self.worker._activate("conf")
                cm = self.worker.conf_model
                cm.skip_run_structure = False
                cm.confidence_prediction = True
                cm.affinity_prediction = False
                cm.msa_module.subsample_msa = True
                cm.predict_args = {
                    "recycling_steps": int(rec),
                    "sampling_steps": int(steps),
                    "diffusion_samples": 1,
                    "max_parallel_samples": 1,
                    "write_confidence_summary": True,
                    "write_full_pae": True,
                    "write_full_pde": False,
                }
                dm = Boltz2InferenceDataModule(
                    manifest=manifest,
                    target_dir=proc_dir / "structures",
                    msa_dir=proc_dir / "msa",
                    mol_dir=self.worker.mol_dir,
                    num_workers=0,
                    extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
                )
                dm.setup("predict")
                writer = BoltzWriter(
                    data_dir=proc_dir / "structures",
                    output_dir=pred_root,
                    output_format="pdb",
                    boltz2=True,
                    write_embeddings=False,
                )

                cap_conf: dict[str, torch.Tensor] = {}
                ch = cm.confidence_module.confidence_heads

                def _hk_ch_pre(_mod, args, kwargs):
                    s_c = kwargs["s"] if "s" in kwargs else args[0]
                    z_c = kwargs["z"] if "z" in kwargs else args[1]
                    cap_conf["s_conf"] = s_c[0].detach().float()
                    cap_conf["z_conf"] = z_c[0].detach().float()

                def _hk_cm_pre(_mod, args, kwargs):
                    xp = kwargs["x_pred"] if "x_pred" in kwargs else args[3]
                    cap_conf["x_pred"] = xp[0].detach().float().cpu()

                hooks.append(ch.register_forward_pre_hook(_hk_ch_pre, with_kwargs=True))
                hooks.append(cm.confidence_module.register_forward_pre_hook(_hk_cm_pre, with_kwargs=True))

                for bi, b in enumerate(dm.predict_dataloader()):
                    rid = b["record"][0].id
                    li = cid2idx[rid]
                    cap_conf.clear()
                    bd = _to_device(b, self.device)
                    with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                        pred = cm.predict_step(bd, bi)
                    writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)

                    if "z_conf" in cap_conf and "s_conf" in cap_conf and "x_pred" in cap_conf:
                        pad = bd["token_pad_mask"][0].bool()
                        prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
                        lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
                        pt = prot_idx[self.p_idx]
                        zc_pl = cap_conf["z_conf"][pt][:, lig_idx]
                        zc_lp = cap_conf["z_conf"][lig_idx][:, pt]
                        sc_lig = cap_conf["s_conf"][lig_idx]
                        sc_pkt = cap_conf["s_conf"][pt]

                        t_zpl = zc_pl.mean(dim=1).cpu()
                        t_zlp = zc_lp.mean(dim=0).cpu()
                        t_zpl_max = zc_pl.max(dim=1).values.cpu()
                        t_zlp_max = zc_lp.max(dim=0).values.cpu()
                        t_slig = sc_lig.mean(dim=0).cpu()
                        t_slig_max = sc_lig.max(dim=0).values.cpu()
                        t_spkt = sc_pkt.half().cpu()
                        t_xp = cap_conf["x_pred"]

                        finite = (
                            torch.isfinite(t_zpl).all()
                            and torch.isfinite(t_zlp).all()
                            and torch.isfinite(t_slig).all()
                            and torch.isfinite(t_xp).all()
                        )
                        if bool(finite):
                            z_conf_pl[li] = t_zpl
                            z_conf_lp[li] = t_zlp
                            z_conf_pl_max[li] = t_zpl_max
                            z_conf_lp_max[li] = t_zlp_max
                            s_conf_lig[li] = t_slig
                            s_conf_lig_max[li] = t_slig_max
                            s_conf_pkt[li] = t_spkt
                            x_preds[li] = t_xp
                            n_lig_tokens[li] = int(len(lig_idx))
                            has_conf[li] = True

                        try:
                            if isinstance(pred, dict) and pred.get("plddt") is not None:
                                pl = pred["plddt"].detach().float()
                                if pl.ndim >= 2:
                                    pl = pl[0]
                                if pl.shape[0] == pad.shape[0]:
                                    lig_plddt_vals[li] = round(float(pl[lig_idx].mean().item()), 4)
                                    pkt_plddt_vals[li] = round(float(pl[pt].mean().item()), 4)
                        except Exception:
                            pass

                for h in hooks:
                    h.remove()
                hooks.clear()

                # --- 2. Affinity pass ---
                aff_records = [
                    r for r in manifest.records
                    if r.affinity and (pred_root / r.id / f"pre_affinity_{r.id}.npz").exists()
                ]
                if aff_records:
                    self.worker._activate("aff")
                    am = self.worker.aff_model
                    am.msa_module.subsample_msa = True
                    am.predict_args = {
                        "recycling_steps": int(aff_rec),
                        "sampling_steps": int(steps),
                        "diffusion_samples": 1,
                        "max_parallel_samples": 1,
                        "write_confidence_summary": False,
                        "write_full_pae": False,
                        "write_full_pde": False,
                    }
                    dm_aff = Boltz2InferenceDataModule(
                        manifest=Manifest(aff_records),
                        target_dir=pred_root,
                        msa_dir=proc_dir / "msa",
                        mol_dir=self.worker.mol_dir,
                        num_workers=0,
                        extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
                        override_method="other",
                        affinity=True,
                    )
                    dm_aff.setup("predict")
                    aff_writer = BoltzAffinityWriter(data_dir=proc_dir / "structures", output_dir=pred_root)

                    cap_aff: dict[str, torch.Tensor] = {}

                    def _mk_aff_pre(key: str):
                        def _hk(_mod, args):
                            cap_aff[key] = args[0][0].detach().float().cpu()
                        return _hk

                    hooks.append(am.affinity_module1.affinity_heads.affinity_out_mlp.register_forward_pre_hook(_mk_aff_pre("g1")))
                    if getattr(am, "affinity_ensemble", False):
                        hooks.append(am.affinity_module2.affinity_heads.affinity_out_mlp.register_forward_pre_hook(_mk_aff_pre("g2")))

                    for bi, b in enumerate(dm_aff.predict_dataloader()):
                        rid = b["record"][0].id
                        li = cid2idx[rid]
                        cap_aff.clear()
                        bd = _to_device(b, self.device)
                        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                            pred = am.predict_step(bd, bi)
                        aff_writer.write_on_batch_end(None, None, pred, [], bd, bi, 0)
                        if "g1" in cap_aff:
                            t_g1 = cap_aff["g1"]
                            t_g2 = cap_aff.get("g2", t_g1.clone())
                            if bool(torch.isfinite(t_g1).all() and torch.isfinite(t_g2).all()):
                                g1_pre[li] = t_g1
                                g2_pre[li] = t_g2
                                has_aff[li] = True

                    for h in hooks:
                        h.remove()
                    hooks.clear()

            # --- 3. Collect scalar scores from outputs ---
            scores: list[dict[str, Any]] = []
            ok_mask = torch.zeros((n,), dtype=torch.bool)
            for cid, li in sorted(cid2idx.items(), key=lambda kv: kv[1]):
                s = cid2s[cid]
                cdir = pred_root / cid
                conf_p = cdir / f"confidence_{cid}_model_0.json"
                aff_p = cdir / f"affinity_{cid}.json"
                pae_p = cdir / f"pae_{cid}_model_0.npz"
                pdb_p = cdir / f"{cid}_model_0.pdb"
                if (
                    has_conf[li]
                    and has_aff[li]
                    and conf_p.exists()
                    and aff_p.exists()
                    and pae_p.exists()
                    and pdb_p.exists()
                ):
                    cf = json.loads(conf_p.read_text())
                    af = json.loads(aff_p.read_text())
                    m = Chem.MolFromSmiles(s)
                    ipsae = compute_ipsae(pae_p, len(self.seq))
                    pkt_ipsae = compute_ipsae(pae_p, len(self.seq), pocket_idx=self.p0)
                    pkt_occ = compute_pkt_occ_pdb(pdb_p, self.p0)
                    g3_ok = bool(check_3d_pass(pdb_p, vdw_scale=0.75))
                    aff_prob = float(af.get("affinity_probability_binary", 0.0))
                    aff_val = float(af.get("affinity_pred_value", 2.0))
                    qed_v = round(float(QED.qed(m)), 3) if m else 0.0
                    sa_v = round(float(sascorer.calculateScore(m)), 2) if m else 5.0
                    mw_v = round(float(Descriptors.MolWt(m)), 1) if m else 380.0
                    ha_v = int(m.GetNumHeavyAtoms()) if m else 26
                    rec_d = {
                        "ok": True,
                        "smiles": s,
                        "ipsae": round(float(ipsae), 4),
                        "pkt_ipsae": round(float(pkt_ipsae), 4),
                        "pkt_occ": round(float(pkt_occ), 4),
                        "iptm": round(float(cf.get("iptm", 0.0)), 4),
                        "aff_prob": round(aff_prob, 4),
                        "aff_val": round(aff_val, 4),
                        "lig_plddt": lig_plddt_vals[li],
                        "pkt_plddt": pkt_plddt_vals[li],
                        "g3": g3_ok,
                        "qed": qed_v,
                        "sa": sa_v,
                        "mw": mw_v,
                        "ha": ha_v,
                    }
                    ok_mask[li] = True
                else:
                    rec_d = {"ok": False, "smiles": s, "has_conf": has_conf[li], "has_aff": has_aff[li]}
                scores.append(rec_d)
        finally:
            for h in hooks:
                h.remove()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            torch.cuda.empty_cache()

        return {
            "ok_mask": ok_mask,
            "z_conf_pl": z_conf_pl,
            "z_conf_lp": z_conf_lp,
            "z_conf_pl_max": z_conf_pl_max,
            "z_conf_lp_max": z_conf_lp_max,
            "s_conf_lig": s_conf_lig,
            "s_conf_lig_max": s_conf_lig_max,
            "s_conf_pkt": s_conf_pkt,
            "g1_pre": g1_pre,
            "g2_pre": g2_pre,
            "n_lig_tokens": n_lig_tokens,
            "x_pred": x_preds,
            "scores": scores,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="21er")
    ap.add_argument("--trunks-pt", default=None)
    ap.add_argument("--n-anchors", type=int, default=1500)
    ap.add_argument("--chunk-size", type=int, default=25)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rec", type=int, default=3)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--aff-rec", type=int, default=5)
    ap.add_argument("--stale-claim-mins", type=float, default=60.0)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = run until all chunks complete")
    ap.add_argument("--cid-mod", type=int, default=1, help="Disjoint worker partition modulus (1 = all chunks)")
    ap.add_argument("--cid-rem", type=int, default=0, help="Disjoint worker partition remainder (0..cid-mod-1)")
    ap.add_argument("--start-cid", type=int, default=0, help="Inclusive minimum chunk ID to process")
    ap.add_argument("--end-cid", type=int, default=-1, help="Exclusive maximum chunk ID (-1 = n_chunks)")
    ap.add_argument("--worker-id", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    chunks_dir = out_dir / "chunks"
    claims_dir = out_dir / "claims"
    progress_dir = out_dir / "progress"
    for d in (out_dir, chunks_dir, claims_dir, progress_dir):
        d.mkdir(parents=True, exist_ok=True)

    seq, ppos = load_target_meta(args.target)
    msa_path = str(APTS_ROOT / "msas" / f"{args.target}.a3m")
    trunks_pt = resolve_trunks_path(args.target, args.trunks_pt)
    trunks = torch.load(trunks_pt, map_location="cpu", weights_only=False)

    pos_all = select_anchor_positions(trunks, "rand", int(args.n_anchors))
    if len(pos_all) < int(args.n_anchors):
        raise RuntimeError(f"Requested {args.n_anchors} anchors but trunks only yielded {len(pos_all)}")
    pos_all = [int(i) for i in pos_all[: int(args.n_anchors)]]
    bank_indices_all = [int(trunks["bank_indices"][i]) for i in pos_all]
    smiles_all = [str(trunks["smiles"][i]) for i in pos_all]
    del trunks

    chunk_size = int(args.chunk_size)
    n_anchors = len(pos_all)
    n_chunks = (n_anchors + chunk_size - 1) // chunk_size

    meta_path = out_dir / "meta.json"
    need_meta_write = not meta_path.exists()
    if not need_meta_write:
        try:
            old_meta = json.loads(meta_path.read_text())
            if int(old_meta.get("n_anchors", 0)) < n_anchors:
                need_meta_write = True
        except Exception:
            need_meta_write = True
    if need_meta_write:
        meta_obj = {
            "target": args.target,
            "seq_len": len(seq),
            "pocket_pos": list(ppos),
            "trunks_pt": str(trunks_pt),
            "n_anchors": n_anchors,
            "chunk_size": chunk_size,
            "n_chunks": n_chunks,
            "rec": int(args.rec),
            "steps": int(args.steps),
            "aff_rec": int(args.aff_rec),
            "base_seed": int(args.seed),
            "trunk_pos": pos_all,
            "bank_idx": bank_indices_all,
            "smiles": smiles_all,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            atomic_write_json(meta_path, meta_obj)
        except OSError:
            pass

    job_id = os.environ.get("LSB_JOBID", f"local_{os.getpid()}")
    worker_id = args.worker_id or f"w_{job_id}_{socket.gethostname().split('.')[0]}"
    prog_log = progress_dir / f"{worker_id}.jsonl"

    cid_lo = max(0, int(args.start_cid))
    cid_hi = n_chunks if int(args.end_cid) < 0 else min(n_chunks, int(args.end_cid))
    cid_mod = max(1, int(args.cid_mod))
    cid_rem = int(args.cid_rem) % cid_mod
    own_cids = [c for c in range(cid_lo, cid_hi) if (c % cid_mod) == cid_rem]
    other_cids = [c for c in range(cid_lo, cid_hi) if (c % cid_mod) != cid_rem]
    # Strict disjoint mode when cid_mod > 1: run own partition first, then help only unclaimed chunks
    ordered_cids = own_cids + other_cids

    # Quick check before loading Boltz-2 weights: exit cleanly if target range is already 100% done!
    done_now = sum(1 for cid in range(cid_lo, cid_hi) if (chunks_dir / f"chunk_{cid:03d}.pt").exists())
    if done_now >= (cid_hi - cid_lo):
        print(f"[{worker_id}] All {done_now}/{cid_hi - cid_lo} chunks in [{cid_lo},{cid_hi}) already complete! Exiting.", flush=True)
        return

    fs_clock_offset = probe_fs_clock_offset(claims_dir)
    if abs(fs_clock_offset) > 30.0:
        print(f"[{worker_id}] Detected FS clock skew: local-fs={fs_clock_offset:.1f}s (using wall-clock lock JSON + offset correction)", flush=True)

    collector = PostAnchorCollector(seq=seq, ppos=ppos, msa_path=msa_path)
    worker_info = {
        "worker_id": worker_id,
        "job_id": job_id,
        "host": socket.gethostname(),
        "gpu_name": collector.gpu_name,
        "amp_dtype": str(collector.amp_dtype),
        "pid": os.getpid(),
    }
    stale_secs = float(args.stale_claim_mins) * 60.0

    chunks_ran = 0
    t_worker0 = time.time()
    print(
        f"[{worker_id}] Starting anchor loop: target={args.target} n={n_anchors} "
        f"chunks=[{cid_lo},{cid_hi})/{n_chunks}x{chunk_size} mod={cid_mod} rem={cid_rem} already_done={done_now}/{cid_hi - cid_lo}",
        flush=True,
    )

    for pass_i in range(3):
        claimed_any = False
        for cid in ordered_cids:
            if args.max_chunks > 0 and chunks_ran >= args.max_chunks:
                break
            chunk_path = chunks_dir / f"chunk_{cid:03d}.pt"
            if chunk_path.exists():
                continue
            claim_path = claims_dir / f"chunk_{cid:03d}.lock"
            w_meta = dict(worker_info, chunk_id=cid, claimed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            if not try_claim_chunk(claim_path, chunk_path, w_meta, stale_secs=stale_secs, fs_clock_offset=fs_clock_offset):
                continue

            claimed_any = True
            s0 = cid * chunk_size
            s1 = min(n_anchors, s0 + chunk_size)
            c_ranks = list(range(s0, s1))
            c_tpos = pos_all[s0:s1]
            c_bidx = bank_indices_all[s0:s1]
            c_smis = smiles_all[s0:s1]
            c_seed = int(args.seed) + cid

            t0 = time.time()
            try:
                res = collector.fold_chunk(
                    c_smis, seed=c_seed, rec=args.rec, steps=args.steps, aff_rec=args.aff_rec
                )
                elapsed = time.time() - t0
                n_ok = int(res["ok_mask"].sum().item())
                ok_scores = [sc for sc in res["scores"] if sc.get("ok")]
                mean_ip = float(np.mean([sc["pkt_ipsae"] for sc in ok_scores])) if ok_scores else 0.0
                mean_ap = float(np.mean([sc["aff_prob"] for sc in ok_scores])) if ok_scores else 0.0
                mean_av = float(np.mean([sc["aff_val"] for sc in ok_scores])) if ok_scores else 0.0

                payload = {
                    "chunk_id": cid,
                    "target": args.target,
                    "anchor_rank": torch.tensor(c_ranks, dtype=torch.int64),
                    "trunk_pos": torch.tensor(c_tpos, dtype=torch.int64),
                    "bank_idx": torch.tensor(c_bidx, dtype=torch.int64),
                    "smiles": c_smis,
                    "seed": c_seed,
                    "rec": int(args.rec),
                    "steps": int(args.steps),
                    "aff_rec": int(args.aff_rec),
                    "gpu_name": collector.gpu_name,
                    "amp_dtype": str(collector.amp_dtype),
                    "worker_id": worker_id,
                    "elapsed_s": round(elapsed, 2),
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    **res,
                }
                atomic_torch_save(chunk_path, payload)
                chunks_ran += 1

                done_total = sum(1 for k in range(n_chunks) if (chunks_dir / f"chunk_{k:03d}.pt").exists())
                rec_line = {
                    "chunk_id": cid,
                    "worker_id": worker_id,
                    "gpu_name": collector.gpu_name,
                    "amp_dtype": str(collector.amp_dtype),
                    "n": len(c_smis),
                    "n_ok": n_ok,
                    "elapsed_s": round(elapsed, 1),
                    "sec_per_mol": round(elapsed / max(len(c_smis), 1), 2),
                    "mean_pkt_ipsae": round(mean_ip, 4),
                    "mean_aff_prob": round(mean_ap, 4),
                    "mean_aff_val": round(mean_av, 4),
                    "done_chunks": done_total,
                    "total_chunks": n_chunks,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                with open(prog_log, "a") as f:
                    f.write(json.dumps(rec_line) + "\n")
                print(
                    f"[{worker_id}] chunk_{cid:03d} ({s0}..{s1-1}) DONE {n_ok}/{len(c_smis)} ok "
                    f"in {elapsed:.1f}s ({elapsed/max(len(c_smis),1):.1f}s/mol) | "
                    f"pktIP={mean_ip:.3f} AP={mean_ap:.3f} AV={mean_av:.2f} | "
                    f"progress={done_total}/{n_chunks} ({done_total*chunk_size}/{n_anchors})",
                    flush=True,
                )
            finally:
                try:
                    claim_path.unlink(missing_ok=True)
                except OSError:
                    pass

        if args.max_chunks > 0 and chunks_ran >= args.max_chunks:
            break
        done_total = sum(1 for k in range(n_chunks) if (chunks_dir / f"chunk_{k:03d}.pt").exists())
        if done_total >= n_chunks:
            break
        if not claimed_any:
            # Remaining chunks are actively claimed by sibling workers; exit cleanly without idling GPU!
            in_flight = len(list(claims_dir.glob("chunk_*.lock")))
            print(
                f"[{worker_id}] No unclaimed chunks left ({done_total}/{n_chunks} done, {in_flight} in-flight on other workers). Exiting GPU cleanly.",
                flush=True,
            )
            break

    done_total = sum(1 for k in range(n_chunks) if (chunks_dir / f"chunk_{k:03d}.pt").exists())
    print(
        f"[{worker_id}] FINISHED: ran {chunks_ran} chunks in {time.time() - t_worker0:.1f}s | "
        f"total bank={done_total}/{n_chunks} chunks.",
        flush=True,
    )


if __name__ == "__main__":
    main()
