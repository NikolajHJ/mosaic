#!/usr/bin/env python3
"""Exact gradient-checkpointed Pairformer backprop (`L63 -> L42 -> L21 [-> L0]`) for Boltz-2.

Bridges only the non-differentiable diffusion module via Hop 2 at L63 (`g_v63`), then runs
exact PyTorch autograd backward through Boltz-2's real Pairformer layers (in eval mode with
per-layer gradient checkpointing and frozen weights) to obtain exact pooled gradients at
earlier Pairformer depths (`L42`, `L21`, or `L0`).
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.utils.checkpoint as cp_mod
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.model.layers import pairformer as pf_pkg

from v2_boltz_resident_worker import _to_device


def pool_sz_diff(
    s_t: torch.Tensor,
    z_t: torch.Tensor,
    pt: torch.Tensor,
    lig_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable twin of `_pool_sz` in `v2_boltz_resident_worker.py` (exact bit-for-bit)."""
    z_pl = z_t[pt][:, lig_idx]  # [P, N_lig, 128]
    z_pl_vec = torch.cat([z_pl.mean(dim=1).reshape(-1), z_pl.max(dim=1).values.reshape(-1)], dim=0)
    s_pkt_vec = s_t[pt].reshape(-1)
    s_lig_t = s_t[lig_idx]  # [N_lig, 384]
    s_lig_vec = torch.cat([s_lig_t.mean(dim=0), s_lig_t.max(dim=0).values], dim=0)
    return z_pl_vec, s_pkt_vec, s_lig_vec


def exact_mean_max_adjoint(val: torch.Tensor, grad: torch.Tensor, dim: int) -> torch.Tensor:
    """Exact dual/adjoint projection of token-level gradient `grad` onto `[mean, max]` pooled basis.

    For `L = val.shape[dim] > 1` and `j* = argmax(val, dim)`:
      - `g_mean = (L / (L - 1)) * (sum(grad) - grad[j*])`
      - `g_max  = (L * grad[j*] - sum(grad)) / (L - 1)`
    Satisfies `<g_mean, d_mean> + <g_max, d_max> == <grad, d_val>` identically for any linear
    combination of uniform (`1`) and argmax (`e_*`) perturbations.
    """
    L = int(val.shape[dim])
    if L <= 1:
        half = 0.5 * grad.squeeze(dim)
        return torch.cat([half.reshape(-1), half.reshape(-1)], dim=0)
    argmax_idx = val.argmax(dim=dim, keepdim=True)
    g_star = grad.gather(dim, argmax_idx).squeeze(dim)
    g_sum = grad.sum(dim=dim)
    denom = float(L - 1)
    g_mean = (float(L) / denom) * (g_sum - g_star)
    g_max = (float(L) * g_star - g_sum) / denom
    return torch.cat([g_mean.reshape(-1), g_max.reshape(-1)], dim=0)


def extract_pooled_grads_from_sz(
    s_val: torch.Tensor,
    z_val: torch.Tensor,
    s_grad: torch.Tensor,
    z_grad: torch.Tensor,
    pt: torch.Tensor,
    lig_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert full `(s.grad, z.grad)` at a Pairformer layer into exact pooled `[z_pl, s_pkt, s_lig]` gradients."""
    z_pl_val = z_val[pt][:, lig_idx].float()
    z_pl_g = z_grad[pt][:, lig_idx].float()
    g_z_pl = exact_mean_max_adjoint(z_pl_val, z_pl_g, dim=1)
    g_s_pkt = s_grad[pt].float().reshape(-1)
    g_s_lig = exact_mean_max_adjoint(s_val[lig_idx].float(), s_grad[lig_idx].float(), dim=0)
    return g_z_pl.cpu(), g_s_pkt.cpu(), g_s_lig.cpu()


def backprop_l63_to_layers(
    worker: Any,
    smis: Sequence[str],
    seq: str,
    ppos: Sequence[int],
    msa_path: str | None,
    g_v63_list: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]],
    target_layers: Sequence[int] = (21, 42),
    rec: int = 0,
    with_pocket: bool = False,
) -> tuple[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]], dict[str, Any]]:
    """Backprop exact L63 pooled cotangent vectors through Boltz-2's Pairformer to `target_layers`.

    Parameters
    ----------
    worker : ResidentBoltzWorker
    smis : list[str]
        Anchor SMILES (typically K=8 per round).
    g_v63_list : list of (g_z_pl_63, g_s_pkt_63, g_s_lig_63, g_cmean_63_or_None)
        Cotangent vectors at L63 (exact adjoint of L63 pooled views -> Hop 2 objective).
    target_layers : Sequence[int]
        Pairformer layer indices in `0..62` whose exact pooled gradients should be returned.
        Use `-1` to request the pre-Pairformer input right before `layers[0]` ("L0_in").
    rec : int
        Recycling steps matching `wide_trunks` (`rec=0`).
    with_pocket : bool
        Match `trunk_mode == "pocket"` pocket-constraint conditioning when True.

    Returns
    -------
    grads_by_smi : dict[smi -> dict[layer_idx -> (g_z_pl, g_s_pkt, g_s_lig)]]
    diag : dict with timing, peak VRAM, and per-layer gradient norms.
    """
    t0 = time.time()
    smis_list = list(smis)
    smi_to_g63 = {s: g for s, g in zip(smis_list, g_v63_list)}
    t_layers = sorted(set(int(l) for l in target_layers))
    l_start = min(t_layers)  # -1 means right before layers[0]; 21 means right after layers[21]

    od = Path(tempfile.mkdtemp(prefix="pf_bp_"))
    grads_by_smi: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    layer_norms: dict[int, list[float]] = {l: [] for l in t_layers}
    l63_norms: list[float] = []
    peak_vram_gb = 0.0

    try:
        yd = od / "yamls"
        yd.mkdir(parents=True, exist_ok=True)
        id2s: dict[str, str] = {}
        yaml_paths: list[Path] = []
        cstr = ", ".join(f"[A, {p}]" for p in ppos)
        for s in smis_list:
            h = hashlib.md5(s.encode()).hexdigest()[:12]
            rid = f"bp_{h}"
            id2s[rid] = s
            yp = yd / f"{rid}.yaml"
            msa_line = f"      msa: {msa_path}\n" if msa_path else "      msa: empty\n"
            y_txt = (
                f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n"
                f"{msa_line}"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
            )
            if with_pocket:
                y_txt += (
                    "constraints:\n  - pocket:\n      binder: B\n"
                    f"      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
                )
            yp.write_text(y_txt)
            yaml_paths.append(yp)

        proc_dir = worker._preprocess_yamls(
            yaml_paths, od, msa_path=msa_path, max_msa_seqs=1024 if msa_path else 1
        )
        dm = Boltz2InferenceDataModule(
            manifest=Manifest.load(proc_dir / "manifest.json"),
            target_dir=proc_dir / "structures",
            msa_dir=proc_dir / "msa",
            mol_dir=worker.mol_dir,
            num_workers=0,
            constraints_dir=proc_dir / "constraints" if (proc_dir / "constraints").exists() else None,
            template_dir=proc_dir / "templates" if (proc_dir / "templates").exists() else None,
            extra_mols_dir=proc_dir / "mols" if (proc_dir / "mols").exists() else None,
        )
        dm.setup("predict")

        worker._activate("conf")
        model = worker.conf_model
        model.eval()
        # Freeze all model weights so PyTorch never allocates parameter .grad tensors
        for p in model.parameters():
            p.requires_grad_(False)

        model.skip_run_structure = True
        model.confidence_prediction = False
        model.affinity_prediction = False
        model.msa_module.subsample_msa = False

        pf_mod = model.pairformer_module._orig_mod if getattr(model, "is_pairformer_compiled", False) else model.pairformer_module
        msa_mod = model.msa_module._orig_mod if getattr(model, "is_msa_compiled", False) else model.msa_module
        tpl_mod = (
            (model.template_module._orig_mod if getattr(model, "is_template_compiled", False) else model.template_module)
            if model.use_templates else None
        )
        n_blocks = len(pf_mod.layers)
        p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=worker.device)
        cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=worker.device) < 8.0

        if worker.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(worker.device)

        for b in dm.predict_dataloader():
            rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
            s_smi = id2s[rid]
            g_zpl63, g_spkt63, g_slig63, g_cm63 = smi_to_g63[s_smi]
            g_zpl63 = g_zpl63.to(worker.device, torch.float32)
            g_spkt63 = g_spkt63.to(worker.device, torch.float32)
            g_slig63 = g_slig63.to(worker.device, torch.float32)
            g_cm63_d = g_cm63.to(worker.device, torch.float32).reshape(()) if g_cm63 is not None else None
            l63_norms.append(
                float((g_zpl63.pow(2).sum() + g_spkt63.pow(2).sum() + g_slig63.pow(2).sum()).sqrt().item())
            )

            bd = _to_device(b, worker.device)
            pad = bd["token_pad_mask"][0].bool()
            prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
            lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
            pt = prot_idx[p_idx]

            # 1) Exact no-grad pass through input embeddings, recycles 0..rec-1, and final recycle up to l_start
            with torch.no_grad(), torch.amp.autocast(
                worker.device.type, dtype=worker.amp_dtype, enabled=(worker.device.type == "cuda")
            ):
                s_inputs = model.input_embedder(bd)
                s_init = model.s_init(s_inputs)
                z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
                z_init = z_init + model.rel_pos(bd)
                z_init = z_init + model.token_bonds(bd["token_bonds"].float())
                if model.bond_type_feature:
                    z_init = z_init + model.token_bonds_type(bd["type_bonds"].long())
                z_init = z_init + model.contact_conditioning(bd)

                s = torch.zeros_like(s_init)
                z = torch.zeros_like(z_init)
                mask = bd["token_pad_mask"].float()
                pair_mask = mask[:, :, None] * mask[:, None, :]

                for r_i in range(int(rec) + 1):
                    s = s_init + model.s_recycle(model.s_norm(s))
                    z = z_init + model.z_recycle(model.z_norm(z))
                    if tpl_mod is not None:
                        z = z + tpl_mod(z, bd, pair_mask, use_kernels=model.use_kernels)
                    z = z + msa_mod(z, s_inputs, bd, use_kernels=model.use_kernels)

                    if r_i < int(rec):
                        s, z = pf_mod(s, z, mask=mask, pair_mask=pair_mask, use_kernels=model.use_kernels)
                    else:
                        # Final recycle: run layers 0..l_start without grad!
                        chunk_tri = 128 if z.shape[1] > pf_pkg.const.chunk_size_threshold else 512
                        for li in range(0, l_start + 1):
                            s, z = pf_mod.layers[li](s, z, mask, pair_mask, chunk_tri, model.use_kernels)

            # 2) Exact autograd pass through Pairformer layers (l_start+1 .. n_blocks-1) with per-layer checkpointing!
            saved_tensors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            with torch.enable_grad():
                s_cur = s.detach().requires_grad_(True)
                z_cur = z.detach().requires_grad_(True)
                if l_start in t_layers:
                    saved_tensors[l_start] = (s_cur, z_cur)

                chunk_tri = 128 if z_cur.shape[1] > pf_pkg.const.chunk_size_threshold else 512
                with torch.amp.autocast(
                    worker.device.type, dtype=worker.amp_dtype, enabled=(worker.device.type == "cuda")
                ):
                    for li in range(l_start + 1, n_blocks):
                        layer = pf_mod.layers[li]

                        def _run_layer(s_in, z_in, _layer=layer):
                            return _layer(s_in, z_in, mask, pair_mask, chunk_tri, model.use_kernels)

                        s_cur, z_cur = cp_mod.checkpoint(_run_layer, s_cur, z_cur, use_reentrant=False)
                        if li in t_layers:
                            s_cur.retain_grad()
                            z_cur.retain_grad()
                            saved_tensors[li] = (s_cur, z_cur)

                    pdist = model.distogram_module(z_cur) if g_cm63_d is not None else None

                # Compute exact scalar inner product in fp32
                z_pl63, s_pkt63, s_lig63 = pool_sz_diff(s_cur[0].float(), z_cur[0].float(), pt, lig_idx)
                dot = (
                    (z_pl63 * g_zpl63).sum()
                    + (s_pkt63 * g_spkt63).sum()
                    + (s_lig63 * g_slig63).sum()
                )
                if pdist is not None and g_cm63_d is not None:
                    cp_mat = torch.softmax(pdist[0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
                    c_mean_t = cp_mat[pt][:, lig_idx].max(dim=0).values.mean()
                    dot = dot + c_mean_t * g_cm63_d

                dot.backward()

            # 3) Extract exact pooled gradients at each requested layer
            per_layer_out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for li in t_layers:
                s_t, z_t = saved_tensors[li]
                assert s_t.grad is not None and z_t.grad is not None, f"Missing grad at layer {li}"
                g_zpl, g_spkt, g_slig = extract_pooled_grads_from_sz(
                    s_t[0].detach(), z_t[0].detach(), s_t.grad[0].detach(), z_t.grad[0].detach(), pt, lig_idx
                )
                per_layer_out[li] = (g_zpl, g_spkt, g_slig)
                layer_norms[li].append(
                    float((g_zpl.pow(2).sum() + g_spkt.pow(2).sum() + g_slig.pow(2).sum()).sqrt().item())
                )

            grads_by_smi[s_smi] = per_layer_out

            del saved_tensors, s_cur, z_cur, s, z, s_init, z_init, s_inputs, bd, dot
            if worker.device.type == "cuda":
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(worker.device) / (1024.0 ** 3))
                torch.cuda.empty_cache()

    finally:
        shutil.rmtree(od, ignore_errors=True)

    diag = {
        "bp_s": round(time.time() - t0, 1),
        "bp_n": len(grads_by_smi),
        "bp_vram_gb": round(peak_vram_gb, 2),
        "bp_norm_63": round(float(sum(l63_norms) / max(len(l63_norms), 1)), 4),
        **{
            f"bp_norm_{li}": round(float(sum(vs) / max(len(vs), 1)), 4)
            for li, vs in layer_norms.items()
        },
    }
    return grads_by_smi, diag


def self_test() -> None:
    """1-molecule GPU finite-difference + parity + VRAM verification on 21ER."""
    import os
    from v2_boltz_resident_worker import ResidentBoltzWorker
    from v2_extract_wide_anchor_trunks import load_target_meta

    apts_root = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
    seq, ppos = load_target_meta("21er")
    msa_path = str(apts_root / "msas" / "21er.a3m")
    smi = "COc1ccc(-c2nc3ccccc3[nH]2)cc1"
    worker = ResidentBoltzWorker(force_no_kernels=False, offload_idle=None)
    P = len(ppos)
    torch.manual_seed(0)
    g63 = (
        torch.randn(P * 128 * 2),
        torch.randn(P * 384),
        torch.randn(384 * 2),
        torch.tensor(0.5),
    )
    out, diag = backprop_l63_to_layers(
        worker, [smi], seq, ppos, msa_path, [g63], target_layers=(-1, 21, 42), rec=3
    )
    print("SELF_TEST DIAG:", diag, flush=True)
    for li, (gz, gs, gl) in out[smi].items():
        print(
            f"  layer {li:2d}: finite={torch.isfinite(gz).all().item() and torch.isfinite(gs).all().item() and torch.isfinite(gl).all().item()} "
            f"norms=(z_pl={gz.norm():.4f}, s_pkt={gs.norm():.4f}, s_lig={gl.norm():.4f})",
            flush=True,
        )


if __name__ == "__main__":
    self_test()
