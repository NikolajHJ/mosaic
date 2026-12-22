"""Stitching v2 — Iteration 8: Boltz-2 Penultimate `g` (128-d) + Frozen Differentiable Affinity MLP Diagnostic & Steering Test.

Directly tests Oscar's Hypothesis 1 with strict, zero-leakage diagnostics and blind-folding grading:
  1. Hooks `affinity_module{1,2}.affinity_heads.affinity_out_mlp` inside `boltz2_aff.ckpt` (using fast
     `rec=0, steps=10` coords + affinity forward, ~7.8 s/mol — already verified R(-AffV)=+0.717 in Iter 3B)
     to harvest exact penultimate `g1_pre, g2_pre` (128-d each) and post-MLP `g1_post, g2_post` (384-d each),
     alongside `Z_coati` (256-d) and `U_trunk` (`rec=0` pocket trunk).
  2. Strict 8-fold CV Diagnostics (ZERO leakage):
     - Forward predictability: `Z_coati -> g_pre`, `U_trunk -> g_pre`, `[U_trunk, Z_coati] -> g_pre` (vector R^2).
     - Frozen-MLP readout accuracy: feed predicted `g_hat` through Boltz-2's OWN frozen differentiable
       `affinity_out_mlp -> to_affinity_pred_value / to_affinity_logits_binary` and compare Spearman(AffVal, AffProb)
       against a direct Ridge/GP baseline predicting (AffVal, AffProb) directly from `Z` or `[U, Z]`.
     - Backward chemical identity retention: `g_pre -> Z_coati` and `g_post -> Z_coati` (8-fold CV R@1, R@5, FVE).
     - Effective rank / SVD spectrum of `g_pre` (checks if `g` is too compressed!).
  3. End-to-End Blind-Folding Proposal Test (4 controlled arms on the exact same anchor set, graded strictly on
     held-out Blind High-Fidelity Boltz-2 `seed=42, rec=3, steps=50, mw_corr` + Full-3D Protenix + GNINA):
     - `GHead_PureBackprop_Z`  : stitch `Z_coati -> (g1, g2)` via Ridge, backprop Boltz-2's frozen Affinity MLP
                                 directly into `Z_coati` (tests if affinity-only gradients hurt `ipSAE`!).
     - `GHead_Plus_PoseGP`     : combine frozen Affinity MLP gradient + `JointTangentAPTS` pose GP (`gp_h`)
                                 in `Z_coati` (tests if frozen Affinity MLP adds real AffV/AffP gain while preserving ipSAE!).
     - `GHead_DirectG_Tangent` : optimize `(g1, g2)` directly through Boltz-2's frozen Affinity MLP (`dg = g* - g_anc`)
                                 and map `dg -> dZ` via regularized Ridge Jacobian `W_{g->Z}` anchored at top leads!
     - `Control_JointGP_NoG`   : matched zero-extra-fold control using our standard `gp_h([U, 0.65*Z])` ONLY!
"""
import argparse
import dataclasses
import json
import math
import os
import shutil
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from v2_iter2c_tangent_stitch import (  # noqa: E402
    BOLTZ_CACHE,
    COATI_DIR,
    SimpleRBFGP,
    balanced_objective,
    build_cats,
    build_pocket_pca,
    coati_encode,
    decode_clean_pool,
    extract_boltz2_trunks,
    fit_ridge_jacobian,
    get_fixture_dir,
    load_boltz2_trunk_model,
    load_e3gnn_smiles_clip_e2e,
    optimize_gp_native,
)
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.main import (
    Boltz2DiffusionParams,
    BoltzSteeringParams,
    MSAModuleArgs,
    PairformerArgsV2,
    check_inputs,
    process_inputs,
)
from boltz.model.models.boltz2 import Boltz2

RDLogger.DisableLog("rdApp.*")


def rankdata(x):
    a = np.asarray(x, dtype=np.float64)
    o = np.argsort(a)
    r = np.empty_like(a)
    r[o] = np.arange(len(a), dtype=np.float64)
    return r


def spearman(x, y) -> float:
    if len(x) < 4:
        return 0.0
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def kfold_ridge_predict(X: np.ndarray, Y: np.ndarray, k: int = 8, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)):
    """Strict leak-free K-fold CV dual ridge with fold-local centering & RMS normalization."""
    n = len(X)
    idx = np.arange(n)
    folds = np.array_split(idx, k)
    best_a, best_mse, best_pred = alphas[0], float("inf"), None
    for a in alphas:
        pred = np.zeros_like(Y, dtype=np.float64)
        for fi in range(k):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k) if j != fi])
            Xtr, Xte = X[tr].astype(np.float64), X[te].astype(np.float64)
            Ytr = Y[tr].astype(np.float64)
            mx = Xtr.mean(0, keepdims=True)
            sx = max(float(np.linalg.norm(Xtr - mx, axis=1).mean()), 1e-6)
            Xtr_n, Xte_n = (Xtr - mx) / sx, (Xte - mx) / sx
            my = Ytr.mean(0, keepdims=True)
            Yc = Ytr - my
            # Dual ridge: (K + a I)^{-1} Yc
            K = Xtr_n @ Xtr_n.T
            alpha_dual = np.linalg.solve(K + a * np.eye(len(tr)), Yc)
            pred[te] = (Xte_n @ Xtr_n.T) @ alpha_dual + my
        mse = float(np.mean((pred - Y) ** 2))
        if mse < best_mse:
            best_mse, best_a, best_pred = mse, a, pred
    ss_tot = float(np.mean((Y - Y.mean(0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - best_mse / ss_tot
    return best_pred, round(r2, 4), best_a


def retrieval_metrics(Y_pred: np.ndarray, Y_true: np.ndarray) -> dict:
    # Cosine top-1 and top-5 retrieval + FVE
    yp = Y_pred / (np.linalg.norm(Y_pred, axis=1, keepdims=True) + 1e-8)
    yt = Y_true / (np.linalg.norm(Y_true, axis=1, keepdims=True) + 1e-8)
    sim = yp @ yt.T
    n = len(Y_true)
    ranks = np.argsort(-sim, axis=1)
    r1 = float(np.mean([ranks[i, 0] == i for i in range(n)]))
    r5 = float(np.mean([i in ranks[i, :5] for i in range(n)]))
    fve = 1.0 - float(np.sum((Y_pred - Y_true) ** 2) / (np.sum((Y_true - Y_true.mean(0, keepdims=True)) ** 2) + 1e-12))
    return {"r1": round(r1, 4), "r5": round(r5, 4), "fve": round(fve, 4)}


def load_boltz2_aff_model(device: torch.device):
    diff_params = Boltz2DiffusionParams()
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs()
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = False
    steering_args.physical_guidance_update = False
    steering_args.contact_guidance_update = False

    aff_ckpt = BOLTZ_CACHE / "boltz2_aff.ckpt"
    raw = torch.load(aff_ckpt, map_location="cpu", weights_only=False)
    hp = raw["hyper_parameters"]
    # Load full Boltz2 affinity model directly using Boltz2.load_from_checkpoint
    model = Boltz2.load_from_checkpoint(
        aff_ckpt,
        strict=True,
        predict_args={
            "recycling_steps": 0,
            "sampling_steps": 10,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        },
        map_location="cpu",
        diffusion_process_args=dataclasses.asdict(diff_params),
        ema=False,
        use_kernels=False,
        pairformer_args=dataclasses.asdict(pairformer_args),
        msa_args=dataclasses.asdict(msa_args),
        steering_args=dataclasses.asdict(steering_args),
        affinity_mw_correction=True,
    )
    model.eval().requires_grad_(False).to(device)
    print(f"[Boltz2 Affinity Model] Loaded boltz2_aff.ckpt (ensemble={model.affinity_ensemble}) on {device}", flush=True)
    return model


@torch.no_grad()
def extract_boltz2_aff_g(
    aff_model,
    seq: str,
    ppos: list[int],
    smis: list[str],
    device: torch.device,
    mode: str = "blind",
    rec: int = 0,
    steps: int = 10,
) -> dict[str, dict]:
    """Run boltz2_aff.ckpt (rec=0, steps=10) with forward hooks on affinity_out_mlp to capture exact 128-d g_pre & 384-d g_post!"""
    out_map = {}
    captured = {}

    def make_hook(tag):
        def _hook(mod, inp, out):
            captured[f"{tag}_pre"] = inp[0].detach().float().cpu().numpy().reshape(-1)
            captured[f"{tag}_post"] = out.detach().float().cpu().numpy().reshape(-1)
        return _hook

    h1 = aff_model.affinity_module1.affinity_heads.affinity_out_mlp.register_forward_hook(make_hook("g1"))
    h2 = aff_model.affinity_module2.affinity_heads.affinity_out_mlp.register_forward_hook(make_hook("g2")) if getattr(aff_model, "affinity_ensemble", False) else None

    t0 = time.time()
    cstr = ", ".join(f"[A, {p}]" for p in ppos)
    with tempfile.TemporaryDirectory(prefix="g_head_ext_") as td:
        td = Path(td)
        yd, od = td / "yamls", td / "proc"
        yd.mkdir(); od.mkdir()
        id2s = {}
        for i, s in enumerate(smis):
            cid = f"gh_{i:04d}"
            id2s[cid] = s
            y = (
                "version: 1\nsequences:\n"
                f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
                f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
            )
            if mode == "pocket":
                y += f"constraints:\n  - pocket:\n      binder: B\n      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
            y += "properties:\n  - affinity:\n      binder: B\n"
            (yd / f"{cid}.yaml").write_text(y)
        data_in = check_inputs(yd)
        process_inputs(
            data=data_in, out_dir=od, ccd_path=BOLTZ_CACHE / "ccd.pkl", mol_dir=BOLTZ_CACHE / "mols",
            use_msa_server=False, msa_server_url="", msa_pairing_strategy="greedy", boltz2=True,
            preprocessing_threads=8, max_msa_seqs=1,
        )
        manifest = Manifest.load(od / "processed" / "manifest.json")
        dm = Boltz2InferenceDataModule(
            manifest=manifest, target_dir=od / "processed" / "structures", msa_dir=od / "processed" / "msa",
            mol_dir=BOLTZ_CACHE / "mols", num_workers=0, constraints_dir=od / "processed" / "constraints",
            template_dir=od / "processed" / "templates", extra_mols_dir=od / "processed" / "mols",
            override_method=None, affinity=False,
        )
        loader = dm.predict_dataloader()
        for idx_b, batch in enumerate(loader):
            cid = batch["record"][0].id
            smi = id2s[cid]
            captured.clear()
            feats = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            feats["profile_affinity"] = feats["profile"]
            feats["deletion_mean_affinity"] = feats["deletion_mean"]
            mw_val = float(batch["record"][0].affinity.mw)
            feats["affinity_mw"] = torch.tensor([mw_val], dtype=torch.float32, device=device)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = aff_model(
                        feats,
                        recycling_steps=rec,
                        num_sampling_steps=steps,
                        diffusion_samples=1,
                        max_parallel_samples=1,
                        run_confidence_sequentially=True,
                    )
                if "g1_pre" in captured:
                    g1_pre = captured["g1_pre"]
                    g2_pre = captured.get("g2_pre", g1_pre)
                    g1_post = captured["g1_post"]
                    g2_post = captured.get("g2_post", g1_post)
                    av_mw = float(out["affinity_pred_value"].detach().float().cpu().reshape(-1)[0].item())
                    ap = float(out["affinity_probability_binary"].detach().float().cpu().reshape(-1)[0].item())
                    # Raw ensemble average before Boltz-2 MW correction (exact output of eval_frozen_affinity_mlp)
                    v1_r = float(out["affinity_pred_value1"].detach().float().cpu().reshape(-1)[0].item()) if "affinity_pred_value1" in out else av_mw
                    v2_r = float(out["affinity_pred_value2"].detach().float().cpu().reshape(-1)[0].item()) if "affinity_pred_value2" in out else v1_r
                    av_raw = 0.5 * (v1_r + v2_r)
                    out_map[smi] = {
                        "g1_pre": g1_pre.astype(np.float32),
                        "g2_pre": g2_pre.astype(np.float32),
                        "g_pre": np.concatenate([g1_pre, g2_pre]).astype(np.float32),   # 256-d (128+128)
                        "g_post": np.concatenate([g1_post, g2_post]).astype(np.float32), # 768-d (384+384)
                        "fast_aff_val": av_mw,
                        "fast_aff_val_raw": av_raw,
                        "fast_aff_prob": ap,
                        "mw": mw_val,
                    }
            except Exception as e:
                print(f"  [g-ext err {idx_b}] {str(e)[:120]}", flush=True)
            if (idx_b + 1) % 24 == 0 or (idx_b + 1) == len(smis):
                print(f"  [g-ext {idx_b+1}/{len(smis)}] ok={len(out_map)} in {time.time()-t0:.1f}s ({(time.time()-t0)/(idx_b+1):.2f}s/mol)", flush=True)

    h1.remove()
    if h2 is not None:
        h2.remove()
    return out_map


def eval_frozen_affinity_mlp(aff_model, g_pre_256: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass through Boltz-2's OWN frozen AffinityHeadsTransformer MLP (ZERO diffusion!)."""
    g1 = g_pre_256[:, :128].float()
    g2 = g_pre_256[:, 128:].float()
    h1 = aff_model.affinity_module1.affinity_heads
    gp1 = h1.affinity_out_mlp(g1)
    v1 = h1.to_affinity_pred_value(gp1).reshape(-1)
    p1 = torch.sigmoid(h1.to_affinity_logits_binary(h1.to_affinity_pred_score(gp1)).reshape(-1))
    if getattr(aff_model, "affinity_ensemble", False):
        h2 = aff_model.affinity_module2.affinity_heads
        gp2 = h2.affinity_out_mlp(g2)
        v2 = h2.to_affinity_pred_value(gp2).reshape(-1)
        p2 = torch.sigmoid(h2.to_affinity_logits_binary(h2.to_affinity_pred_score(gp2)).reshape(-1))
        return 0.5 * (v1 + v2), 0.5 * (p1 + p2)
    return v1, p1


def fit_affine_map(X_tr: torch.Tensor, Y_tr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LOO-CV Ridge linear map Y_hat = (X - mu_x) @ W + mu_y (fully differentiable wrt X!)."""
    Xd, Yd = X_tr.double(), Y_tr.double()
    mu_x, mu_y = Xd.mean(0, keepdim=True), Yd.mean(0, keepdim=True)
    Xc, Yc = Xd - mu_x, Yd - mu_y
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    S2 = S * S
    UtY = U.T @ Yc
    best_loss, best_a = float("inf"), 1.0
    for a in (1e-2, 1e-1, 1.0, 5.0, 20.0, 100.0, 500.0):
        sh = S2 / (S2 + a)
        h = (U * U) @ sh
        res = (Yc - U @ (sh[:, None] * UtY)) / torch.clamp(1.0 - h[:, None], min=1e-4)
        loss = float((res * res).mean().item())
        if loss < best_loss:
            best_loss, best_a = loss, a
    W = Vh.T @ ((S / (S2 + best_a))[:, None] * UtY)
    return W.float(), mu_x.float(), mu_y.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed64-json", required=True)
    ap.add_argument("--n-extra", type=int, default=96)
    ap.add_argument("--trunk-mode", default="auto", choices=["auto", "blind", "pocket"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    raw_s = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
    seed_rows = []
    for r in raw_s:
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        seed_rows.append({
            "smiles": can, "ipsae": float(r["ipsae"]), "aff_prob": float(r["aff_prob"]), "aff_val": float(r["aff_val"]),
            "g3": bool(r.get("geom_pass", True)), "qed": float(QED.qed(m)), "sa": float(sascorer.calculateScore(m)),
        })
    c_aff = float(np.percentile([-r["aff_val"] for r in seed_rows], 85))
    for r in seed_rows:
        r["J"] = balanced_objective(r["ipsae"], r["aff_prob"], r["aff_val"], r["qed"], r["sa"], r["g3"], c_aff=c_aff)
    seed_smis = [r["smiles"] for r in seed_rows]
    seed_map = {r["smiles"]: r for r in seed_rows}

    # Select n_extra diverse unlabeled pilot1 molecules to enrich g-bridge (N = 64 + n_extra)
    mw_p1 = np.array([float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in all_smis])
    cand_idx = [i for i in range(1536) if all_smis[i] not in seed_map and 320 <= mw_p1[i] <= 470]
    extra_smis = [all_smis[cand_idx[j]] for j in np.linspace(0, len(cand_idx) - 1, min(args.n_extra, len(cand_idx)), dtype=int)]
    eval_smis = seed_smis + extra_smis

    cache_pt = out_dir / f"cache_{args.target}_n{len(eval_smis)}.pt"
    if cache_pt.exists():
        ck = torch.load(cache_pt, map_location="cpu", weights_only=False)
        trunk_mode = ck["trunk_mode"]
        trunk_cache = ck["trunk_cache"]
        g_map = ck["g_map"]
        print(f"[Cache HIT] Loaded {len(trunk_cache)} trunks & {len(g_map)} g-vecs from {cache_pt}", flush=True)
        aff_model = load_boltz2_aff_model(device)
    else:
        # 1) Extract Boltz-2 rec=0 trunks (and auto-detect blind vs pocket)
        trunk_model = load_boltz2_trunk_model(device)
        trunk_mode = args.trunk_mode
        if trunk_mode == "auto":
            probe_cache = {}
            extract_boltz2_trunks(trunk_model, seq, ppos, seed_smis[:12], device, probe_cache, mode="blind", rec=0)
            c_blind = float(np.mean([v["c_mean"] for v in probe_cache.values()])) if probe_cache else 0.0
            trunk_mode = "blind" if c_blind >= 0.45 else "pocket"
            print(f"[AUTO-TRUNK {args.target.upper()}] c_blind={c_blind:.3f} -> trunk_mode={trunk_mode}", flush=True)
        trunk_cache = {}
        extract_boltz2_trunks(trunk_model, seq, ppos, eval_smis, device, trunk_cache, mode=trunk_mode, rec=0)
        del trunk_model
        torch.cuda.empty_cache()

        # 2) Load boltz2_aff.ckpt and harvest exact penultimate g_pre (128+128=256-d) and g_post (384+384=768-d)
        aff_model = load_boltz2_aff_model(device)
        g_map = extract_boltz2_aff_g(aff_model, seq, ppos, eval_smis, device, mode=trunk_mode, rec=0, steps=10)
        torch.save({"trunk_mode": trunk_mode, "trunk_cache": trunk_cache, "g_map": g_map}, cache_pt)
        print(f"[Cache SAVED] {cache_pt}", flush=True)

    # 3) Load COATI and encode all successfully extracted molecules
    aff_model.cpu(); torch.cuda.empty_cache()
    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device="cuda")
    enc.eval()
    ok_smis = [s for s in eval_smis if s in g_map and s in trunk_cache]
    Z_all, ok_z = coati_encode(enc, tok, ok_smis, "cuda")
    ok_smis = [s for s, o in zip(ok_smis, ok_z) if o]
    Z_all = Z_all[ok_z].float()

    cc = torch.load(COATI_DIR / "coati_grande_pilot1_2048.pt", map_location="cpu", weights_only=False)
    Y_p1, ok_p1 = cc["Y"].float(), np.asarray(cc["ok"], dtype=bool)
    ds_Y = Y_p1[ok_p1 & (mw_p1 >= 330) & (mw_p1 <= 480)]
    ds_norms = ds_Y.norm(dim=1)
    n_lo, n_hi = float(torch.quantile(ds_norms, 0.12).item()), float(torch.quantile(ds_norms, 0.92).item())
    z_std = float(Y_p1[ok_p1].std().item())
    z_rms = float(Y_p1[ok_p1].norm(dim=1).mean().item())
    D_z = torch.cdist(ds_Y[:512], ds_Y[:512], p=2.0); D_z.fill_diagonal_(1e9)
    z_step_scale = float(torch.median(torch.topk(D_z, k=5, dim=1, largest=False).values.mean(dim=1)).item()) * 0.55

    proj_u = build_pocket_pca([trunk_cache[s] for s in ok_smis])
    U_all = proj_u([trunk_cache[s] for s in ok_smis])
    u_rms = max(float(U_all.norm(dim=1).mean().item()), 1e-6)
    U_all_n = (U_all / u_rms).numpy()
    Z_all_n = (Z_all / z_rms).numpy()
    H_all_n = np.concatenate([U_all_n, 0.65 * Z_all_n], axis=1)

    G_pre = np.stack([g_map[s]["g_pre"] for s in ok_smis])     # [N, 256] (128+128)
    G1_pre = np.stack([g_map[s]["g1_pre"] for s in ok_smis])   # [N, 128]
    G_post = np.stack([g_map[s]["g_post"] for s in ok_smis])   # [N, 768]
    fast_av_raw = np.array([g_map[s]["fast_aff_val_raw"] for s in ok_smis])
    fast_av = np.array([g_map[s]["fast_aff_val"] for s in ok_smis])
    fast_ap = np.array([g_map[s]["fast_aff_prob"] for s in ok_smis])
    ok_mw = np.array([g_map[s]["mw"] for s in ok_smis])

    def apply_mw_corr(v_raw_arr, mw_arr):
        return 1.03525938 * v_raw_arr - 0.59992683 * (mw_arr ** 0.3) + 2.83288489

    # ==============================================================================
    # DIAGNOSTIC PART 1: STRICT 8-FOLD CV ANALYSIS OF BOLTZ-2 PENULTIMATE `g` (128-d)
    # ==============================================================================
    # Effective rank of g1_pre (128-d) & g_pre (256-d)
    def eff_rank(M):
        Mc = M.astype(np.float64) - M.mean(0, keepdims=True)
        sv = np.linalg.svd(Mc, compute_uv=False)
        p = (sv ** 2) / (np.sum(sv ** 2) + 1e-12)
        er = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        k90 = int(np.searchsorted(np.cumsum(p), 0.90) + 1)
        return {"eff_rank": round(er, 2), "k90": k90, "dim": M.shape[1]}

    aff_model.to(device)
    diag = {
        "target": args.target, "n_total": len(ok_smis), "trunk_mode": trunk_mode,
        "spectrum_g1_128": eff_rank(G1_pre),
        "spectrum_g_256": eff_rank(G_pre),
        "spectrum_z_256": eff_rank(Z_all.numpy()),
        "forward_cv": {},
        "backward_cv": {},
        "seed64_true_hf_cv": {},
    }

    # Forward: X -> g_pre (8-fold CV) + pass predicted g_hat through Boltz-2's FROZEN Affinity MLP!
    for name, Xfeat in [("Z_coati", Z_all_n), ("U_trunk", U_all_n), ("H_joint_UZ", H_all_n)]:
        G_hat, r2_g, alpha_g = kfold_ridge_predict(Xfeat, G_pre, k=8)
        with torch.no_grad():
            v_mlp_raw, p_mlp = eval_frozen_affinity_mlp(aff_model, torch.from_numpy(G_hat).float().to(device))
            v_mlp_raw = v_mlp_raw.cpu().numpy(); p_mlp = p_mlp.cpu().numpy()
            v_mlp_mw = apply_mw_corr(v_mlp_raw, ok_mw)
        # Compare vs direct Ridge predicting fast_av_raw, fast_av (mw), & fast_ap straight from Xfeat!
        v_dir_raw, _, _ = kfold_ridge_predict(Xfeat, fast_av_raw[:, None], k=8)
        v_dir_mw, _, _ = kfold_ridge_predict(Xfeat, fast_av[:, None], k=8)
        p_dir, _, _ = kfold_ridge_predict(Xfeat, fast_ap[:, None], k=8)
        diag["forward_cv"][name] = {
            "r2_to_g_pre": r2_g, "alpha": alpha_g,
            "frozen_mlp_rho_fast_AffV_raw": round(spearman(v_mlp_raw, fast_av_raw), 4),
            "direct_ridge_rho_fast_AffV_raw": round(spearman(v_dir_raw[:, 0], fast_av_raw), 4),
            "frozen_mlp_rho_fast_AffV_mw": round(spearman(v_mlp_mw, fast_av), 4),
            "direct_ridge_rho_fast_AffV_mw": round(spearman(v_dir_mw[:, 0], fast_av), 4),
            "frozen_mlp_rho_fast_AffP": round(spearman(p_mlp, fast_ap), 4),
            "direct_ridge_rho_fast_AffP": round(spearman(p_dir[:, 0], fast_ap), 4),
        }

    # Seed64 subset: compare frozen-MLP readout on G_hat vs direct Ridge against TRUE HF seed64 AffVal / AffProb / ipSAE!
    s_idx = [i for i, s in enumerate(ok_smis) if s in seed_map]
    true_av = np.array([seed_map[ok_smis[i]]["aff_val"] for i in s_idx])
    true_ap = np.array([seed_map[ok_smis[i]]["aff_prob"] for i in s_idx])
    true_ip = np.array([seed_map[ok_smis[i]]["ipsae"] for i in s_idx])
    s_mw = ok_mw[s_idx]
    # Exact fast g -> frozen MLP vs true HF (upper bound of fast g!)
    with torch.no_grad():
        v_exact_raw, p_exact_g = eval_frozen_affinity_mlp(aff_model, torch.from_numpy(G_pre[s_idx]).float().to(device))
        v_exact_g = apply_mw_corr(v_exact_raw.cpu().numpy(), s_mw)
        p_exact_g = p_exact_g.cpu().numpy()
    diag["seed64_true_hf_cv"]["exact_fast_g_frozen_mlp"] = {
        "rho_true_AffV_mw": round(spearman(v_exact_g, true_av), 4),
        "rho_true_AffP": round(spearman(p_exact_g, true_ap), 4),
        "rho_true_ipSAE_from_AffP": round(spearman(p_exact_g, true_ip), 4),
    }
    for name, Xfeat in [("Z_coati", Z_all_n), ("U_trunk", U_all_n), ("H_joint_UZ", H_all_n)]:
        G_hat, _, _ = kfold_ridge_predict(Xfeat, G_pre, k=8)
        with torch.no_grad():
            v_mlp_raw, p_mlp = eval_frozen_affinity_mlp(aff_model, torch.from_numpy(G_hat[s_idx]).float().to(device))
            v_mlp_mw = apply_mw_corr(v_mlp_raw.cpu().numpy(), s_mw)
            p_mlp = p_mlp.cpu().numpy()
        v_dir, _, _ = kfold_ridge_predict(Xfeat[s_idx], true_av[:, None], k=8)
        p_dir, _, _ = kfold_ridge_predict(Xfeat[s_idx], true_ap[:, None], k=8)
        diag["seed64_true_hf_cv"][name] = {
            "frozen_mlp_rho_true_AffV_mw": round(spearman(v_mlp_mw, true_av), 4),
            "direct_ridge_rho_true_AffV_mw": round(spearman(v_dir[:, 0], true_av), 4),
            "frozen_mlp_rho_true_AffP": round(spearman(p_mlp, true_ap), 4),
            "direct_ridge_rho_true_AffP": round(spearman(p_dir[:, 0], true_ap), 4),
        }

    # Backward: how much chemical identity does 128-d g1_pre / 256-d g_pre / 768-d g_post retain?
    for gname, Gfeat in [("g1_pre_128", G1_pre), ("g_pre_256", G_pre), ("g_post_768", G_post), ("U_trunk_ref", U_all_n)]:
        Z_hat, r2_z, _ = kfold_ridge_predict(Gfeat, Z_all.numpy(), k=8)
        rm = retrieval_metrics(Z_hat, Z_all.numpy())
        rm["r2"] = r2_z
        diag["backward_cv"][gname] = rm

    print("\n=== BOLTZ-2 PENULTIMATE `g` (128-d) DIAGNOSTIC SUMMARY ===", flush=True)
    print(json.dumps(diag, indent=2), flush=True)
    (out_dir / f"g_head_diagnostic_{args.target}.json").write_text(json.dumps(diag, indent=2) + "\n")

    # ==============================================================================
    # PART 2: END-TO-END BLIND-FOLDING PROPOSAL TEST (4 CONTROLLED ZERO-EXTRA-FOLD ARMS)
    # ==============================================================================
    # Fit differentiable affine map Z -> g_pre (using ALL N=160 ok_smis, zero extra Boltz-2 labels!)
    W_z2g, mu_z, mu_g = fit_affine_map(Z_all, torch.from_numpy(G_pre))
    W_z2g_d, mu_z_d, mu_g_d = W_z2g.to(device), mu_z.to(device), mu_g.to(device)
    W_g2z, br_g2z_r2 = fit_ridge_jacobian(torch.from_numpy(G_pre), Z_all)
    W_u2z, br_u2z_r2 = fit_ridge_jacobian(torch.from_numpy(U_all_n), Z_all)

    # Fit standard Joint GP gp_h on seed64 for pose + balanced control
    Z_s = Z_all[s_idx]
    U_s = torch.from_numpy(U_all_n[s_idx]).float()
    H_s = torch.from_numpy(H_all_n[s_idx]).float()
    G_s = torch.from_numpy(G_pre[s_idx]).float()
    y_J = torch.tensor([seed_map[ok_smis[i]]["J"] for i in s_idx], dtype=torch.float32)
    y_ip = torch.tensor([seed_map[ok_smis[i]]["ipsae"] for i in s_idx], dtype=torch.float32)
    gp_h = SimpleRBFGP(H_s, y_J)
    gp_z_pose = SimpleRBFGP(Z_s / z_rms, y_ip)
    gp_z_J = SimpleRBFGP(Z_s / z_rms, y_J)

    top12 = torch.topk(y_J, min(12, len(y_J))).indices
    Z_anc = Z_s[top12].clone()
    G_anc = G_s[top12].clone()

    # Trust-region parameters in Z space
    Z_ref = Z_all.to(device)
    with torch.no_grad():
        Dz = torch.cdist(Z_ref, Z_ref, p=2.0); Dz.fill_diagonal_(1e9)
        r_tr_z = float(torch.quantile(torch.topk(Dz, k=5, dim=1, largest=False).values.mean(dim=1), 0.85).item()) * 1.15
        r_rep_z = float(torch.median(torch.topk(Dz, k=5, dim=1, largest=False).values.mean(dim=1)).item()) * 0.65

    def optimize_z_via_frozen_mlp(use_pose_gp: bool) -> torch.Tensor:
        torch.manual_seed(42 if not use_pose_gp else 43)
        X = (Z_anc.to(device) + 0.05 * z_std * torch.randn_like(Z_anc.to(device))).detach().requires_grad_(True)
        opt = torch.optim.Adam([X], lr=0.06)
        eye = torch.eye(len(X), device=device)
        # Pre-move gp_z_pose to device via simple CPU/GPU helper
        for _ in range(90):
            opt.zero_grad()
            rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
            xn = X * (rn.clamp(min=n_lo, max=n_hi) / rn)
            g_pred = (xn - mu_z_d) @ W_z2g_d + mu_g_d
            v_pred, p_pred = eval_frozen_affinity_mlp(aff_model, g_pred)
            # Frozen Affinity MLP objective: lower AffVal (-v_pred) + higher log(AffProb)
            aff_obj = (-1.25 * v_pred + 1.00 * torch.log(p_pred.clamp_min(0.05))).sum()
            if use_pose_gp:
                d2 = torch.cdist(xn / z_rms, gp_z_pose.X.to(device), p=2.0).pow(2)
                Kq = torch.exp(-d2 / gp_z_pose.denom)
                mu_gpu = Kq @ gp_z_pose.alpha.to(device)
                pose_obj = 2.0 * mu_gpu.sum()
            else:
                pose_obj = 0.0
            d_k = torch.topk(torch.cdist(xn, Z_ref, p=2.0), k=5, dim=1, largest=False).values.mean(dim=1)
            tr_pen = F.relu(d_k - r_tr_z).pow(2).sum() * (14.0 / max(r_tr_z ** 2, 1e-4))
            d_s = torch.cdist(xn, xn, p=2.0) + eye * (r_rep_z * 2.0)
            rep_pen = F.relu(r_rep_z - d_s).pow(2).sum() * (3.0 / max(r_rep_z ** 2, 1e-4))
            loss = -(aff_obj + pose_obj) + tr_pen + rep_pen
            loss.backward(); opt.step()
        with torch.no_grad():
            rn = X.norm(dim=1, keepdim=True).clamp_min(1e-6)
            return (X * (rn.clamp(min=n_lo, max=n_hi) / rn)).detach().cpu()

    def optimize_direct_g_tangent() -> torch.Tensor:
        """Optimize g directly through Boltz-2's frozen Affinity MLP, then tangent-step dZ = dg @ W_{g->Z}."""
        G_ref = torch.from_numpy(G_pre).float().to(device)
        with torch.no_grad():
            Dg = torch.cdist(G_ref, G_ref, p=2.0); Dg.fill_diagonal_(1e9)
            r_tr_g = float(torch.quantile(torch.topk(Dg, k=5, dim=1, largest=False).values.mean(dim=1), 0.85).item()) * 1.15
        torch.manual_seed(44)
        G_opt = (G_anc.to(device) + 0.03 * G_ref.std() * torch.randn_like(G_anc.to(device))).detach().requires_grad_(True)
        opt = torch.optim.Adam([G_opt], lr=0.04)
        for _ in range(90):
            opt.zero_grad()
            v_pred, p_pred = eval_frozen_affinity_mlp(aff_model, G_opt)
            aff_obj = (-1.25 * v_pred + 1.00 * torch.log(p_pred.clamp_min(0.05))).sum()
            d_k = torch.topk(torch.cdist(G_opt, G_ref, p=2.0), k=5, dim=1, largest=False).values.mean(dim=1)
            tr_pen = F.relu(d_k - r_tr_g).pow(2).sum() * (14.0 / max(r_tr_g ** 2, 1e-4))
            loss = -aff_obj + tr_pen
            loss.backward(); opt.step()
        dg = (G_opt.detach().cpu() - G_anc).float()
        dZ_dir = F.normalize(dg @ W_g2z, dim=1)
        props = []
        for alpha in (0.45, 0.85, 1.30):
            Zp = Z_anc + (alpha * z_step_scale) * dZ_dir
            rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            props.append(Zp * (rn.clamp(min=n_lo, max=n_hi) / rn))
        return torch.cat(props, dim=0)

    def propose_control_joint_gp() -> torch.Tensor:
        torch.manual_seed(45)
        init_h = H_s[top12] + 0.05 * torch.randn_like(H_s[top12])
        H_opt = optimize_gp_native(H_s, gp_h, init_h, n_steps=80, lr=0.03, beta=0.45)
        d_u = U_s.shape[1]
        dU = (H_opt[:, :d_u] - U_s[top12]).float()
        dZ_f = F.normalize(dU @ W_u2z, dim=1)
        dZ_c = F.normalize(H_opt[:, d_u:] - 0.65 * (Z_anc / z_rms), dim=1)
        dZ_dir = F.normalize(dZ_f + 0.50 * dZ_c, dim=1)
        props = []
        for alpha in (0.45, 0.85, 1.30):
            Zp = Z_anc + (alpha * z_step_scale) * dZ_dir
            rn = Zp.norm(dim=1, keepdim=True).clamp_min(1e-6)
            props.append(Zp * (rn.clamp(min=n_lo, max=n_hi) / rn))
        return torch.cat(props, dim=0)

    arms_z = {
        "GHead_PureBackprop_Z": optimize_z_via_frozen_mlp(use_pose_gp=False),
        "GHead_Plus_PoseGP": optimize_z_via_frozen_mlp(use_pose_gp=True),
        "GHead_DirectG_Tangent": optimize_direct_g_tangent(),
        "Control_JointGP_NoG": propose_control_joint_gp(),
    }

    # Decode clean novel molecules for each arm and pick top-5 diverse leads by each arm's own surrogate score!
    panel = []
    for a_idx, (arm_name, Z_prop) in enumerate(arms_z.items()):
        cands = decode_clean_pool(enc, tok, Z_prop, n_lo, n_hi, z_std, base_excl, pcat, bcat, mfg, "cuda", target_n=48, seed=900 + a_idx)
        c_smis = [c["smiles"] for c in cands]
        Z_c, ok_c = coati_encode(enc, tok, c_smis, "cuda")
        cands_ok = [c for c, o in zip(cands, ok_c) if o]
        Z_c = Z_c[ok_c]
        with torch.no_grad():
            g_pred = (Z_c.to(device) - mu_z_d) @ W_z2g_d + mu_g_d
            v_p, p_p = eval_frozen_affinity_mlp(aff_model, g_pred)
            v_p, p_p = v_p.cpu().numpy(), p_p.cpu().numpy()
            mu_pose, _ = gp_z_pose.predict(Z_c / z_rms)
            mu_J, sd_J = gp_z_J.predict(Z_c / z_rms)
        scored = []
        for i, c in enumerate(cands_ok):
            if arm_name == "GHead_PureBackprop_Z":
                sc = float(-1.25 * v_p[i] + math.log(max(0.05, float(p_p[i]))))
            elif arm_name == "GHead_Plus_PoseGP":
                sc = float(-1.00 * v_p[i] + math.log(max(0.05, float(p_p[i]))) + 1.50 * float(mu_pose[i]))
            elif arm_name == "GHead_DirectG_Tangent":
                sc = float(-1.25 * v_p[i] + math.log(max(0.05, float(p_p[i]))))
            else:
                sc = float(mu_J[i] + 0.35 * sd_J[i])
            scored.append((c, sc))
        scored.sort(key=lambda x: -x[1])
        picked, pfps = [], []
        for c, sc in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                entry = dict(c)
                entry["target"] = args.target; entry["arm"] = arm_name; entry["role"] = arm_name
                entry["name"] = f"gh_{args.target}_{arm_name[:12].lower()}_{len(picked)}"
                entry["surrogate_score"] = round(sc, 3)
                picked.append(entry); pfps.append(fp)
            if len(picked) == 5:
                break
        panel.extend(picked)
        print(f"  [{arm_name:24s}] decoded={len(cands_ok):2d} -> picked {len(picked)} diverse leads", flush=True)

    panel_p = out_dir / f"g_head_panel_{args.target}.json"
    panel_p.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"SAVED {panel_p} ({len(panel)} leads) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
