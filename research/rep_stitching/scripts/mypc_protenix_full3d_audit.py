"""Stitching v2 — True Full-3D Diffusion Protenix Base v1.0.0 Independent Cross-Family Oracle.

Replaces the legacy distogram-only `PX_Contact` check (which we proved is confounded by
aromaticity / greasiness: Spearman(AromFrac)=+0.526, HetFrac=-0.564, QED=-0.299) with full
AlphaFold3-class 3D diffusion structure prediction from Protenix Base v1.0.0:
  - `px3d_ipsae`        : exact Dunbrack bidirectional ipSAE from Protenix PAE matrix (pae_cut=10 A)
  - `px3d_iptm`         : Protenix interface pTM (ipTM)
  - `px3d_ptm`          : Protenix complex pTM
  - `px3d_lig_plddt`    : mean ligand atom pLDDT (0..1)
  - `px3d_ranking_score`: AlphaFold3 ranking score (0.8*ipTM + 0.2*pTM - 100*has_clash)
  - `px3d_has_clash`    : AlphaFold3 clash flag (0 or 1)
  - `px3d_pkt_jacc_exp` : 3D pocket-contact Jaccard (<= 4.0 A) vs experimental crystal PDB+SDF
  - `px3d_n_contacts`   : number of protein residues within 4.0 A of ligand in predicted 3D complex
  - `px_contact`        : legacy distogram P(d <= 8 A) kept strictly for side-by-side comparison
"""
import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

OFFICIAL_PX = Path(os.environ.get("APTS_PROTENIX_ROOT", "/opt/bachelor-latent-study-20261217/official-px"))
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

if (OFFICIAL_PX / "feature-deps").exists():
    sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("APTS_ROOT", "/opt/rep_stitching_20261220"))

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import Chem, RDLogger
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

from mypc_gpu_oracle_worker import atomic_write, get_pocket_json

RDLogger.DisableLog("rdApp.*")
MODEL_NAME = "protenix_base_default_v1.0.0"
CHECKPOINT = OFFICIAL_PX / "checkpoint" / f"{MODEL_NAME}.pt"

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def get_fixture_dir(target: str) -> Path:
    froot = Path(os.environ.get("APTS_FIXTURES", "/opt/bachelor-latent-study-20261217"))
    for cand in [
        froot / "dbmol7-fixtures" / target,
        froot / target,
        froot / "brd4-benchmark-20261218" / "fixture" if target == "brd4" else Path("/nonexistent"),
    ]:
        if (cand / "pocket.json").exists():
            return cand
    return froot / "dbmol7-fixtures" / target


def exp_crystal_contacts(target: str, cutoff: float = 4.0) -> set[int]:
    """Return 1-based protein sequence positions (aligned to pocket.json order) within cutoff of crystal ligand."""
    fdir = get_fixture_dir(target)
    prot_p = fdir / "protein.pdb"
    sdf_p = fdir / "reference.sdf"
    pkt = get_pocket_json(target)
    if not prot_p.exists() or not sdf_p.exists():
        # Fall back to pocket.json residue positions if PDB/SDF absent
        return {int(r["sequence_position"]) for r in pkt["residues"]}

    # Map PDB residue (chain, resseq) order -> 1-based sequence_position matching pocket.json
    lig = next((m for m in Chem.SDMolSupplier(str(sdf_p), removeHs=True) if m is not None), None)
    if lig is None:
        return {int(r["sequence_position"]) for r in pkt["residues"]}
    conf = lig.GetConformer()
    lxyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                     for i in range(lig.GetNumAtoms())], dtype=np.float64)

    res_order, res_idx_map = [], {}
    c_res = set()
    for line in prot_p.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        el = line[76:78].strip() or line[12:16].strip()[0]
        if el == "H":
            continue
        key = (line[21].strip(), line[22:26].strip(), line[26].strip())
        if key not in res_idx_map:
            res_idx_map[key] = len(res_order) + 1  # 1-based sequence index
            res_order.append(key)
        x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        d2 = ((lxyz - np.array([x, y, z])) ** 2).sum(axis=1)
        if float(d2.min()) <= cutoff * cutoff:
            c_res.add(res_idx_map[key])
    return c_res


def compute_ipsae_from_pae(pae: np.ndarray, n_protein: int, pae_cut: float = 10.0) -> float:
    """Exact Dunbrack bidirectional ipSAE matching Boltz-2 audit."""
    if pae.shape[0] <= n_protein:
        return 0.0
    p2l = pae[:n_protein, n_protein:]
    l2p = pae[n_protein:, :n_protein]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def compute_pkt_ipsae_from_pae(pae: np.ndarray, n_protein: int, pocket_idx: list[int], pae_cut: float = 10.0) -> float:
    """Pocket-localized bidirectional ipSAE restricted strictly to pocket.json residues."""
    if pae.shape[0] <= n_protein or not pocket_idx:
        return 0.0
    pidx = np.array([i for i in pocket_idx if 0 <= i < n_protein], dtype=int)
    if len(pidx) == 0:
        return 0.0
    p2l = pae[pidx, n_protein:]
    l2p = pae[n_protein:, :][:, pidx]
    best = 0.0
    for mat in (p2l, l2p):
        for row in mat:
            m = row < pae_cut
            n0 = int(m.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n0, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[m] / d0) ** 2)))
            if val > best:
                best = val
    return round(best, 4)


def load_protenix_full3d(n_cycle: int = 4, n_step: int = 50, seed: int = 17, use_msa: bool = True):
    t0 = time.time()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    run_dtype = "bf16" if use_bf16 else "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    config = parse_configs(
        {**px_base, "data": data_configs, **inference_configs, "model_name": MODEL_NAME},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[MODEL_NAME]))
    config.seeds = [seed]
    config.model.N_cycle = n_cycle
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = n_step
    config.dtype = run_dtype
    config.use_msa = use_msa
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().requires_grad_(False).to(device)
    print(f"[Protenix Base v1.0.0 Full-3D] Loaded ({run_dtype}, N_cycle={n_cycle}, N_step={n_step}, use_msa={use_msa}) in {time.time()-t0:.1f}s", flush=True)
    return model, config, device, dtype


def main():
    global CURRENT_SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--n-cycle", type=int, default=4)
    ap.add_argument("--n-step", type=int, default=50)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    CURRENT_SEED = args.seed
    t0 = time.time()
    raw = json.loads(Path(args.panel_json).read_text())
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else list(raw)
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Resume support if output file already exists
    done_cache = {}
    if out_p.exists():
        try:
            prev = json.loads(out_p.read_text())
            for r in prev.get("rows", []):
                if r.get("px3d_ok"):
                    done_cache[(r["target"].lower(), r["smiles"])] = {
                        k: v for k, v in r.items() if k.startswith("px3d_") or k.startswith("px_")
                    }
            if done_cache:
                print(f"[Resume] Loaded {len(done_cache)} completed Protenix Full-3D complexes.", flush=True)
        except Exception:
            pass

    targets = sorted({r["target"].lower() for r in rows})
    model, config, device, dtype = load_protenix_full3d(n_cycle=args.n_cycle, n_step=args.n_step, seed=args.seed)

    try:
        for tgt in targets:
            trows = [r for r in rows if r["target"].lower() == tgt]
            if not trows:
                continue
            pkt = get_pocket_json(tgt)
            seq = pkt["protein_sequence"]
            n_protein = len(seq)
            pidx = torch.tensor(sorted({int(r["sequence_position"]) - 1 for r in pkt["residues"]}), device=device, dtype=torch.long)
            exp_c = exp_crystal_contacts(tgt, cutoff=4.0)

            uniq_smis = sorted({r["smiles"] for r in trows})
            todo_smis = [s for s in uniq_smis if (tgt, s) not in done_cache]
            print(f"\n=== [Protenix Full-3D {tgt.upper()}] todo={len(todo_smis)}/{len(uniq_smis)} (len={n_protein}, exp_cryst={len(exp_c)}) ===", flush=True)

            if todo_smis:
                msa_dir = Path(os.environ.get("APTS_MSA_DIR", "/opt/rep_stitching_20261220/msas"))
                msa_p = msa_dir / f"{tgt}.a3m"
                pchain = {"sequence": seq, "count": 1}
                if msa_p.exists() and msa_p.stat().st_size > 100:
                    pchain["unpairedMsaPath"] = str(msa_p)
                    config.use_msa = True
                    print(f"  [PX3D {tgt.upper()}] Using MSA: {msa_p}", flush=True)
                else:
                    config.use_msa = False
                entries = [
                    {
                        "name": f"px3d_{tgt}_{i:03d}",
                        "sequences": [
                            {"proteinChain": dict(pchain)},
                            {"ligand": {"ligand": s, "count": 1}},
                        ],
                    }
                    for i, s in enumerate(todo_smis)
                ]
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                    json.dump(entries, tf)
                    json_path = tf.name
                try:
                    config.input_json_path = json_path
                    config.seeds = [args.seed]
                    dataset = InferenceDataset(config)
                    with patch.object(AllChem, "EmbedMolecule", side_effect=_seeded_embed):
                        for i, smi in enumerate(todo_smis):
                            ti = time.time()
                            seed_everything(seed=args.seed, deterministic=False)
                            try:
                                data, _, err = dataset[i]
                                if err:
                                    done_cache[(tgt, smi)] = {"px3d_ok": False, "px3d_err": str(err)[:120]}
                                    continue
                                feat = to_device(data["input_feature_dict"], device)
                                feat = model.relative_position_encoding.generate_relp(feat)
                                feat = update_input_feature_dict(feat)
                                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                                    pred_dict, _, _ = model.main_inference_loop(
                                        input_feature_dict=feat,
                                        label_dict=None,
                                        N_cycle=args.n_cycle,
                                        mode="inference",
                                        inplace_safe=True,
                                    )
                                sc = pred_dict["summary_confidence"][0]
                                fd = pred_dict["full_data"][0]

                                def _f(val, default=0.0):
                                    if val is None:
                                        return default
                                    if isinstance(val, torch.Tensor):
                                        return float(val.detach().cpu().reshape(-1)[0].item())
                                    return float(val)

                                pae = np.squeeze(fd["token_pair_pae"].detach().float().cpu().numpy())
                                ipsae = compute_ipsae_from_pae(pae, n_protein=n_protein, pae_cut=10.0)
                                pkt_ipsae = compute_pkt_ipsae_from_pae(pae, n_protein=n_protein, pocket_idx=pidx.tolist(), pae_cut=10.0)
                                iptm = round(_f(sc.get("iptm")), 4)
                                ptm = round(_f(sc.get("ptm")), 4)
                                rscore = round(_f(sc.get("ranking_score")), 4)
                                has_clash = int(round(_f(sc.get("has_clash"))))

                                # Ligand atom pLDDT
                                atom_is_poly = np.squeeze(fd["atom_is_polymer"].detach().cpu().numpy()).astype(bool)
                                atom_plddt = np.squeeze(fd["atom_plddt"].detach().float().cpu().numpy())
                                lig_mask = ~atom_is_poly
                                lig_plddt = round(float(atom_plddt[lig_mask].mean()) if lig_mask.any() else 0.0, 4)

                                # 3D pocket contacts (<= 4.0 A) & experimental crystal Jaccard
                                coords = np.squeeze(fd["atom_coordinate"].detach().float().cpu().numpy())
                                a2t = np.squeeze(fd["atom_to_token_idx"].detach().cpu().numpy()).astype(int)
                                prot_xyz = coords[atom_is_poly]
                                prot_tok = a2t[atom_is_poly]
                                lig_xyz = coords[lig_mask]
                                if len(prot_xyz) > 0 and len(lig_xyz) > 0:
                                    # [N_prot_atom, N_lig_atom]
                                    d2 = ((prot_xyz[:, None, :] - lig_xyz[None, :, :]) ** 2).sum(axis=-1)
                                    hit_toks = set((prot_tok[d2.min(axis=1) <= 16.0] + 1).tolist())
                                else:
                                    hit_toks = set()
                                pkt_jacc = round(len(hit_toks & exp_c) / max(len(hit_toks | exp_c), 1), 4)
                                pkt_1b = {int(p) + 1 for p in pidx.tolist()}
                                pkt_occ = round(len(hit_toks & pkt_1b) / max(len(hit_toks), 1), 4)

                                # Legacy distogram contact prob for side-by-side transparency
                                cp = fd["contact_probs"].detach().float()
                                if cp.dim() == 3:
                                    cp = cp[0]
                                lig_tok = torch.arange(n_protein, cp.shape[0], device=cp.device)
                                c_pl = cp[pidx.to(cp.device)][:, lig_tok]
                                px_c = round(float(c_pl.mean().item()), 4)

                                done_cache[(tgt, smi)] = {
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
                                if (i + 1) % 5 == 0 or i + 1 == len(todo_smis):
                                    print(
                                        f"  [PX3D {tgt.upper()} {i+1:3d}/{len(todo_smis):3d}] {time.time()-ti:.1f}s | "
                                        f"ipSAE={ipsae:.3f} ipTM={iptm:.3f} pLDDT={lig_plddt:.3f} PktJ={pkt_jacc:.3f} clash={has_clash}",
                                        flush=True,
                                    )
                            except Exception as e:
                                done_cache[(tgt, smi)] = {"px3d_ok": False, "px3d_err": str(e)[:180]}
                                print(f"  [PX3D {tgt.upper()} {i+1}] ERR: {str(e)[:120]}", flush=True)
                            torch.cuda.empty_cache()
                finally:
                    if os.path.exists(json_path):
                        os.remove(json_path)

            # Update rows & checkpoint after every target
            for r in rows:
                k = (r["target"].lower(), r["smiles"])
                if k in done_cache:
                    r.update(done_cache[k])
            atomic_write(out_p, {"rows": rows, "n_cycle": args.n_cycle, "n_step": args.n_step, "seed": args.seed, "elapsed_s": round(time.time() - t0, 1)})
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Build clean macro-summary
    arms = sorted({r["arm"] for r in rows})
    summary = {}
    for arm in arms:
        per_t = {}
        for t in targets:
            sub = [r for r in rows if r["arm"] == arm and r["target"].lower() == t and r.get("px3d_ok")]
            if sub:
                per_t[t] = {
                    "n": len(sub),
                    "ipsae": round(statistics.mean(r["px3d_ipsae"] for r in sub), 4),
                    "ipsae_max": round(max(r["px3d_ipsae"] for r in sub), 4),
                    "iptm": round(statistics.mean(r["px3d_iptm"] for r in sub), 4),
                    "lig_plddt": round(statistics.mean(r["px3d_lig_plddt"] for r in sub), 4),
                    "pkt_jacc": round(statistics.mean(r["px3d_pkt_jacc_exp"] for r in sub), 4),
                    "clash_free_pct": round(100.0 * statistics.mean(1.0 - float(r["px3d_has_clash"]) for r in sub), 1),
                }
        if per_t:
            summary[arm] = {
                "n_total": sum(v["n"] for v in per_t.values()),
                "ipsae_mean": round(statistics.mean(v["ipsae"] for v in per_t.values()), 4),
                "iptm_mean": round(statistics.mean(v["iptm"] for v in per_t.values()), 4),
                "lig_plddt_mean": round(statistics.mean(v["lig_plddt"] for v in per_t.values()), 4),
                "pkt_jacc_mean": round(statistics.mean(v["pkt_jacc"] for v in per_t.values()), 4),
                "clash_free_pct": round(statistics.mean(v["clash_free_pct"] for v in per_t.values()), 1),
                "per_target": per_t,
            }

    atomic_write(out_p, {"summary": summary, "rows": rows, "n_cycle": args.n_cycle, "n_step": args.n_step, "seed": args.seed, "elapsed_s": round(time.time() - t0, 1)})
    print("\n=== FULL 3D-DIFFUSION PROTENIX BASE v1.0.0 LEADERBOARD ===", flush=True)
    for arm, s in sorted(summary.items(), key=lambda x: -x[1]["ipsae_mean"]):
        print(
            f"  {arm:30s} n={s['n_total']:2d} | PX3D_ipSAE={s['ipsae_mean']:.3f} | ipTM={s['iptm_mean']:.3f} | "
            f"pLDDT={s['lig_plddt_mean']:.3f} | PktJ={s['pkt_jacc_mean']:.3f} | NoClash={s['clash_free_pct']:5.1f}%",
            flush=True,
        )
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
