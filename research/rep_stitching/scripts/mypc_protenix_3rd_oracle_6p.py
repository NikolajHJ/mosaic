"""Phase 13C — Independent 3rd-Oracle Structural Cross-Validation (Protenix Base v1.0.0) on mypc RTX 4080:
Scores 126 unique complexes across ALL 6 DBMol proteins (BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I):
  - crystal_ref                  (1/target =  6): native co-crystallized ligand
  - closed_loop_boltz2_guided_5s (5/target = 30): top 5-seed Boltz-2-guided leads (STRICTLY HELD-OUT 3rd oracle!)
  - zero_boltz2_5s               (5/target = 30): top 5-seed strictly Zero-Boltz-2 leads
  - top5_best_anchors            (5/target = 30): virtual-screening baseline from 1,536 neutral anchors
  - random_prior_control         (5/target = 30): un-steered valid drug-like prior negative control

Loads Protenix Base v1.0.0 ONCE onto RTX 4080 (BF16) and scores all 126 complexes back-to-back
using read-only checkpoint & feature-deps from `/opt/bachelor-latent-study-20261217/official-px`.
Computes exact paired 6-target Wilcoxon p-values across categories.
"""
import argparse, gc, itertools, json, os, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch

OFFICIAL_PX = Path("/opt/bachelor-latent-study-20261217/official-px")
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, "/opt/rep_stitching_20261220")

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import RDLogger, rdBase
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
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
MODEL_NAME = "protenix_base_default_v1.0.0"
CHECKPOINT = OFFICIAL_PX / "checkpoint" / f"{MODEL_NAME}.pt"

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


def exact_wilcoxon_p(diffs):
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    for r, idx in enumerate(order, 1):
        ranks[idx] = float(r)
    w_obs = sum(ranks[i] for i in range(n) if nz[i] > 0)
    w_tot = n * (n + 1) / 2.0
    w_min = min(w_obs, w_tot - w_obs)
    cnt = sum(
        1
        for bits in itertools.product([0, 1], repeat=n)
        if min(sum(ranks[i] for i in range(n) if bits[i]), w_tot - sum(ranks[i] for i in range(n) if bits[i])) <= w_min + 1e-12
    )
    return round(cnt / (2 ** n), 5)


def load_protenix_base(n_cycle: int = 4, seed: int = 17):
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
    config.sample_diffusion.N_step = 1
    config.dtype = run_dtype
    config.use_msa = False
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
    print(f"[Protenix Base v1.0.0] Loaded once ({run_dtype}) on {device} in {time.time()-t0:.1f}s", flush=True)
    return model, config, device, dtype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--n-cycle", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    rows = json.loads(Path(args.panel_json).read_text())

    model, config, device, dtype = load_protenix_base(n_cycle=args.n_cycle, seed=args.seed)
    bin_params = sample_confidence.get_bin_params(model.configs.loss.distogram)

    global CURRENT_SEED
    CURRENT_SEED = args.seed

    by_tgt = {t: [r for r in rows if r["target"].lower() == t] for t in STD6}
    cats = ["crystal_ref", "closed_loop_boltz2_guided_5s", "zero_boltz2_5s", "top5_best_anchors", "random_prior_control"]
    cat_means = {c: [] for c in cats}
    cat_bests = {c: [] for c in cats}
    cat_maxc = {c: [] for c in cats}
    per_target_out = {}

    try:
        for tgt in STD6:
            trows = by_tgt[tgt]
            pocket = get_pocket_json(tgt)
            seq = pocket["protein_sequence"]
            pidx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long, device=device)
            n_protein = len(seq)

            need = list(dict.fromkeys(r["smiles"] for r in trows if r.get("smiles")))
            entries = [
                {"name": f"px_{tgt}_{i}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": s, "count": 1}}]}
                for i, s in enumerate(need)
            ]
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
                json_path = tf.name
                json.dump(entries, tf)

            px_map = {}
            try:
                config.input_json_path = json_path
                config.seeds = [args.seed]
                dataset = InferenceDataset(config)
                with patch.object(AllChem, "EmbedMolecule", _seeded_embed):
                    for i, smi in enumerate(need):
                        seed_everything(args.seed, deterministic=False)
                        rdBase.SeedRandomNumberGenerator(args.seed)
                        try:
                            data, _, err = dataset[i]
                            if err:
                                px_map[smi] = {"px_ok": False, "px_err": str(err)[:120]}
                                continue
                            feat = to_device(data["input_feature_dict"], device)
                            feat = model.relative_position_encoding.generate_relp(feat)
                            feat = update_input_feature_dict(feat)
                            n_tok = int(feat["residue_index"].shape[-1])
                            if n_tok <= n_protein:
                                px_map[smi] = {"px_ok": False, "px_err": "no_lig_tokens"}
                                continue
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                                _, _, z = model.get_pairformer_output(input_feature_dict=feat, N_cycle=args.n_cycle, inplace_safe=True)
                                dist_logits = model.distogram_head(z)
                                p_cont = sample_confidence.compute_contact_prob(dist_logits.float(), **bin_params)
                            lig_idx = torch.arange(n_protein, n_tok, device=device)
                            c_pl = p_cont[pidx][:, lig_idx]
                            px_map[smi] = {
                                "px_ok": True,
                                "px_contact": round(float(c_pl.mean().item()), 4),
                                "px_contact_max": round(float(c_pl.max().item()), 4),
                            }
                        except Exception as e:
                            px_map[smi] = {"px_ok": False, "px_err": str(e)[:150]}
                        if (i + 1) % 7 == 0 or i + 1 == len(need):
                            print(f"  [Protenix 3rd-Oracle {tgt.upper()}] {i+1}/{len(need)} done", flush=True)
            finally:
                if os.path.exists(json_path):
                    os.remove(json_path)

            for r in trows:
                r.update(px_map.get(r["smiles"], {"px_ok": False}))

            tsum = {}
            for c in cats:
                sub = [r for r in trows if r["category"] == c and r.get("px_ok") and r.get("px_contact") is not None]
                if sub:
                    cs = [float(r["px_contact"]) for r in sub]
                    cms = [float(r["px_contact_max"]) for r in sub]
                    m_c = round(float(np.mean(cs)), 4)
                    b_c = round(float(max(cs)), 4)
                    m_mx = round(float(np.mean(cms)), 4)
                    tsum[c] = {"n": len(sub), "px_contact_mean": m_c, "px_contact_best": b_c, "px_contact_max_mean": m_mx}
                    cat_means[c].append(m_c)
                    cat_bests[c].append(b_c)
                    cat_maxc[c].append(m_mx)
            per_target_out[tgt] = {"summary": tsum, "rows": trows}
            print(
                f"==> {tgt.upper():4s}: cryst={tsum['crystal_ref']['px_contact_mean']:.4f} | "
                f"closed_loop={tsum['closed_loop_boltz2_guided_5s']['px_contact_mean']:.4f} (best {tsum['closed_loop_boltz2_guided_5s']['px_contact_best']:.4f}) | "
                f"zero_bz={tsum['zero_boltz2_5s']['px_contact_mean']:.4f} (best {tsum['zero_boltz2_5s']['px_contact_best']:.4f}) | "
                f"anc={tsum['top5_best_anchors']['px_contact_mean']:.4f} | rand={tsum['random_prior_control']['px_contact_mean']:.4f}",
                flush=True,
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def wtest(a, b):
        diffs = [x - y for x, y in zip(a, b)]
        return {"delta": round(float(np.mean(diffs)), 4), "wins": f"{sum(1 for d in diffs if d > 0)}/6", "wilcoxon_p": exact_wilcoxon_p(diffs)}

    summary = {
        "n_targets": len(STD6),
        "n_complexes": len(rows),
        "per_category_6p_mean": {
            c: {
                "px_contact_mean": round(float(np.mean(cat_means[c])), 4),
                "px_contact_best_mean": round(float(np.mean(cat_bests[c])), 4),
                "px_contact_max_mean": round(float(np.mean(cat_maxc[c])), 4),
            }
            for c in cats
        },
        "paired_wilcoxon_6p": {
            "closed_loop_mean_vs_random_prior": wtest(cat_means["closed_loop_boltz2_guided_5s"], cat_means["random_prior_control"]),
            "closed_loop_mean_vs_top5_anchors": wtest(cat_means["closed_loop_boltz2_guided_5s"], cat_means["top5_best_anchors"]),
            "closed_loop_mean_vs_crystal": wtest(cat_means["closed_loop_boltz2_guided_5s"], cat_means["crystal_ref"]),
            "closed_loop_best_vs_crystal": wtest(cat_bests["closed_loop_boltz2_guided_5s"], cat_means["crystal_ref"]),
            "zero_boltz2_mean_vs_random_prior": wtest(cat_means["zero_boltz2_5s"], cat_means["random_prior_control"]),
            "zero_boltz2_mean_vs_top5_anchors": wtest(cat_means["zero_boltz2_5s"], cat_means["top5_best_anchors"]),
            "zero_boltz2_best_vs_crystal": wtest(cat_bests["zero_boltz2_5s"], cat_means["crystal_ref"]),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    atomic_write(out_p, {"summary": summary, "per_target": per_target_out})
    print("\n=== INDEPENDENT 3RD-ORACLE PROTENIX BASE 6-TARGET SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
