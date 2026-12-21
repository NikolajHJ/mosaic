"""Phase 14C — Protenix Base v1.0.0 Structural Cross-Validation across ALL 11 Core Zero-Boltz-2 High-Fidelity Arms (326 complexes, 6 DBMol proteins).

Loads Protenix Base v1.0.0 ONCE onto RTX 4080 (BF16) and scores all 326 unique complexes across
all 6 targets, testing whether protein-folding stitched arms (FlowMatching, LOPO N=64/16,
InvPullback Zero-Vina, NF4, Maiorca-2024) outperform COATI_Direct_VinaOnly_NoFold,
top5_best_anchors, FromScratch_N16, and random_vae_prior on 3D protein-pocket contact probability!
"""
import argparse, gc, itertools, json, os, statistics, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch

OFFICIAL_PX = Path("/opt/bachelor-latent-study-20261217/official-px")
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = str(OFFICIAL_PX)

sys.path.insert(0, str(OFFICIAL_PX / "feature-deps"))
sys.path.insert(0, "/opt/rep_stitching_20261220")

import torch
from rdkit import RDLogger, rdBase
from rdkit.Chem import AllChem

from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device

from mypc_gpu_oracle_worker import atomic_write, get_pocket_json
from mypc_protenix_3rd_oracle_6p import exact_wilcoxon_p, load_protenix_base

RDLogger.DisableLog("rdApp.*")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]

CURRENT_SEED = 17
_orig_embed = AllChem.EmbedMolecule


def _seeded_embed(mol, *args, **kwargs):
    kwargs["randomSeed"] = CURRENT_SEED + int(bool(kwargs.get("useRandomCoords", False)))
    return _orig_embed(mol, *args, **kwargs)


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
    try:
        for tgt in STD6:
            trows = by_tgt[tgt]
            pocket = get_pocket_json(tgt)
            seq = pocket["protein_sequence"]
            pidx = torch.tensor([r["sequence_position"] - 1 for r in pocket["residues"]], dtype=torch.long, device=device)
            n_protein = len(seq)

            need = list(dict.fromkeys(r["smiles"] for r in trows))
            entries = [
                {"name": f"a11_{tgt}_{i}", "sequences": [{"proteinChain": {"sequence": seq, "count": 1}}, {"ligand": {"ligand": s, "count": 1}}]}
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
                        if (i + 1) % 15 == 0 or i + 1 == len(need):
                            print(f"  [Protenix 11-Arms {tgt.upper()}] {i+1}/{len(need)} done", flush=True)
            finally:
                if os.path.exists(json_path):
                    os.remove(json_path)

            for r in trows:
                r.update(px_map.get(r["smiles"], {"px_ok": False}))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    arms = sorted(set(r["arm"] for r in rows))
    arm_sum = {}
    for arm in arms:
        per_t = {}
        for t in STD6:
            sub = [r for r in rows if r["arm"] == arm and r["target"].lower() == t and r.get("px_ok")]
            if sub:
                per_t[t] = {
                    "n": len(sub),
                    "px_mean": round(statistics.mean(r["px_contact"] for r in sub), 4),
                    "px_best": round(max(r["px_contact"] for r in sub), 4),
                    "px_max_mean": round(statistics.mean(r["px_contact_max"] for r in sub), 4),
                }
        arm_sum[arm] = {
            "n_total": sum(v["n"] for v in per_t.values()),
            "px_mean_6p": round(statistics.mean(per_t[t]["px_mean"] for t in STD6), 4),
            "px_best_6p": round(statistics.mean(per_t[t]["px_best"] for t in STD6), 4),
            "px_max_mean_6p": round(statistics.mean(per_t[t]["px_max_mean"] for t in STD6), 4),
            "per_target": per_t,
        }

    pairs = {}
    for a in ["InvPullback_PX_PureContact_ZeroVina", "InvPullback_PX_Joint_ZOpt", "COATI_Single_FlowMatching_NonVAE", "LOPO_UnivPlusRes64_N64GP", "LOPO_UltraLow_N16_96xCheaper", "irp_nw_br_rbf_normfix"]:
        for b in ["COATI_Direct_VinaOnly_NoFold", "top5_best_anchors", "random_vae_prior", "FromScratch_N16_NoLOPO"]:
            if a in arm_sum and b in arm_sum:
                diffs = [arm_sum[a]["per_target"][t]["px_mean"] - arm_sum[b]["per_target"][t]["px_mean"] for t in STD6]
                pairs[f"{a}_vs_{b}"] = {
                    "delta": round(statistics.mean(diffs), 4),
                    "wins": f"{sum(1 for d in diffs if d > 0)}/6",
                    "wilcoxon_p": exact_wilcoxon_p(diffs),
                }

    atomic_write(out_p, {"summary": arm_sum, "paired_wilcoxon_6p": pairs, "rows": rows, "elapsed_s": round(time.time() - t0, 1)})
    print("\n=== PROTENIX BASE 11-ARM ZERO-BOLTZ-2 CROSS-VALIDATION LEADERBOARD ===", flush=True)
    for arm, s in sorted(arm_sum.items(), key=lambda x: -x[1]["px_mean_6p"]):
        print(f"  {arm:36s} n={s['n_total']:2d} | PX_Contact {s['px_mean_6p']:.4f} (best {s['px_best_6p']:.4f}) | Peak {s['px_max_mean_6p']:.4f}", flush=True)
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
