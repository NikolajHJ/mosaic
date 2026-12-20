"""Publication-Grade Statistical Aggregator for the 15-Method x 8-Protein (+ 4 Multi-Model) Bridge Benchmark.

Aggregates:
  - Part 1: Alignment & zero-gallery reconstruction across N = 128, 256, 512 (3 draws each), N = 1,536,
            and Equal-Compute 512-pass repeat check + wall-clock timing.
  - Part 2: Unfiltered 32-mol generation quality (GNINA Vina + CNN, QED, SA, PAINS + Brenk alert-free rate,
            drug-sized rate, uniqueness, pairwise diversity, crystal NN-Tanimoto, 225k VAE corpus NN-Tanimoto,
            and 0% anchor memorization check).
  - Part 3: Real GPU Oracles (Boltz-2 ipSAE, ipTM, AffVal, pBind; Protenix Base contact; 3D pose geometry/clash pass)
            summarized:
              (a) Per protein across all 8 DBMol targets (explicitly separating 5L2M & 2V3D msa:empty folding!),
              (b) Across all 8 targets (single-model), 6 well-folded single-seq targets, and 4 multi-model targets,
              (c) With paired win-rates, exact two-sided Wilcoxon signed-rank p-values (scipy.stats.wilcoxon),
                  exact sign-flip permutation p-values, and 95% bootstrap CIs vs crystal_ref, top5_best_anchors,
                  plain_ridge, relrep_ridge, and irp_nw_blockridge!
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path("/work3/s224177/stitching_mol_20261219/results")
ALL_8 = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]
WELL_FOLDED_6 = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn"]
MSA_EMPTY_SENSITIVE_2 = ["2v3d", "5l2m"]
MULTI_4 = ["brd4", "2p15", "3zme", "4zzn"]

METHOD_DISPLAY_LABELS = {
    "relrep_ridge": "RelRep + Ridge hybrid (ours; not published Moschella 2023)",
    "maiorca2024_irp_pinv": "Maiorca 2024 IRP (target-anchor pinv, no Ridge)",
    "maiorca2024_irp_pinv_raw": "Maiorca 2024 IRP (target-anchor pinv, raw unscaled, no Ridge)",
    "maiorca2024_irp_cosmatch": "Maiorca 2024 IRP (cosine-matching, no Ridge)",
}

ALL_ARMS = [
    "crystal_ref",
    "irp_nw_blockridge", "irp_nw_br_rbf", "raw_space_nw_br", "zca_blockridge",
    "plain_ridge", "pls_regression", "relrep_ridge",
    "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch",
    "platos_key_procrustes",
    "uab_bus", "clip_adapter", "flow_matching", "residual_mlp",
    "top5_best_anchors", "random_vae_prior", "shuffled_anchor_stitcher",
]


def paired_tests(a, b, higher_is_better=True, n_boot=5000, seed=42):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    n = len(diff)
    mean_d = float(diff.mean())
    wins = int((diff > 1e-12).sum())
    ties = int((np.abs(diff) <= 1e-12).sum())

    # Exact Wilcoxon signed-rank (scipy)
    try:
        if np.all(np.abs(diff) < 1e-12):
            p_wilc = 1.0
        else:
            p_wilc = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        p_wilc = None

    # Exact two-sided sign-flip permutation p-value (exact for n <= 12)
    p_perm = None
    if 1 <= n <= 12:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).T.reshape(-1, n)
        pm = (signs * diff[None, :]).mean(axis=1)
        p_perm = float((np.abs(pm) >= abs(mean_d) - 1e-12).mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diff[idx].mean(axis=1)
    return {
        "n_proteins": n,
        "mean_adv_a_over_b": round(mean_d, 4),
        "wins_a_over_b": f"{wins}/{n}",
        "ties": ties,
        "p_wilcoxon_2sided": round(p_wilc, 4) if p_wilc is not None else None,
        "p_exact_perm_2sided": round(p_perm, 4) if p_perm is not None else None,
        "ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
    }


def agg_mode(mode: str, targets: list[str]):
    res = {"mode": mode, "targets_requested": targets}

    # --- Part 1: Alignment (including true published Maiorca-2024 IRP without Ridge) ---
    p1 = {t: json.loads((ROOT / f"pub_part1_align_{mode}_{t}.json").read_text()) for t in targets if (ROOT / f"pub_part1_align_{mode}_{t}.json").exists()}
    m24_p1 = {t: json.loads((ROOT / f"exp_maiorca2024_{mode}_{t}.json").read_text()) for t in targets if (ROOT / f"exp_maiorca2024_{mode}_{t}.json").exists()}
    res["part1_targets_done"] = list(p1.keys())
    if p1:
        methods = list(p1[next(iter(p1))]["full_1536"].keys())
        res["part1_scaling_avg"] = {}
        for nk in ("N128", "N256", "N512"):
            res["part1_scaling_avg"][nk] = {}
            for m in methods:
                res["part1_scaling_avg"][nk][m] = {
                    "r1_mean": round(float(np.mean([p1[t]["scaling_3draws"][nk]["agg"][m]["r1_mean"] for t in p1])), 2),
                    "fve_mean": round(float(np.mean([p1[t]["scaling_3draws"][nk]["agg"][m]["fve_mean"] for t in p1])), 4),
                    "dectan_mean": round(float(np.mean([p1[t]["scaling_3draws"][nk]["agg"][m]["dectan_mean"] for t in p1])), 4),
                    "exact_avg": round(float(np.mean([p1[t]["scaling_3draws"][nk]["agg"][m]["exact_mean"] for t in p1])), 2),
                    "fit_s_mean": round(float(np.mean([p1[t]["scaling_3draws"][nk]["agg"][m]["fit_s_mean"] for t in p1])), 3),
                }
            if len(m24_p1) == len(p1):
                n_str = nk[1:]
                for m in ("maiorca2024_irp_pinv_raw", "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch"):
                    res["part1_scaling_avg"][nk][m] = {
                        "r1_mean": round(float(np.mean([m24_p1[t]["part1"]["scaling"][n_str][m]["r1"] for t in p1])), 2),
                        "fve_mean": round(float(np.mean([m24_p1[t]["part1"]["scaling"][n_str][m]["fve"] for t in p1])), 4),
                        "cos_mean": round(float(np.mean([m24_p1[t]["part1"]["scaling"][n_str][m]["cos"] for t in p1])), 4),
                    }
        res["part1_full1536_avg"] = {}
        for m in methods:
            res["part1_full1536_avg"][m] = {
                "display_label": METHOD_DISPLAY_LABELS.get(m, m),
                "r1_mean": round(float(np.mean([p1[t]["full_1536"][m]["r1"] for t in p1])), 2),
                "fve_mean": round(float(np.mean([p1[t]["full_1536"][m]["fve"] for t in p1])), 4),
                "cos_mean": round(float(np.mean([p1[t]["full_1536"][m]["cos"] for t in p1])), 4),
                "dectan_mean": round(float(np.mean([p1[t]["full_1536"][m]["dec_tan_mean"] for t in p1])), 4),
                "exact_total": int(sum(p1[t]["full_1536"][m]["exact_n"] for t in p1)),
                "fit_s_mean": round(float(np.mean([p1[t]["full_1536"][m]["fit_s"] for t in p1])), 3),
                "e2e_s_mean": round(float(np.mean([p1[t]["full_1536"][m]["e2e_s"] for t in p1])), 3),
            }
        if len(m24_p1) == len(p1):
            for m in ("maiorca2024_irp_pinv_raw", "maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch"):
                res["part1_full1536_avg"][m] = {
                    "display_label": METHOD_DISPLAY_LABELS[m],
                    "r1_mean": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["r1"] for t in p1])), 2),
                    "fve_mean": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["fve"] for t in p1])), 4),
                    "cos_mean": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["cos"] for t in p1])), 4),
                    "dectan_mean": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["dec_tan_mean"] for t in p1])), 4),
                    "valid_pct": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["valid_pct"] for t in p1])), 2),
                    "exact_total": int(sum(m24_p1[t]["part1"]["full_1536"][m]["exact_n"] for t in p1)),
                    "fit_s_mean": round(float(np.mean([m24_p1[t]["part1"]["full_1536"][m]["fit_s"] for t in p1])), 3),
                }
        # Equal-compute 512-pass summary
        eq_keys = list(p1[next(iter(p1))]["equal_compute_512_passes"].keys())
        res["part1_equal_compute_512_passes"] = {
            ek: {
                "r1_mean": round(float(np.mean([p1[t]["equal_compute_512_passes"][ek]["r1"] for t in p1])), 2),
                "fve_mean": round(float(np.mean([p1[t]["equal_compute_512_passes"][ek]["fve"] for t in p1])), 4),
                "dectan_mean": round(float(np.mean([p1[t]["equal_compute_512_passes"][ek]["dec_tan_mean"] for t in p1])), 4),
                "exact_total": int(sum(p1[t]["equal_compute_512_passes"][ek]["exact_n"] for t in p1)),
            }
            for ek in eq_keys
        }
        # Paired tests on Part 1
        res["part1_paired_tests"] = {}
        if len(p1) >= 4:
            ts = list(p1.keys())
            for a, b in [("irp_nw_br_rbf", "plain_ridge"), ("irp_nw_br_rbf", "relrep_ridge"), ("irp_nw_blockridge", "plain_ridge"), ("irp_nw_blockridge", "zca_blockridge")]:
                for met in ("r1", "fve", "dec_tan_mean"):
                    res["part1_paired_tests"][f"N1536_{met}__{a}_vs_{b}"] = paired_tests(
                        [p1[t]["full_1536"][a][met] for t in ts],
                        [p1[t]["full_1536"][b][met] for t in ts],
                        higher_is_better=True,
                    )
            if len(m24_p1) == len(p1):
                for a in ("irp_nw_br_rbf", "irp_nw_blockridge", "relrep_ridge"):
                    for b in ("maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch"):
                        for met in ("r1", "fve", "dec_tan_mean"):
                            res["part1_paired_tests"][f"N1536_{met}__{a}_vs_{b}"] = paired_tests(
                                [p1[t]["full_1536"][a][met] for t in ts],
                                [m24_p1[t]["part1"]["full_1536"][b][met] for t in ts],
                                higher_is_better=True,
                            )

    # --- Part 2: Unfiltered 32-mol Generation ---
    p2 = {t: json.loads((ROOT / f"pub_part2_gen_{mode}_{t}.json").read_text()) for t in targets if (ROOT / f"pub_part2_gen_{mode}_{t}.json").exists()}
    res["part2_targets_done"] = list(p2.keys())
    if p2:
        arms2 = list(p2[next(iter(p2))]["unfiltered_32"].keys())
        res["part2_unfiltered32_avg"] = {}
        for arm in arms2:
            fields = [
                "drug_sized_rate", "oversized_gt45_rate", "uniqueness_rate", "in_anchors_rate",
                "pairwise_diversity", "pains_free_rate", "brenk_free_rate", "pains_brenk_free_rate",
                "vina_avg", "vina_best", "le_avg", "cnn_score_avg", "cnn_aff_avg",
                "qed_avg", "sa_avg", "tan_crystal_avg", "nn_tan_vae225k_avg", "fit_s",
            ]
            row = {}
            for fl in fields:
                vals = [p2[t]["unfiltered_32"][arm].get(fl) for t in p2 if p2[t]["unfiltered_32"][arm].get(fl) is not None]
                row[fl] = round(float(np.mean(vals)), 4) if vals else None
            res["part2_unfiltered32_avg"][arm] = row

    # --- Part 3: Real GPU Oracles (Boltz-2 + Protenix Base + 3D Geometry/Clash) ---
    p3 = {}
    for t in targets:
        f_main = ROOT / f"pub_part3_oracle_{mode}_{t}.json"
        if not f_main.exists():
            continue
        rows = json.loads(f_main.read_text())
        f_m24 = ROOT / f"boltz2_maiorca2024_{mode}_{t}.json"
        if f_m24.exists():
            rows = [r for r in rows if r.get("arm") not in ("maiorca2024_irp_pinv", "maiorca2024_irp_cosmatch")]
            rows.extend(json.loads(f_m24.read_text()))
        p3[t] = rows
    res["part3_targets_done"] = list(p3.keys())
    if p3:
        per_tgt = {}
        for t, rows in p3.items():
            per_tgt[t] = {}
            for arm in ALL_ARMS:
                sub = [r for r in rows if r["arm"] == arm and r.get("boltz_ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
                if not sub:
                    continue
                vn = [r["vina"] for r in sub if r.get("vina") is not None]
                cn = [r["cnn_score"] for r in sub if r.get("cnn_score") is not None]
                ca = [r["cnn_aff"] for r in sub if r.get("cnn_aff") is not None]
                px = [r["px_contact"] for r in sub if r.get("px_contact") is not None]
                g3 = [1.0 if r.get("geom_clash_pass") else 0.0 for r in sub if r.get("geom_checked")]
                per_tgt[t][arm] = {
                    "n": len(sub),
                    "ipsae_avg": round(float(np.mean([r["ipsae"] for r in sub])), 4),
                    "ipsae_best": round(float(np.max([r["ipsae"] for r in sub])), 4),
                    "iptm_avg": round(float(np.mean([r["iptm"] for r in sub if r.get("iptm") is not None])), 4),
                    "affv_avg": round(float(np.mean([r["aff_val"] for r in sub])), 4),
                    "affv_best": round(float(np.min([r["aff_val"] for r in sub])), 4),
                    "pbind_avg": round(float(np.mean([r["aff_prob"] for r in sub if r.get("aff_prob") is not None])), 4),
                    "vina_avg": round(float(np.mean(vn)), 3) if vn else None,
                    "cnn_score_avg": round(float(np.mean(cn)), 3) if cn else None,
                    "cnn_aff_avg": round(float(np.mean(ca)), 3) if ca else None,
                    "px_contact_avg": round(float(np.mean(px)), 4) if px else None,
                    "qed_avg": round(float(np.mean([r["qed"] for r in sub])), 3),
                    "sa_avg": round(float(np.mean([r["sa"] for r in sub])), 2),
                    "geom_3d_pass_rate": round(float(np.mean(g3)), 4) if g3 else None,
                }
        res["part3_per_protein"] = per_tgt

        def summarize_subset(sub_tgts):
            present = [t for t in sub_tgts if t in per_tgt]
            if not present:
                return {}
            out_s = {"n_targets": len(present), "targets": present, "arms": {}, "paired_tests": {}}
            for arm in ALL_ARMS:
                tp = [t for t in present if arm in per_tgt[t]]
                if not tp:
                    continue
                out_s["arms"][arm] = {
                    "display_label": METHOD_DISPLAY_LABELS.get(arm, arm),
                    "n_targets": len(tp),
                    "n_mols": int(sum(per_tgt[t][arm]["n"] for t in tp)),
                    "ipsae_avg": round(float(np.mean([per_tgt[t][arm]["ipsae_avg"] for t in tp])), 4),
                    "ipsae_best_avg": round(float(np.mean([per_tgt[t][arm]["ipsae_best"] for t in tp])), 4),
                    "affv_avg": round(float(np.mean([per_tgt[t][arm]["affv_avg"] for t in tp])), 4),
                    "affv_best_avg": round(float(np.mean([per_tgt[t][arm]["affv_best"] for t in tp])), 4),
                    "pbind_avg": round(float(np.mean([per_tgt[t][arm]["pbind_avg"] for t in tp])), 4),
                    "vina_avg": round(float(np.mean([per_tgt[t][arm]["vina_avg"] for t in tp if per_tgt[t][arm]["vina_avg"] is not None])), 3) if any(per_tgt[t][arm]["vina_avg"] is not None for t in tp) else None,
                    "cnn_score_avg": round(float(np.mean([per_tgt[t][arm]["cnn_score_avg"] for t in tp if per_tgt[t][arm]["cnn_score_avg"] is not None])), 3) if any(per_tgt[t][arm]["cnn_score_avg"] is not None for t in tp) else None,
                    "px_contact_avg": round(float(np.mean([per_tgt[t][arm]["px_contact_avg"] for t in tp if per_tgt[t][arm]["px_contact_avg"] is not None])), 4) if any(per_tgt[t][arm]["px_contact_avg"] is not None for t in tp) else None,
                    "qed_avg": round(float(np.mean([per_tgt[t][arm]["qed_avg"] for t in tp])), 3),
                    "sa_avg": round(float(np.mean([per_tgt[t][arm]["sa_avg"] for t in tp])), 2),
                    "geom_3d_pass_rate": round(float(np.mean([per_tgt[t][arm]["geom_3d_pass_rate"] for t in tp if per_tgt[t][arm]["geom_3d_pass_rate"] is not None])), 4) if any(per_tgt[t][arm]["geom_3d_pass_rate"] is not None for t in tp) else None,
                }
            # Paired statistical tests against crystal_ref, top5_best_anchors, plain_ridge, relrep_ridge, irp_nw_blockridge!
            key_pairs = [
                ("irp_nw_blockridge", "plain_ridge"),
                ("irp_nw_blockridge", "relrep_ridge"),
                ("irp_nw_blockridge", "maiorca2024_irp_pinv"),
                ("irp_nw_blockridge", "maiorca2024_irp_cosmatch"),
                ("irp_nw_blockridge", "zca_blockridge"),
                ("irp_nw_br_rbf", "plain_ridge"),
                ("irp_nw_br_rbf", "relrep_ridge"),
                ("irp_nw_br_rbf", "maiorca2024_irp_pinv"),
                ("irp_nw_br_rbf", "maiorca2024_irp_cosmatch"),
                ("relrep_ridge", "maiorca2024_irp_pinv"),
                ("relrep_ridge", "maiorca2024_irp_cosmatch"),
                ("raw_space_nw_br", "plain_ridge"),
                ("raw_space_nw_br", "irp_nw_blockridge"),
                ("irp_nw_blockridge", "top5_best_anchors"),
                ("irp_nw_br_rbf", "top5_best_anchors"),
                ("plain_ridge", "top5_best_anchors"),
                ("relrep_ridge", "top5_best_anchors"),
                ("irp_nw_blockridge", "crystal_ref"),
                ("irp_nw_br_rbf", "crystal_ref"),
                ("plain_ridge", "crystal_ref"),
                ("irp_nw_blockridge", "random_vae_prior"),
                ("irp_nw_blockridge", "shuffled_anchor_stitcher"),
            ]
            for metric, hi in [("ipsae_avg", True), ("affv_avg", False), ("affv_best", False), ("pbind_avg", True), ("vina_avg", False), ("cnn_score_avg", True), ("px_contact_avg", True)]:
                for a, b in key_pairs:
                    sh = [t for t in present if a in per_tgt[t] and b in per_tgt[t] and per_tgt[t][a].get(metric) is not None and per_tgt[t][b].get(metric) is not None]
                    if len(sh) >= 4:
                        out_s["paired_tests"][f"{metric}__{a}_vs_{b}"] = paired_tests(
                            [per_tgt[t][a][metric] for t in sh],
                            [per_tgt[t][b][metric] for t in sh],
                            higher_is_better=hi,
                        )
            return out_s

        res["part3_all_targets"] = summarize_subset(targets)
        if mode == "single":
            res["part3_well_folded_6"] = summarize_subset(WELL_FOLDED_6)
            res["part3_msa_empty_sensitive_2"] = summarize_subset(MSA_EMPTY_SENSITIVE_2)

    return res


def main():
    summary = {
        "method_display_labels": METHOD_DISPLAY_LABELS,
        "single_model_8p": agg_mode("single", ALL_8),
        "multi_model_4p": agg_mode("multi", MULTI_4),
    }
    out_p = ROOT / "pub_8protein_benchmark_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Saved {out_p} | single P1={len(summary['single_model_8p']['part1_targets_done'])}/8 "
        f"P2={len(summary['single_model_8p']['part2_targets_done'])}/8 "
        f"P3={len(summary['single_model_8p']['part3_targets_done'])}/8 | "
        f"multi P1={len(summary['multi_model_4p']['part1_targets_done'])}/4 "
        f"P2={len(summary['multi_model_4p']['part2_targets_done'])}/4 "
        f"P3={len(summary['multi_model_4p']['part3_targets_done'])}/4",
        flush=True,
    )


if __name__ == "__main__":
    main()
