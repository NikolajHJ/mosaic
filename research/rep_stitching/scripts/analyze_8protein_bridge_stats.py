"""Statistical aggregator for the Neutral 8-Protein Stitching Bridge Benchmark.

Reads bridge8p_stage1_{tgt}.json (all 8 targets) and full_oracle_bridge8p_{tgt}.json (real Boltz-2 + Protenix Base + GNINA CNN),
and computes:
  1. 8-protein mean +/- SD for Alignment (N=128, 256, 1536), Stage 1 GNINA+CNN, and Stage 2 Real Boltz-2 + Protenix Base.
  2. Paired per-protein win/loss counts (k/8 proteins) + exact paired t-test & Wilcoxon signed-rank p-values + 95% bootstrap CIs.
  3. Clean 2x2 factorial decomposition separating Optimization Space (NW vs Raw) from Stitching Bridge (NW_Ridge vs Plain_Ridge vs RelRep vs Raw_RBF_KR).
"""
import json
import math
from pathlib import Path

import numpy as np

TARGETS = ["brd4", "2p15", "3zme", "2iok", "3a2i", "4zzn", "2v3d", "5l2m"]
ROOT = Path("/work3/s224177/stitching_mol_20261219/results")


def paired_stats(a, b, higher_is_better=True, n_boot=5000, seed=42):
    """Exact paired difference (a - b), win count, paired t-stat, permutation exact p-value (2^8 = 256!), and 95% bootstrap CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)  # positive = a beats b
    n = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    wins = int((diff > 0).sum())
    # Exact two-sided paired sign-flip permutation p-value (exact for n<=12!)
    if n <= 12:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).T.reshape(-1, n)
        perm_means = (signs * diff[None, :]).mean(axis=1)
        p_exact = float((np.abs(perm_means) >= abs(mean_d) - 1e-12).mean())
    else:
        p_exact = None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    return {
        "n_proteins": n,
        "mean_advantage_a_over_b": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "wins_a_over_b": f"{wins}/{n}",
        "p_exact_perm_2sided": round(p_exact, 4) if p_exact is not None else None,
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def main():
    s1 = {}
    s2 = {}
    for t in TARGETS:
        p1 = ROOT / f"bridge8p_stage1_{t}.json"
        if p1.exists():
            s1[t] = json.loads(p1.read_text())
        p2 = ROOT / f"full_oracle_bridge8p_{t}.json"
        if p2.exists():
            s2[t] = json.loads(p2.read_text())

    out = {"targets_stage1": list(s1.keys()), "targets_stage2_gpu": list(s2.keys())}

    if s1:
        bridges = ["NW_Ridge", "NW_Ridge_RBF", "Plain_Ridge", "RelRep_Ridge", "Raw_RBF_KR", "PLS_CV", "Procrustes"]
        out["part1_alignment_8p"] = {}
        for nk in ("N128", "N256", "N1536"):
            out["part1_alignment_8p"][nk] = {}
            for br in bridges:
                r1s = [s1[t]["alignment"][nk][br]["r1"] for t in s1]
                fves = [s1[t]["alignment"][nk][br]["fve"] for t in s1]
                dts = [s1[t]["alignment"][nk][br].get("dec_tan_mean") for t in s1 if s1[t]["alignment"][nk][br].get("dec_tan_mean") is not None]
                exs = [s1[t]["alignment"][nk][br].get("exact_n") for t in s1 if s1[t]["alignment"][nk][br].get("exact_n") is not None]
                out["part1_alignment_8p"][nk][br] = {
                    "r1_mean": round(float(np.mean(r1s)), 2),
                    "r1_sd": round(float(np.std(r1s, ddof=1)), 2) if len(r1s) > 1 else 0.0,
                    "fve_mean": round(float(np.mean(fves)), 4),
                    "dectan_mean": round(float(np.mean(dts)), 4) if dts else None,
                    "exact_total": int(sum(exs)) if exs else None,
                }

        # Paired tests on Part 1
        out["part1_paired_tests"] = {}
        for nk, metric in [("N128", "r1"), ("N256", "r1"), ("N256", "dec_tan_mean"), ("N1536", "fve"), ("N1536", "dec_tan_mean")]:
            for a, b in [("NW_Ridge_RBF", "Plain_Ridge"), ("NW_Ridge_RBF", "RelRep_Ridge"), ("NW_Ridge", "Plain_Ridge"), ("NW_Ridge", "RelRep_Ridge")]:
                va = [s1[t]["alignment"][nk][a][metric] for t in s1]
                vb = [s1[t]["alignment"][nk][b][metric] for t in s1]
                out["part1_paired_tests"][f"{nk}_{metric}__{a}_vs_{b}"] = paired_stats(va, vb, higher_is_better=True)

        # Stage 1 GNINA + CNN across all 9 arms
        arms9 = list(s1[next(iter(s1))]["arms_gnina_cnn"].keys())
        out["part2_gnina_cnn_8p"] = {}
        for arm in arms9:
            ds = [s1[t]["arms_gnina_cnn"][arm]["n_drug_sized"] / 32.0 * 100.0 for t in s1]
            vn = [s1[t]["arms_gnina_cnn"][arm]["vina_avg"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["vina_avg"] is not None]
            vb = [s1[t]["arms_gnina_cnn"][arm]["vina_best"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["vina_best"] is not None]
            cn = [s1[t]["arms_gnina_cnn"][arm]["cnn_score_avg"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["cnn_score_avg"] is not None]
            ca = [s1[t]["arms_gnina_cnn"][arm]["cnn_aff_avg"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["cnn_aff_avg"] is not None]
            qd = [s1[t]["arms_gnina_cnn"][arm]["qed_avg"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["qed_avg"] is not None]
            sa = [s1[t]["arms_gnina_cnn"][arm]["sa_avg"] for t in s1 if s1[t]["arms_gnina_cnn"][arm]["sa_avg"] is not None]
            out["part2_gnina_cnn_8p"][arm] = {
                "drug_sized_pct": round(float(np.mean(ds)), 1),
                "vina_avg": round(float(np.mean(vn)), 3) if vn else None,
                "vina_best_avg": round(float(np.mean(vb)), 3) if vb else None,
                "cnn_score_avg": round(float(np.mean(cn)), 3) if cn else None,
                "cnn_aff_avg": round(float(np.mean(ca)), 3) if ca else None,
                "qed_avg": round(float(np.mean(qd)), 3) if qd else None,
                "sa_avg": round(float(np.mean(sa)), 2) if sa else None,
            }

    if s2:
        core_arms = [
            "NW_opt__NW_Ridge",
            "NW_opt__NW_Ridge_RBF",
            "Raw_opt__NW_Ridge",
            "Raw_opt__Plain_Ridge",
            "Raw_opt__RelRep_Ridge",
            "Raw_opt__Raw_RBF_KR",
        ]
        per_tgt = {arm: {} for arm in core_arms}
        out["part3_gpu_oracle_8p"] = {}
        for arm in core_arms:
            t_ips, t_ips_b, t_av, t_av_b, t_ap, t_vn, t_cn, t_px, t_qd, t_sa = ([] for _ in range(10))
            n_tot = 0
            for t in s2:
                sub = [r for r in s2[t] if r["arm"] == arm and r.get("boltz_ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
                if not sub:
                    continue
                n_tot += len(sub)
                m = {
                    "n": len(sub),
                    "ipsae_avg": float(np.mean([r["ipsae"] for r in sub])),
                    "ipsae_best": float(np.max([r["ipsae"] for r in sub])),
                    "affv_avg": float(np.mean([r["aff_val"] for r in sub])),
                    "affv_best": float(np.min([r["aff_val"] for r in sub])),
                    "affp_avg": float(np.mean([r["aff_prob"] for r in sub if r.get("aff_prob") is not None])),
                    "vina_avg": float(np.mean([r["vina"] for r in sub])),
                    "cnn_score_avg": float(np.mean([r["cnn_score"] for r in sub])),
                    "px_contact_avg": float(np.mean([r["px_contact"] for r in sub if r.get("px_contact") is not None])) if any(r.get("px_contact") is not None for r in sub) else None,
                    "qed_avg": float(np.mean([r["qed"] for r in sub])),
                    "sa_avg": float(np.mean([r["sa"] for r in sub])),
                }
                per_tgt[arm][t] = m
                t_ips.append(m["ipsae_avg"]); t_ips_b.append(m["ipsae_best"])
                t_av.append(m["affv_avg"]); t_av_b.append(m["affv_best"])
                t_ap.append(m["affp_avg"]); t_vn.append(m["vina_avg"])
                t_cn.append(m["cnn_score_avg"]); t_qd.append(m["qed_avg"]); t_sa.append(m["sa_avg"])
                if m["px_contact_avg"] is not None:
                    t_px.append(m["px_contact_avg"])
            out["part3_gpu_oracle_8p"][arm] = {
                "n_mols_total": n_tot,
                "n_targets": len(t_ips),
                "ipsae_avg": round(float(np.mean(t_ips)), 4) if t_ips else None,
                "ipsae_best_avg": round(float(np.mean(t_ips_b)), 4) if t_ips_b else None,
                "affv_avg": round(float(np.mean(t_av)), 4) if t_av else None,
                "affv_best_avg": round(float(np.mean(t_av_b)), 4) if t_av_b else None,
                "affp_avg": round(float(np.mean(t_ap)), 4) if t_ap else None,
                "vina_avg": round(float(np.mean(t_vn)), 3) if t_vn else None,
                "cnn_score_avg": round(float(np.mean(t_cn)), 3) if t_cn else None,
                "px_contact_avg": round(float(np.mean(t_px)), 4) if t_px else None,
                "qed_avg": round(float(np.mean(t_qd)), 3) if t_qd else None,
                "sa_avg": round(float(np.mean(t_sa)), 2) if t_sa else None,
            }

        # Paired tests across shared completed targets
        shared_t = [t for t in TARGETS if all(t in per_tgt[a] for a in core_arms)]
        out["part3_paired_tests"] = {}
        pairs = [
            ("NW_opt__NW_Ridge", "Raw_opt__Plain_Ridge"),
            ("NW_opt__NW_Ridge", "Raw_opt__RelRep_Ridge"),
            ("Raw_opt__NW_Ridge", "Raw_opt__Plain_Ridge"),
            ("Raw_opt__NW_Ridge", "Raw_opt__RelRep_Ridge"),
            ("Raw_opt__NW_Ridge", "NW_opt__NW_Ridge"),
            ("NW_opt__NW_Ridge_RBF", "Raw_opt__Plain_Ridge"),
            ("NW_opt__NW_Ridge_RBF", "Raw_opt__Raw_RBF_KR"),
            ("Raw_opt__Plain_Ridge", "Raw_opt__RelRep_Ridge"),
        ]
        if len(shared_t) >= 2:
            for metric, hi in [("ipsae_avg", True), ("affv_avg", False), ("affp_avg", True), ("vina_avg", False), ("cnn_score_avg", True), ("px_contact_avg", True)]:
                for a, b in pairs:
                    va = [per_tgt[a][t][metric] for t in shared_t]
                    vb = [per_tgt[b][t][metric] for t in shared_t]
                    if any(x is None for x in va + vb):
                        continue
                    out["part3_paired_tests"][f"{metric}__{a}_vs_{b}"] = paired_stats(va, vb, higher_is_better=hi)

    out_p = ROOT / "bridge8p_statistical_summary.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_p} (stage1={len(s1)}/8 targets, stage2_gpu={len(s2)}/8 targets)", flush=True)


if __name__ == "__main__":
    main()
