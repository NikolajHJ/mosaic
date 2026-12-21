"""Master Thesis Synthesis v2 Compiler for experiments/rep-stitching.

Compiles EVERY verified experimental pillar under research/rep_stitching/results/ into ONE
reproducible, auditable summary JSON (`results/master_thesis_synthesis_v2.json`), covering:
  1. 5-Decoder Quantitative Two-Gate Phase Diagram
  2. Unified 9-Space Representational Geometry, 9x9 Linear CKA & 10-Property Probing Atlas
  3. Cross-Model Protenix Base <-> Boltz-2 Alignment & LOPO Virtual-Boltz-2 Subspace Denoiser
  4. 8/8 DBMol Zero-Shot LOPO Universal Bridge + K=1->2 Phase Transition + 4-Pair Universality Law + 8p Cycle-Consistency
  5. 6-Target Extreme Chemical OOD Extrapolation + Causal Whitening Decomp + 7x5 NW Sensitivity + Simultaneous Double-OOD
  6. 6/6 Strictly Zero-Boltz-2 Real Boltz-2 Benchmarks (Single6, NF4, LOPO N=64/N=16, TopVina64, Anchors, Maiorca-2024)
  7. 6/6 Matched-Budget Causal Transfer Test (From-Scratch N=16/N=64 vs Universal LOPO N=16/N=64)
  8. 6/6 Folding-Model vs Vina Causal Factorial Ablation + Inverse-Pullback Zero-Vina Manifold Steering
  9. 6/6 Fragment-to-Lead (MW<=325 -> 375..465 Da) Real-Boltz-2 OOD Extrapolation
 10. 4-Target Multi-Start Convergence & Disjoint-Anchor Stability
 11. Cross-Target Pocket Selectivity Matrices (4x4 Zero-BZ vs Closed-Loop + Full 6x6 Champion Selectivity)
 12. 6/6 Closed-Loop COATI Progression (R2 -> R3 -> R5 -> R5v2 Strain-Free -> R6 Log-Product)
 13. Phase 11A Apples-to-Apples High-Fidelity Held-Out Audit (Boltz-2 seed=42, rec=3, steps=50, --affinity_mw_correction + 3D PktJacc)
 14. Complete 120+ Lead 5-Seed Boltz-2 Verified Registry + Master MedChem / Lipinski / Murcko / Zero-Leakage / GNINA Audit
"""
import itertools, json, math, statistics
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]
MUL4 = ["brd4", "2p15", "3zme", "4zzn"]


def load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def load_rows(name):
    d = load_json(name)
    if d is None:
        return []
    if isinstance(d, dict):
        return d.get("rows", d.get("results", []))
    return d if isinstance(d, list) else []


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


def summarize_boltz_arm(rows, arm=None):
    sub = [
        r for r in rows
        if isinstance(r, dict)
        and (arm is None or r.get("arm") == arm or r.get("method") == arm)
        and r.get("aff_val") is not None
    ]
    if not sub:
        return None
    avs = [float(r["aff_val"]) for r in sub]
    ips = [float(r["ipsae"]) for r in sub if r.get("ipsae") is not None]
    pbs = [float(r.get("aff_prob", 0.0)) for r in sub]
    g3 = [1.0 if r.get("geom_clash_pass", True) else 0.0 for r in sub]
    return {
        "n": len(sub),
        "affv_mean": round(statistics.mean(avs), 3),
        "affv_best": round(min(avs), 3),
        "ipsae_mean": round(statistics.mean(ips), 3) if ips else None,
        "ipsae_best": round(max(ips), 3) if ips else None,
        "pbind_mean": round(statistics.mean(pbs), 3),
        "geom3d_pct": round(100.0 * statistics.mean(g3), 1),
    }


def summarize_6p(pattern, arm=None):
    per_t = {}
    for t in STD6:
        s = summarize_boltz_arm(load_rows(pattern.format(t=t)), arm=arm)
        if s is not None:
            per_t[t] = s
    if not per_t:
        return None
    avail = list(per_t.keys())
    return {
        "n_targets": len(avail),
        "mean_6p": {
            k: round(statistics.mean(per_t[t][k] for t in avail if per_t[t].get(k) is not None), 3)
            for k in ["affv_mean", "affv_best", "ipsae_mean", "ipsae_best", "pbind_mean", "geom3d_pct"]
        },
        "per_target": per_t,
    }


def main():
    syn = {"schema_version": "2.0", "targets_std6": STD6}

    # 1. Two-Gate 5-Decoder Phase Diagram
    tg = load_json("exp_two_gate_phase_diagram.json")
    if tg:
        syn["pillar1_two_gate_5decoders"] = {
            k: {
                "gate1": v["gate1_geometry"],
                "brd4_stitch": v["brd4_stitch_alignment"],
                "stitched_nf": v["brd4_stitched_decode_normfix"],
                "valid_s00_05_20_50": {s: v["gate2_noise_curve_128"][s]["valid_pct"] for s in ["0.00", "0.05", "0.20", "0.50"]},
            }
            for k, v in tg.get("decoders", {}).items()
        }

    # 2. 9-Space CKA & Linear Probing Atlas
    ck = load_json("exp_cross_space_geometry_cka_9spaces.json")
    if ck:
        syn["pillar2_nine_space_cka_atlas"] = {
            "spectral_geometry": ck["spectral_geometry"],
            "linear_cka_9x9": ck["linear_cka_9x9"],
            "linear_probe_r2": ck["linear_probe_r2"],
        }

    # 3. Cross-Model Protenix <-> Boltz-2 Alignment & LOPO Virtual-Boltz-2 Denoiser
    cm = load_json("exp_cross_model_px_bz_alignment.json")
    vb = load_json("exp_lopo_virtual_bz_denoiser_and_8p_zeroshot.json")
    syn["pillar3_cross_model_px_bz"] = {
        "px_bz_alignment_4p": cm.get("summary_4p") if cm else None,
        "lopo_virtual_bz_denoiser": vb.get("summary_4p_virtual_bz") if vb else None,
    }

    # 4. Universal Zero-Shot LOPO Bridge + K-scaling + Cross-Arch Law + Cycle Consistency
    syn["pillar4_universal_lopo_law"] = {
        "zeroshot_8p": vb.get("summary_8p_zeroshot") if vb else None,
        "k_proteins_scaling": (load_json("exp_universal_bridge_k_proteins_scaling.json") or {}).get("summary"),
        "cross_arch_4pair_law": (load_json("exp_universal_law_cross_arch_and_6p_lopo.json") or {}).get("univ_law"),
        "bidirectional_cycle_8p": (load_json("exp_bidirectional_cycle_consistency_8p.json") or {}).get("summary_8p"),
    }

    # 5. Extreme Chemical OOD + Causal Whitening Decomp + 7x5 NW Sensitivity + Simultaneous Double-OOD
    syn["pillar5_ood_and_nw_theory"] = {
        "chemical_ood_6p": (load_json("exp_chemical_ood_generalization_6p.json") or {}).get("summary_6p"),
        "whitening_causal_decomp_6p": (load_json("exp_ood_whitening_causal_decomp_6p.json") or {}).get("summary_6p"),
        "nw_sensitivity_7x5": load_json("exp_nw_hyperparam_sensitivity_6p.json"),
        "simultaneous_double_ood_6p": (load_json("exp_lopo_chemical_ood_6p.json") or {}).get("summary_6p"),
    }

    # 6. 6/6 Strictly Zero-Boltz-2 Real-Boltz-2 Master Table (incl. From-Scratch Causal Transfer & InvPullback)
    zbz_arms = {
        "COATI_Single_NW_NormFix": ("boltz2_nonvae_single6_{t}.json", "COATI_Single_NW_NormFix_NonVAE"),
        "COATI_Single_FlowMatching": ("boltz2_nonvae_single6_{t}.json", "COATI_Single_FlowMatching_NonVAE"),
        "LOPO_UnivPlusRes64_N64GP": ("boltz2_lopo_zeroshot_{t}.json", "LOPO_UnivPlusRes64_N64GP"),
        "LOPO_UnivRes64_TopVina64": ("boltz2_lopo_topvina64_{t}.json", "LOPO_UnivRes64_TopVina64"),
        "LOPO_UltraLow_N16_96xCheaper": ("boltz2_causal_factorial_{t}.json", "LOPO_UltraLow_N16_96xCheaper"),
        "FromScratch_N16_NoLOPO": ("boltz2_fromscratch_n16_n64_{t}.json", "FromScratch_N16_NoLOPO"),
        "FromScratch_N64_NoLOPO": ("boltz2_fromscratch_n16_n64_{t}.json", "FromScratch_N64_NoLOPO"),
        "Protenix_Joint_Stitched_Full": ("boltz2_causal_factorial_{t}.json", "Protenix_Joint_Stitched_Full"),
        "COATI_Direct_VinaOnly_NoFold": ("boltz2_causal_factorial_{t}.json", "COATI_Direct_VinaOnly_NoFold"),
        "Protenix_PureContact_ZeroVina": ("boltz2_causal_factorial_{t}.json", "Protenix_PureContact_ZeroVina"),
        "InvPullback_PX_PureContact_ZeroVina": ("boltz2_inv_pullback_zbz_{t}.json", "InvPullback_PX_PureContact_ZeroVina"),
        "InvPullback_PX_Joint": ("boltz2_inv_pullback_zbz_{t}.json", "InvPullback_PX_Joint"),
        "ZS_InvPB_ZeroVina_N64": ("boltz2_zs_invpb_0vina_{t}.json", "ZS_InvPB_ZeroVina_N64"),
        "Res64_InvPB_ZeroVina_N64": ("boltz2_zs_invpb_0vina_{t}.json", "Res64_InvPB_ZeroVina_N64"),
        "Top5_Best_Anchors_N1536": ("pub_part3_oracle_single_{t}.json", "top5_best_anchors"),
        "Maiorca2024_IRP_Pinv": ("boltz2_maiorca2024_single_{t}.json", "maiorca2024_irp_pinv"),
        "Crystal_Ref": ("pub_part3_oracle_single_{t}.json", "crystal_ref"),
    }
    zbz_tbl = {k: summarize_6p(pat, arm) for k, (pat, arm) in zbz_arms.items()}
    syn["pillar6_zero_boltz2_6p_real_boltz2"] = zbz_tbl

    # 7. Fragment-to-Lead OOD Real-Boltz-2 (5-Arm Causal Ablation: Phase 10V + Phase 12B)
    f2l_tbl = {
        a: summarize_6p("boltz2_f2l_ood_{t}.json", a)
        for a in ["F2L_PlainRidge_Raw", "F2L_StandardZCA_eta000", "F2L_PureNoiseNW_eta100_RBF"]
    }
    for a in ["F2L_PureNoiseNW_eta100_L2_LinearOnly", "F2L_PureNoiseNW_eta100_Unnorm_LinearOnly"]:
        f2l_tbl[a] = summarize_6p("boltz2_f2l_nwabl_{t}.json", a)
    syn["pillar7_f2l_ood_6p_real_boltz2"] = f2l_tbl
    syn["pillar7b_f2l_nw_extrap_ablation_cpu"] = load_json("exp_f2l_nw_extrap_ablation_cpu.json")

    # 8. Full 6x6 Champion Cross-Target Selectivity Matrix (Fast rec=0 s=25 AND High-Fidelity rec=3 s=50 mw_corr)
    sel6_rows = []
    for t in STD6:
        sel6_rows.extend(load_rows(f"boltz2_selectivity6x6_champions_{t}.json"))
    if len(sel6_rows) == 36:
        sel6 = {}
        for metric, hb in [("aff_val", False), ("ipsae", True), ("aff_prob", True)]:
            on_v = [r[metric] for r in sel6_rows if r["is_on_target"]]
            off_v = [r[metric] for r in sel6_rows if not r["is_on_target"]]
            mat = [[ [r for r in sel6_rows if r["designed_for"] == dt and r["eval_target"] == et][0][metric] for et in STD6] for dt in STD6]
            obs = sum(on_v)
            p720 = sum(
                1 for perm in itertools.permutations(range(6))
                if (sum(mat[i][perm[i]] for i in range(6)) >= obs - 1e-12 if hb else sum(mat[i][perm[i]] for i in range(6)) <= obs + 1e-12)
            ) / 720.0
            sel6[metric] = {
                "on_mean": round(statistics.mean(on_v), 3),
                "off_mean": round(statistics.mean(off_v), 3),
                "delta": round(statistics.mean(on_v) - statistics.mean(off_v), 3),
                "exact_720_perm_p": round(p720, 4),
            }
        syn["pillar8_selectivity_6x6_champions"] = sel6

    sel6_hf = load_rows("boltz2_phase11e_sel6x6_boltz42.json")
    if len(sel6_hf) == 36:
        s_hf = {}
        for metric, hb in [("b42_aff_val", False), ("b42_ipsae", True), ("b42_aff_prob", True), ("b42_pkt_jacc_exp_cryst", True)]:
            on_v = [r[metric] for r in sel6_hf if r.get("is_on_target") and r.get(metric) is not None]
            off_v = [r[metric] for r in sel6_hf if (not r.get("is_on_target")) and r.get(metric) is not None]
            if len(on_v) == 6 and len(off_v) == 30:
                mat = [[ [r for r in sel6_hf if r["designed_for"] == dt and r["target"] == et][0][metric] for et in STD6] for dt in STD6]
                obs = sum(on_v)
                p720 = sum(
                    1 for perm in itertools.permutations(range(6))
                    if (sum(mat[i][perm[i]] for i in range(6)) >= obs - 1e-12 if hb else sum(mat[i][perm[i]] for i in range(6)) <= obs + 1e-12)
                ) / 720.0
                s_hf[metric] = {
                    "on_mean": round(statistics.mean(on_v), 3),
                    "off_mean": round(statistics.mean(off_v), 3),
                    "delta": round(statistics.mean(on_v) - statistics.mean(off_v), 3),
                    "exact_720_perm_p": round(p720, 4),
                }
        syn["pillar8b_selectivity_6x6_high_fidelity_rec3_s50"] = s_hf

    sel6_px = load_json("exp_protenix_sel6x6_3rd_oracle.json")
    if sel6_px:
        syn["pillar8c_selectivity_6x6_protenix_3rd_oracle"] = sel6_px["summary"]

    # 9. Closed-Loop COATI Progression (R2, R3, R5v2 StrainFree, R6 LogProd, R6v2 CalibLP)
    syn["pillar9_closed_loop_coati_6p"] = {
        "COATI_R2_MedChemClean": summarize_6p("boltz2_coati_r2_medchem_{t}.json"),
        "COATI_R3_MedChemClean": summarize_6p("boltz2_coati_r3_medchem_{t}.json"),
        "COATI_R5v2_StrainFree": summarize_6p("boltz2_coati_r5v2_strainfree_{t}.json"),
        "COATI_R6_LogProd": summarize_6p("boltz2_coati_r6_logprod_{t}.json"),
        "COATI_R6v2_CalibLP": summarize_6p("boltz2_coati_r6v2_caliblp_{t}.json"),
    }

    # 10. Phase 11A Apples-to-Apples High-Fidelity Held-Out Audit (Boltz-2 seed=42, rec=3, steps=50, mw_corr + 3D PktJacc)
    h42 = load_rows("boltz2_heldout42_rec3_s50_mwcorr_6p.json")
    if h42:
        dn = [r for r in h42 if r.get("role") != "crystal_ref" and r.get("b42_ok")]
        syn["pillar10_heldout42_rec3_s50_mwcorr_6p"] = {
            "total_evaluated": len(h42),
            "denovo_3d_pass": f"{sum(1 for r in dn if r.get('b42_geom_pass'))}/{len(dn)} ({100.0*sum(1 for r in dn if r.get('b42_geom_pass'))/max(1,len(dn)):.1f}%)",
            "denovo_mean_pkt_jacc_b2_cryst": round(statistics.mean(r["b42_pkt_jacc_boltz_cryst"] for r in dn if r.get("b42_pkt_jacc_boltz_cryst") is not None), 3),
            "denovo_mean_pkt_jacc_exp_cryst": round(statistics.mean(r["b42_pkt_jacc_exp_cryst"] for r in dn if r.get("b42_pkt_jacc_exp_cryst") is not None), 3),
            "per_target": {
                t: [
                    {
                        "role": r["role"], "name": r["name"], "aff_val": r.get("b42_aff_val"),
                        "ipsae": r.get("b42_ipsae"), "iptm": r.get("b42_iptm"), "pbind": r.get("b42_aff_prob"),
                        "pkt_jacc_b2": r.get("b42_pkt_jacc_boltz_cryst"), "pkt_jacc_exp": r.get("b42_pkt_jacc_exp_cryst"),
                        "geom_pass": r.get("b42_geom_pass"), "max_bond_err_A": r.get("b42_max_bond_err_A"),
                    }
                    for r in h42 if r.get("target") == t
                ]
                for t in STD6
            },
        }

    # 11. Master 5-Seed Champions MedChem / Novelty / GNINA Audit
    ca = load_json("exp_master_champions_full_chem_audit.json")
    if ca:
        syn["pillar11_master_5seed_chem_audit"] = ca["summary"]

    # 12. Unified High-Fidelity (rec=3, steps=50, --affinity_mw_correction + 3D PktJacc) Zero-Boltz-2 6-Target Benchmark (26 Arms / 772 Complexes!)
    hf_zbz_files = [
        "boltz2_phase11g_hf_zbz_6arms_6p.json",
        "boltz2_phase11h_hf_zbz_4arms_ranks3to5_6p.json",
        "boltz2_phase11i_hf_zbz_lopo64_invpb_m24_6p.json",
        "boltz2_phase11j_hf_zbz_direct_and_randprior_6p.json",
        "boltz2_phase11k_hf_zbz_invpbjoint_nf4_6p.json",
        "boltz2_phase12c_hf_zbz_lopo64_lpcnn_6p.json",
        "boltz2_phase12d_hf_zbz_direct_coati_n64_lpcnn_6p.json",
        "boltz2_phase13b_hf_pub13arms_6p.json",
    ]
    by_arm_t, seen_hf = {}, set()
    for fn in hf_zbz_files:
        for r in load_rows(fn):
            if not r.get("b42_ok"):
                continue
            arm = r.get("arm", "?")
            t = str(r.get("target", "")).lower()
            key = (arm, t, r.get("smiles", ""))
            if key in seen_hf:
                continue
            seen_hf.add(key)
            by_arm_t.setdefault(arm, {}).setdefault(t, []).append(r)

    hf_zbz_summary = {}
    for arm, tmap in sorted(by_arm_t.items()):
        per_t = {}
        all_3d = []
        for t in STD6:
            rs = tmap.get(t, [])
            if not rs:
                continue
            avs = [float(r["b42_aff_val"]) for r in rs if r.get("b42_aff_val") is not None]
            ips = [float(r["b42_ipsae"]) for r in rs if r.get("b42_ipsae") is not None]
            pbs = [float(r["b42_aff_prob"]) for r in rs if r.get("b42_aff_prob") is not None]
            pjs = [float(r["b42_pkt_jacc_exp_cryst"]) for r in rs if r.get("b42_pkt_jacc_exp_cryst") is not None]
            g3s = [1.0 if r.get("b42_geom_pass") else 0.0 for r in rs if r.get("b42_geom_pass") is not None]
            mws = [float(r["mw"]) for r in rs if r.get("mw") is not None]
            qds = [float(r["qed"]) for r in rs if r.get("qed") is not None]
            sas = [float(r["sa"]) for r in rs if r.get("sa") is not None]
            all_3d.extend(g3s)
            per_t[t] = {
                "n": len(rs),
                "affv_mean": round(statistics.mean(avs), 3),
                "affv_best": round(min(avs), 3),
                "ipsae_mean": round(statistics.mean(ips), 3),
                "ipsae_best": round(max(ips), 3),
                "pbind_mean": round(statistics.mean(pbs), 3),
                "pkt_jacc_mean": round(statistics.mean(pjs), 3) if pjs else None,
                "geom3d_pct": round(100.0 * statistics.mean(g3s), 1),
                "mw_mean": round(statistics.mean(mws), 1) if mws else None,
                "qed_mean": round(statistics.mean(qds), 3) if qds else None,
                "sa_mean": round(statistics.mean(sas), 2) if sas else None,
            }
        avail = list(per_t.keys())
        if avail:
            hf_zbz_summary[arm] = {
                "n_total": sum(per_t[t]["n"] for t in avail),
                "n_targets": len(avail),
                "mean_6p": {
                    "affv_mean": round(statistics.mean(per_t[t]["affv_mean"] for t in avail), 3),
                    "affv_best": round(statistics.mean(per_t[t]["affv_best"] for t in avail), 3),
                    "ipsae_mean": round(statistics.mean(per_t[t]["ipsae_mean"] for t in avail), 3),
                    "ipsae_best": round(statistics.mean(per_t[t]["ipsae_best"] for t in avail), 3),
                    "pbind_mean": round(statistics.mean(per_t[t]["pbind_mean"] for t in avail), 3),
                    "pkt_jacc_mean": round(statistics.mean(per_t[t]["pkt_jacc_mean"] for t in avail if per_t[t]["pkt_jacc_mean"] is not None), 3),
                    "geom3d_pct": round(100.0 * statistics.mean(all_3d), 1) if all_3d else None,
                    "mw_mean": round(statistics.mean(per_t[t]["mw_mean"] for t in avail if per_t[t]["mw_mean"] is not None), 1),
                    "qed_mean": round(statistics.mean(per_t[t]["qed_mean"] for t in avail if per_t[t]["qed_mean"] is not None), 3),
                    "sa_mean": round(statistics.mean(per_t[t]["sa_mean"] for t in avail if per_t[t]["sa_mean"] is not None), 2),
                },
                "per_target": per_t,
            }
    syn["pillar12_high_fidelity_rec3_s50_zbz_6p_leaderboard"] = hf_zbz_summary

    # 12b. Phase 14A 4-Target Multi-Model (Protenix + Boltz-2) Published Bridges High-Fidelity Upgrade (246 complexes)
    m14a = load_rows("boltz2_phase14a_hf_multi_pub_4p.json")
    if m14a:
        m_by = {}
        for r in m14a:
            if r.get("b42_ok"):
                m_by.setdefault(r["arm"], {}).setdefault(str(r["target"]).lower(), []).append(r)
        m_sum = {}
        for arm, tmap in sorted(m_by.items()):
            am, ab, im, pj, g3 = [], [], [], [], []
            for t in MUL4:
                rs = tmap.get(t, [])
                if not rs: continue
                am.append(statistics.mean(r["b42_aff_val"] for r in rs))
                ab.append(min(r["b42_aff_val"] for r in rs))
                im.append(statistics.mean(r["b42_ipsae"] for r in rs))
                pj.append(statistics.mean(r["b42_pkt_jacc_exp_cryst"] for r in rs if r.get("b42_pkt_jacc_exp_cryst") is not None))
                g3.extend(1.0 if r.get("b42_geom_pass") else 0.0 for r in rs)
            m_sum[arm] = {
                "n": sum(len(tmap.get(t, [])) for t in MUL4),
                "affv_mean": round(statistics.mean(am), 3),
                "affv_best": round(statistics.mean(ab), 3),
                "ipsae_mean": round(statistics.mean(im), 3),
                "pkt_jacc_mean": round(statistics.mean(pj), 3),
                "geom3d_pct": round(100.0 * statistics.mean(g3), 1),
            }
        syn["pillar12b_high_fidelity_multi_model_pub_4p"] = m_sum

    # 13. 5-Seed High-Fidelity (rec=3, steps=50, mw_corr, seeds 42..46) Verified Flagships (Phase 11F + 12F + 14D = 42 Leads / 210 Runs!)
    hf5_all = []
    for fn in [
        "boltz2_phase11f_hf5seed_flagships_6p.json",
        "boltz2_phase12f_hf5seed_r6v2_caliblp_6p.json",
        "boltz2_phase14d_hf5seed_zbz_champions_6p.json",
    ]:
        for r in load_rows(fn):
            sdv = [v for v in (r.get("seeds") or {}).values() if v.get("ok")]
            if not sdv:
                continue
            avs = [v["aff_val"] for v in sdv if v.get("aff_val") is not None]
            ips = [v["ipsae"] for v in sdv if v.get("ipsae") is not None]
            pbs = [v["aff_prob"] for v in sdv if v.get("aff_prob") is not None]
            pjs = [v["pkt_jacc_exp"] for v in sdv if v.get("pkt_jacc_exp") is not None]
            g3 = sum(1 for v in sdv if v.get("geom_pass"))
            hf5_all.append({
                "source": fn,
                "target": r.get("target"),
                "role": r.get("role"),
                "name": r.get("name"),
                "arm": r.get("arm"),
                "n_seeds": len(sdv),
                "affv_mean": round(statistics.mean(avs), 3),
                "affv_sd": round(statistics.stdev(avs), 3) if len(avs) > 1 else 0.0,
                "ipsae_mean": round(statistics.mean(ips), 3) if ips else None,
                "ipsae_sd": round(statistics.stdev(ips), 3) if len(ips) > 1 else 0.0,
                "pbind_mean": round(statistics.mean(pbs), 3) if pbs else None,
                "pkt_jacc_exp_mean": round(statistics.mean(pjs), 3) if pjs else None,
                "geom3d_pass": f"{g3}/{len(sdv)}",
                "qed": r.get("qed"),
                "sa": r.get("sa"),
                "smiles": r.get("smiles"),
            })
    syn["pillar13_hf5seed_rec3_s50_flagships"] = hf5_all

    # 14. Phase 11D 4-Target Multi-Start 3D Pocket Convergence (High-Fidelity rec=3, s=50)
    ms11d = load_rows("boltz2_phase11d_msconv_3d_pktjacc_boltz42.json")
    if ms11d:
        by_st = {}
        for r in ms11d:
            if r.get("b42_ok"):
                by_st.setdefault(r.get("role", r.get("stage", "?")), []).append(r)
        syn["pillar14_msconv_3d_pocket_convergence_hf"] = {
            st: {
                "n": len(rs),
                "affv_mean": round(statistics.mean(r["b42_aff_val"] for r in rs if r.get("b42_aff_val") is not None), 3),
                "ipsae_mean": round(statistics.mean(r["b42_ipsae"] for r in rs if r.get("b42_ipsae") is not None), 3),
                "pkt_jacc_mean": round(statistics.mean(r["b42_pkt_jacc_exp_cryst"] for r in rs if r.get("b42_pkt_jacc_exp_cryst") is not None), 3),
                "geom3d_pct": round(100.0 * statistics.mean(1.0 if r.get("b42_geom_pass") else 0.0 for r in rs), 1),
            }
            for st, rs in sorted(by_st.items())
        }

    # 15. Phase 13C Independent 3rd-Oracle Structural Cross-Validation (Protenix Base v1.0.0, 126 complexes, 6 targets)
    px3 = load_json("exp_protenix_3rd_oracle_126mols_6p.json")
    if px3:
        syn["pillar15_independent_3rd_oracle_protenix_base_6p"] = {
            "summary": px3["summary"],
            "per_target_summary": {t: px3["per_target"][t]["summary"] for t in STD6 if t in px3.get("per_target", {})},
        }

    # 16. Phase 13A High-Fidelity MW-Corrected Fragment-to-Lead 5-Arm Causal Ablation (149 complexes, rec=3 s=50)
    f2l_hf = load_rows("boltz2_phase13a_hf_f2l_5arms_6p.json")
    if f2l_hf:
        f2l_by = {}
        for r in f2l_hf:
            if r.get("b42_ok"):
                f2l_by.setdefault(r["arm"], {}).setdefault(str(r["target"]).lower(), []).append(r)
        f2l_hf_sum = {}
        for arm, tmap in sorted(f2l_by.items()):
            am, ab, im, ib, pb, pj, g3, mw, qd = [], [], [], [], [], [], [], [], []
            for t in STD6:
                rs = tmap.get(t, [])
                if not rs: continue
                am.append(statistics.mean(r["b42_aff_val"] for r in rs))
                ab.append(min(r["b42_aff_val"] for r in rs))
                im.append(statistics.mean(r["b42_ipsae"] for r in rs))
                ib.append(max(r["b42_ipsae"] for r in rs))
                pb.append(statistics.mean(r["b42_aff_prob"] for r in rs))
                pj.append(statistics.mean(r["b42_pkt_jacc_exp_cryst"] for r in rs if r.get("b42_pkt_jacc_exp_cryst") is not None))
                g3.extend(1.0 if r.get("b42_geom_pass") else 0.0 for r in rs)
                mw.append(statistics.mean(r["mw"] for r in rs))
                qd.append(statistics.mean(r["qed"] for r in rs))
            f2l_hf_sum[arm] = {
                "n": sum(len(tmap.get(t, [])) for t in STD6),
                "affv_mean": round(statistics.mean(am), 3),
                "affv_best": round(statistics.mean(ab), 3),
                "ipsae_mean": round(statistics.mean(im), 3),
                "ipsae_best": round(statistics.mean(ib), 3),
                "pbind_mean": round(statistics.mean(pb), 3),
                "pkt_jacc_mean": round(statistics.mean(pj), 3),
                "geom3d_pct": round(100.0 * statistics.mean(g3), 1),
                "mw_mean": round(statistics.mean(mw), 1),
                "qed_mean": round(statistics.mean(qd), 3),
            }
        syn["pillar16_f2l_5arms_high_fidelity_mwcorr_6p"] = f2l_hf_sum

    # 17. Phase 14C Protenix Base v1.0.0 Cross-Validation across ALL 11 Core Zero-Boltz-2 HF Arms (326 complexes, 6 targets)
    px11 = load_json("exp_protenix_11arms_326mols_6p.json")
    if px11:
        syn["pillar17_protenix_11arms_zbz_crossval_6p"] = {
            "summary": {k: {m: v[m] for m in ("n_total", "px_mean_6p", "px_best_6p", "px_max_mean_6p")} for k, v in px11["summary"].items()},
            "paired_wilcoxon_6p": px11["paired_wilcoxon_6p"],
        }

    out_p = RES / "master_thesis_synthesis_v2.json"
    out_p.write_text(json.dumps(syn, indent=2) + "\n")
    print(f"SAVED {out_p} ({out_p.stat().st_size // 1024} KB)")
    for k, v in zbz_tbl.items():
        if v:
            m = v["mean_6p"]
            print(f"  ZBZ6 {k:36s}: nT={v['n_targets']} | AffV={m['affv_mean']:+.3f} ({m['affv_best']:+.3f}) | ipSAE={m['ipsae_mean']:.3f} | 3D={m['geom3d_pct']:5.1f}%")


if __name__ == "__main__":
    main()
