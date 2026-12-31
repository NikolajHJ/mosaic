#!/usr/bin/env python3
"""Generate 4 publication-grade 2-panel figures and synced LaTeX metric macros
for the Locked-Down 3-Page Gradient-Stitching Thesis Defense PDF (2026-12-31).

Writes strictly to `docs/figs_lockdown_3p/` so earlier 2-page PDFs (`docs/figs/`,
`docs/figs_1050/`) stay completely untouched. Reads live post-cliff-fix CPU audit
JSONs (`results/post_cliff_audit_7p/post_cliff_*.json`) and 7-protein cross-target
specificity JSON (`results/signal_anatomy_7p/cross_protein_7x7_and_3d.json`)
alongside verified 8-protein live 5-oracle results from `RESULTS.md`.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DOCS_DIR = Path(__file__).resolve().parent
POST_DIR = DOCS_DIR.parent / "results" / "post_cliff_audit_7p"
ANAT_DIR = DOCS_DIR.parent / "results" / "signal_anatomy_7p"
FIGS_DIR = DOCS_DIR / "figs_lockdown_3p"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

TARGETS_7 = ["21er", "9o0z", "2p15", "3zme", "4zzn", "9tht", "36en"]
TARGETS_8 = ["21er", "4zzn", "2p15", "3zme", "9o0z", "2iok", "9tht", "36en"]

# Colorblind-safe, high-contrast publication palette
C_TEAL   = "#0F766E"   # GS-1hZ (Core Trunk-Free 1-Hop)
C_NAVY   = "#1D4ED8"   # GS-1hZScr (+ Pairformer Screener) / Unseen3
C_CORAL  = "#DC2626"   # Eliminated / Pre-fix cliff / msSat / NNMLP / BZ Goodhart
C_AMBER  = "#D97706"   # Base_GP_Full / 3x Mining Falsification
C_PURPLE = "#7C3AED"   # XProt / NNMLP_fair
C_SLATE  = "#475569"   # Neutral / Reference
C_LIGHT  = "#94A3B8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.75,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_data() -> tuple[dict[str, dict], dict[str, dict], dict]:
    post = {t: json.load(open(POST_DIR / f"post_cliff_{t}.json")) for t in TARGETS_7}
    anat = {t: json.load(open(ANAT_DIR / f"anatomy_{t}.json")) for t in TARGETS_7}
    cp = json.load(open(ANAT_DIR / "cross_protein_7x7_and_3d.json"))
    return post, anat, cp


# Verified 8-protein cliff-fixed live results (multi-seed protein means, R=17, preOnly, RESULTS.md 2026-12-31)
# Entries: (GS-1hZ [1s], GS-1hZScr [1s], 1hZ msSat, Base_GP_Full [s=0 or 2s on 36en], seeds_label)
LIVE_8P = {
    "21er": (0.753, 0.667, 0.643, 0.619, "3s"),  # 1hZ: 0.851,0.693,0.714 | 1hZScr: 0.745,0.744,0.511 | msSat: 0.632,0.675,0.621
    "4zzn": (0.654, 0.728, 0.727, np.nan, "1s"), # s=0 cliff-fixed (GP running)
    "2p15": (0.526, 0.705, 0.625, 0.660, "2s"),  # valid n_pre=1498: 1hZ 0.548,0.504 | 1hZScr 0.644,0.766 | msSat 0.514,0.736
    "3zme": (0.539, 0.648, 0.491, 0.696, "2s"),  # 1hZ 0.549,0.529 | 1hZScr 0.710,0.585 | msSat 0.509,0.473 | GP s=0 0.696
    "9o0z": (0.649, 0.611, 0.566, 0.490, "3s"),  # 1hZ 0.628,0.666,0.652 | 1hZScr 0.571,0.650,0.613 | msSat 0.538,0.640,0.521
    "2iok": (0.574, np.nan, 0.557, np.nan, "1s"),# strictly held-out zero-trunk target
    "9tht": (0.466, 0.551, 0.429, 0.541, "3s"),  # 1hZ 0.578,0.443,0.376 | 1hZScr 2s 0.573,0.528 (s2 auditing) | msSat 0.596,0.330,0.361
    "36en": (0.414, 0.433, 0.478, 0.523, "3s"),  # 1hZ 0.513,0.443,0.286 | 1hZScr s0 0.433 | msSat 0.472,0.455,0.506 | GP 2s 0.581,0.464
}

# Matched paired 1hZScr vs 1hZ means (exact same seeds for both arms!) for Fig 2B diagnostic
PAIRED_SCR_VS_1HZ = {
    "2p15": (0.705, 0.526),  # s=0,1
    "4zzn": (0.728, 0.654),  # s=0
    "3zme": (0.648, 0.539),  # s=0,1
    "21er": (0.667, 0.753),  # s=0,1,2
    "9o0z": (0.611, 0.649),  # s=0,1,2
    "36en": (0.433, 0.513),  # s=0 paired (s1,s2 running)
    "9tht": (0.551, 0.511),  # s=0,1 paired (s2 auditing)
}


def make_fig1(post: dict[str, dict], anat: dict[str, dict], cp: dict) -> None:
    """Fig 1 (2 panels):
      A. Forward-vs-Adjoint Risk & COATI Cliff Collapse (B1) + Live 9O0Z 3-Seed Variance Stabilization
      B. 7x7 Identical-SMILES Cross-Protein 3D Pocket Specificity (Zero 2D Shortcut)
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 2.22), gridspec_kw={"width_ratios": [1.18, 1.02]}
    )

    # --- Panel A: Pre-Fix vs Post-Fix Cliff Energy across Decoders + 9O0Z Live SD ---
    cats = ["COATI\ng2_pre (7p)", "COATI\n5-Blk Mean", "CDDD\n(3p)", "LOL-BO\n(3p)"]
    pre_vals = [
        float(np.mean([post[t]["B1_coati_kappa_sweep"]["prefix_0"]["cliff_W_pct_blocks"][4] for t in TARGETS_7])),
        float(np.mean([post[t]["B1_coati_kappa_sweep"]["prefix_0"]["cliff_W_pct_mean"] for t in TARGETS_7])),
        float(np.mean([post[t]["B1_other_decoders_kappa"]["cddd"]["prefix_0"]["cliff_W_pct_mean"] for t in ("21er", "9tht", "36en")])),
        float(np.mean([post[t]["B1_other_decoders_kappa"]["lolbo"]["prefix_0"]["cliff_W_pct_mean"] for t in ("21er", "9tht", "36en")])),
    ]
    post_vals = [
        float(np.mean([post[t]["B1_coati_kappa_sweep"]["k001_ours"]["cliff_W_pct_blocks"][4] for t in TARGETS_7])),
        float(np.mean([post[t]["B1_coati_kappa_sweep"]["k001_ours"]["cliff_W_pct_mean"] for t in TARGETS_7])),
        float(np.mean([post[t]["B1_other_decoders_kappa"]["cddd"]["k001_ours"]["cliff_W_pct_mean"] for t in ("21er", "9tht", "36en")])),
        float(np.mean([post[t]["B1_other_decoders_kappa"]["lolbo"]["k001_ours"]["cliff_W_pct_mean"] for t in ("21er", "9tht", "36en")])),
    ]

    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, pre_vals, w, color=C_CORAL, alpha=0.88, label=r"Pre-fix ($\lambda_{\mathrm{floor}}=0$, $\kappa\approx 2{,}124$)", zorder=3)
    ax1.bar(x + w / 2, post_vals, w, color=C_TEAL, alpha=0.92, label=r"Locked ($\kappa \leq 101$, $\bar{\kappa}=30.9$)", zorder=3)

    for i, (v0, v1) in enumerate(zip(pre_vals, post_vals)):
        ax1.text(x[i] - w / 2, v0 + 1.8, f"{v0:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_CORAL)
        ax1.text(x[i] + w / 2, v1 + 1.8, f"{v1:.2f}%" if v1 < 5 else f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEAL)

    ax1.annotate("48× drop\n(0 forward ρ loss)", xy=(0.24, 9.0), xytext=(0.82, 62),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
                 fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center")

    # Compact inset text box: live 9O0Z 3-seed stabilization + CDDD/LOL-BO invariance
    ax1.text(
        0.98, 0.72,
        "Live 9O0Z (3 seeds):\n"
        "Pre-fix: 0.592 ± 0.133\n"
        "Locked: 0.649 ± 0.019\n"
        "(+0.057, 7× lower SD)\n"
        "CDDD/LOL-BO: bit-identical",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.2, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontweight="bold", fontsize=7.1)
    ax1.set_ylabel(r"Dead-Subspace Weight $\|W_{\mathrm{cliff}}\|_F^2$ (%)")
    ax1.set_ylim(0, 114)
    ax1.yaxis.grid(True, linestyle="--", zorder=0)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.1)
    ax1.set_title(r"A. Spectral Floor ($\kappa \leq 101$) Eliminates COATI Adjoint Cliff")

    # --- Panel B: 7x7 Cross-Protein Specificity Matrix ---
    pa = cp["part_a_cross_protein_7x7"]
    M = np.array([[pa["transfer_ipsae_spearman"][r][c] for c in TARGETS_7] for r in TARGETS_7])
    im = ax2.imshow(M, cmap="RdBu_r", vmin=-0.18, vmax=0.36, aspect="auto")
    for i in range(7):
        for j in range(7):
            v = M[i, j]
            txt_col = "white" if (v > 0.21 or v < -0.11) else "#0F172A"
            wt = "bold" if i == j else "normal"
            ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.1, color=txt_col, fontweight=wt)
        ax2.add_patch(mpatches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#0F172A", lw=1.15))

    t_upper = [t.upper() for t in TARGETS_7]
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(t_upper, rotation=30, ha="right", fontsize=6.9, fontweight="bold")
    ax2.set_yticks(range(7))
    ax2.set_yticklabels(t_upper, fontsize=6.9, fontweight="bold")
    ax2.set_xlabel("Evaluated Target (3D ipSAE; 95.4% ⊥ 2D desc.)", fontsize=7.4)
    ax2.set_ylabel("1-Hop Gradient Source", fontsize=7.4)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.4)
    ax2.set_title("B. 1-Hop 3D Pocket Specificity (+0.221 Diag vs +0.006 Off)")

    fig.tight_layout(w_pad=1.35)
    fig.savefig(FIGS_DIR / "fig1_cliff_and_specificity.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "fig1_cliff_and_specificity.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def make_fig2(post: dict[str, dict]) -> None:
    """Fig 2 (2 panels):
      A. Complete 8-Protein Cliff-Fixed Unseen-3D Benchmark (GS-1hZ, GS-1hZScr, msSat, GP)
      B. Theorem 3B Continuous Mechanistic Diagnostic: Δρ_OOF vs Live (GS-1hZScr − GS-1hZ)
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 2.20), gridspec_kw={"width_ratios": [1.34, 0.92]}
    )

    # --- Panel A: 8-Protein Unseen 3D Comparison ---
    x = np.arange(len(TARGETS_8)) * 1.12
    w = 0.23
    v_1hz = [LIVE_8P[t][0] for t in TARGETS_8]
    v_scr = [LIVE_8P[t][1] for t in TARGETS_8]
    v_ms  = [LIVE_8P[t][2] for t in TARGETS_8]
    v_gp  = [LIVE_8P[t][3] for t in TARGETS_8]

    ax1.bar(x - 1.5 * w, v_1hz, w, color=C_TEAL, label="GS-1hZ (Trunk-Free 1s)", zorder=3)
    ax1.bar(x - 0.5 * w, [v if not np.isnan(v) else 0 for v in v_scr], w, color=C_NAVY, label="GS-1hZScr (+PF Screen 1s)", zorder=3)
    ax1.bar(x + 0.5 * w, v_ms, w, color=C_CORAL, alpha=0.80, label="1hZ msSat (Dropped 24-step)", zorder=3)
    ax1.bar(x + 1.5 * w, [v if not np.isnan(v) else 0 for v in v_gp], w, color=C_AMBER, alpha=0.88, label="Base_GP_Full (200 folds*)", zorder=3)

    for i, t in enumerate(TARGETS_8):
        v1, vs, vm, vg = v_1hz[i], v_scr[i], v_ms[i], v_gp[i]
        # Label winning locked mode crisply above bar, secondary cleanly
        if not np.isnan(vs) and vs > v1 + 0.015:
            ax1.text(x[i] - 0.5 * w, vs + 0.014, f"{vs:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_NAVY)
            ax1.text(x[i] - 1.5 * w, v1 - 0.035, f"{v1:.2f}", ha="center", va="top", fontsize=4.6, fontweight="bold", color="white", zorder=6)
        else:
            ax1.text(x[i] - 1.5 * w, v1 + 0.014, f"{v1:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
            if not np.isnan(vs):
                ax1.text(x[i] - 0.5 * w, vs - 0.035, f"{vs:.2f}", ha="center", va="top", fontsize=4.6, fontweight="bold", color="white", zorder=6)
        if t == "2iok":
            ax1.text(x[i] - 0.5 * w, 0.03, "0-trunk", ha="center", va="bottom", fontsize=5.2, color=C_SLATE, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t.upper()}\n({LIVE_8P[t][4]})" for t in TARGETS_8], fontweight="bold", fontsize=6.9)
    ax1.set_ylabel("4-Cofolder Mean Global ipSAE")
    ax1.set_ylim(0.0, 0.96)
    ax1.yaxis.grid(True, linestyle="--", zorder=0)
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=6.1, handlelength=1.0, columnspacing=0.7)
    ax1.set_title("A. Complete 8-Protein Cliff-Fixed Benchmark (R=17; *GP s=0 except 36EN 2s)")

    # --- Panel B: Theorem 3B Diagnostic (Δρ_OOF vs Live 1hZScr − 1hZ) ---
    dx = np.array([post[t]["B3_signal_anatomy_post_fix"]["surr_rho_gap_2h_minus_1h"] for t in TARGETS_7])
    dy = np.array([PAIRED_SCR_VS_1HZ[t][0] - PAIRED_SCR_VS_1HZ[t][1] for t in TARGETS_7])

    r_val = float(np.corrcoef(dx, dy)[0, 1])
    rho_val = _spearman(dx, dy)

    ax2.axhline(0.0, color="#334155", lw=0.85, linestyle="--", zorder=1)
    ax2.axvspan(0.105, 0.148, color="#EFF6FF", alpha=0.85, zorder=0)
    ax2.text(0.1265, -0.115, "Deep steric\npockets\n(5/5 wins)", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color=C_NAVY)

    # Linear trend line
    m, b = np.polyfit(dx, dy, 1)
    xs_fit = np.linspace(0.048, 0.144, 50)
    ax2.plot(xs_fit, m * xs_fit + b, "-", color=C_SLATE, lw=1.2, alpha=0.75, zorder=2,
             label=f"Trend ($r={r_val:.2f},\\,\\rho={rho_val:.2f}$)")

    offsets = {
        "2p15": (-0.004, -0.025, "right"),
        "4zzn": (0.003, -0.020, "left"),
        "3zme": (-0.003, 0.014, "right"),
        "21er": (0.003, -0.012, "left"),
        "9o0z": (-0.004, -0.018, "right"),
        "9tht": (0.004, 0.012, "left"),
        "36en": (0.004, -0.012, "left"),
    }
    for i, t in enumerate(TARGETS_7):
        col = C_NAVY if dy[i] > 0.05 else (C_AMBER if t == "9tht" else C_TEAL)
        ax2.scatter([dx[i]], [dy[i]], s=48, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        ox, oy, ha = offsets[t]
        ax2.text(dx[i] + ox, dy[i] + oy, f"{t.upper()} ({dy[i]:+.2f})", fontsize=6.2,
                 fontweight="bold", color=col, ha=ha, va="center", zorder=5)

    ax2.set_xlabel(r"CPU Pre-Check $\Delta\rho_{\mathrm{OOF}} = \rho_{\mathrm{2hZ\text{-}trunk}} - \rho_{\mathrm{1hZ}}$")
    ax2.set_ylabel(r"Live 4M Gain (GS-1hZScr $-$ GS-1hZ)")
    ax2.set_xlim(0.045, 0.148)
    ax2.set_ylim(-0.13, 0.22)
    ax2.yaxis.grid(True, linestyle="--", zorder=0)
    ax2.legend(frameon=False, loc="upper left", fontsize=6.3)
    ax2.set_title("B. Theorem 3B Diagnostic: When PF Screen Helps")

    fig.tight_layout(w_pad=1.30)
    fig.savefig(FIGS_DIR / "fig2_8p_benchmark_and_diagnostic.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "fig2_8p_benchmark_and_diagnostic.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig3(post: dict[str, dict]) -> None:
    """Fig 3 (2 panels):
      A. Pre-Fix Saturation Band-Aid vs Post-Fix Trust-Region Collapse (B4, t=1..24, 7p)
      B. Closed-Form Ridge vs De-Handicapped NNMLP_fair (B5 OOF + Live 4-Protein 3D)
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 2.15), gridspec_kw={"width_ratios": [1.06, 1.12]}
    )

    # --- Panel A: B4 Trajectory Curve (t=1..24) ---
    t_keys = ["t1", "t2", "t4", "t8", "t16", "t24"]
    t_nums = [1, 2, 4, 8, 16, 24]
    pre_el = [float(np.mean([post[t]["B4_ms_curve_prefix"][k]["lift_elite"] for t in TARGETS_7])) for k in t_keys]
    pst_el = [float(np.mean([post[t]["B4_ms_curve_postfix"][k]["lift_elite"] for t in TARGETS_7])) for k in t_keys]
    pre_ac = [100.0 * float(np.mean([post[t]["B4_ms_curve_prefix"][k]["active_frac"] for t in TARGETS_7])) for k in t_keys]
    pst_ac = [100.0 * float(np.mean([post[t]["B4_ms_curve_postfix"][k]["active_frac"] for t in TARGETS_7])) for k in t_keys]
    pst_dr = [float(np.mean([post[t]["B4_ms_curve_postfix"][k]["dir_spearman"] for t in TARGETS_7])) for k in t_keys]

    ax1.plot(t_nums, pst_el, "-o", color=C_TEAL, lw=2.1, ms=4.8, label="Post-fix elite lift (6/7 drop)", zorder=4)
    ax1.plot(t_nums, pre_el, "--s", color=C_CORAL, lw=1.6, ms=4.0, alpha=0.85, label="Pre-fix elite lift (cliff)", zorder=3)
    ax1.axvspan(14.5, 24.8, color="#FEF2F2", alpha=0.85, zorder=0)
    ax1.text(19.8, 0.985, "67% of msSat\nproposals sit\nhere (t=16,24)", ha="center", va="center",
             fontsize=5.8, fontweight="bold", color=C_CORAL,
             bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FECACA", lw=0.6))

    ax1.annotate(f"t1={pst_el[0]:.2f}", xy=(1, pst_el[0]), xytext=(4.8, 1.215),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85), fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax1.annotate(f"t24={pst_el[-1]:.2f}", xy=(24, pst_el[-1]), xytext=(18.6, 1.135),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85), fontsize=6.0, fontweight="bold", color=C_TEAL)

    ax1.set_xticks(t_nums)
    ax1.set_xlabel("Inner Multi-Step Iteration $t$ (r_max = 0.50 z_rms)")
    ax1.set_ylabel("Elite Directional Lift (7p Mean)")
    ax1.set_ylim(0.84, 1.24)
    ax1.yaxis.grid(True, linestyle="--", zorder=0)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(C_NAVY)
    ax1r.plot(t_nums, pst_ac, ":^", color=C_NAVY, lw=1.6, ms=4.2, label="Post-fix active % (~100%)", zorder=3)
    ax1r.plot(t_nums, pre_ac, ":v", color=C_AMBER, lw=1.6, ms=4.2, label="Pre-fix active % (gate fires)", zorder=3)
    ax1r.set_ylabel("Sat-Gate Active Trajectories (%)", color=C_NAVY)
    ax1r.tick_params(axis="y", colors=C_NAVY)
    ax1r.set_ylim(45, 108)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=5.8, handlelength=1.1)
    ax1.set_title(r"A. Theorem 4: Post-Fix Sat-Gate Never Fires $\Rightarrow$ Trust-Region Drift")

    # --- Panel B: Left = B5 OOF (4p), Right = Live Cliff-Fixed 4-Protein 3D ---
    t_b5 = ["21er", "9o0z", "3zme", "9tht"]
    oof_orig = float(np.mean([post[t]["B5_nnmlp_fairness"]["NNMLP_orig_zscore_joint"]["dir_spearman"] for t in t_b5]))
    oof_fair = float(np.mean([post[t]["B5_nnmlp_fairness"]["NNMLP_fair_isoRMS_split_wd0.3"]["dir_spearman"] for t in t_b5]))
    oof_rd   = float(np.mean([post[t]["B5_nnmlp_fairness"]["RawDual_fix_ref"]["dir_spearman"] for t in t_b5]))
    sh_orig  = float(np.mean([post[t]["B5_nnmlp_fairness"]["NNMLP_orig_zscore_joint"]["shell_spearman"] for t in t_b5]))
    sh_fair  = float(np.mean([post[t]["B5_nnmlp_fairness"]["NNMLP_fair_isoRMS_split_wd0.3"]["shell_spearman"] for t in t_b5]))
    sh_rd    = float(np.mean([post[t]["B5_nnmlp_fairness"]["RawDual_fix_ref"]["shell_spearman"] for t in t_b5]))

    x_oof = np.array([0.0, 0.95])
    w3 = 0.25
    ax2.bar(x_oof - w3, [oof_rd, sh_rd], w3, color=C_TEAL, label="GS-1hZ Ridge (0.34s)", zorder=3)
    ax2.bar(x_oof,      [oof_fair, sh_fair], w3, color=C_PURPLE, label="NNMLP_fair (50.5s)", zorder=3)
    ax2.bar(x_oof + w3, [oof_orig, sh_orig], w3, color=C_CORAL, alpha=0.85, label="NNMLP_orig (34.1s)", zorder=3)
    for xi, (vr, vf, vo) in zip(x_oof, [(oof_rd, oof_fair, oof_orig), (sh_rd, sh_fair, sh_orig)]):
        ax2.text(xi - w3, vr + 0.015, f"{vr:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
        ax2.text(xi,      vf + 0.015, f"{vf:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_PURPLE)
        ax2.text(xi + w3, vo + 0.015, f"{vo:.2f}", ha="center", va="bottom", fontsize=5.6, color=C_CORAL)

    ax2.axvline(1.52, color="#CBD5E1", linestyle=":", lw=1.1)

    # Live 4-protein 3D comparison (cliff-fixed GS-1hZ s=0 vs NNMLP s=0)
    live_tgts = ["21ER", "9O0Z", "9THT", "36EN"]
    x_lv = np.array([2.10, 2.95, 3.80, 4.65])
    v_rd_lv  = [0.851, 0.628, 0.578, 0.513]  # cliff-fixed 1hZ 1s s=0
    v_mlp_lv = [0.706, 0.606, 0.495, 0.436]  # HPC/DSE NNMLP 1s s=0 (21ER HPC 0.706 / DSE 0.839 vs 0.893)
    w2 = 0.30
    ax2.bar(x_lv - w2 / 2, v_rd_lv, w2, color=C_TEAL, zorder=3)
    ax2.bar(x_lv + w2 / 2, v_mlp_lv, w2, color=C_CORAL, alpha=0.85, zorder=3)
    for xi, (vr, vm) in zip(x_lv, zip(v_rd_lv, v_mlp_lv)):
        ax2.text(xi - w2 / 2, vr + 0.015, f"{vr:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
        ax2.text(xi + w2 / 2, vm - 0.035, f"{vm:.2f}", ha="center", va="top", fontsize=5.1, fontweight="bold", color="white", zorder=6)

    ax2.text(0.47, 0.93, "4p OOF (150× faster)", ha="center", va="center", fontsize=6.1, fontweight="bold",
             color="#1E293B", bbox=dict(boxstyle="round,pad=0.16", facecolor="#F1F5F9", edgecolor="none"))
    ax2.text(3.38, 0.93, "Live Unseen-3D 4M (4/4 Wins)", ha="center", va="center", fontsize=6.1, fontweight="bold",
             color="#1E293B", bbox=dict(boxstyle="round,pad=0.16", facecolor="#F1F5F9", edgecolor="none"))

    ax2.set_xticks(list(x_oof) + list(x_lv))
    ax2.set_xticklabels(["Dir.\nρ", "Shell\nρ"] + live_tgts, fontweight="bold", fontsize=6.8)
    ax2.set_ylabel("Alignment ρ  |  Live 4M ipSAE")
    ax2.set_ylim(0.0, 1.07)
    ax2.yaxis.grid(True, linestyle="--", zorder=0)
    ax2.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=5.8, handlelength=1.0, columnspacing=0.6)
    ax2.set_title("B. Theorem 5: Ridge Beats De-Handicapped MLP (OOF & Live 4/4)")

    fig.tight_layout(w_pad=1.35)
    fig.savefig(FIGS_DIR / "fig3_multistep_and_nnmlp.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "fig3_multistep_and_nnmlp.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    """Fig 4 (2 panels):
      A. Inverted-U K_screen Goodhart Curve (K=10, 20, 40, 80) — 3-Curve Full Sweep
      B. Generalization (3 Decoders, Unseen Objectives, XProt) & Double Falsification of 3x Mining
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 2.18), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    # --- Panel A: Inverted-U K_screen Curve (exact 3-curve means: 9O0Z s1, 9O0Z s0, 9THT s0) ---
    ks = [0, 1, 2, 3]
    k_lbls = ["K=10\n(0× screen)", "K=20\n(2×)", "K=40\n(Locked 4×)", "K=80\n(8× Goodhart)"]
    # Exact values from RESULTS.md:
    # 9O0Z s1: K10 BZ=0.552 4M=0.369 U3=0.308 Cent=1.62 MMFF=23.1 | K20 BZ=0.773 4M=0.704 U3=0.681 Cent=6.48 MMFF=20.8 | K40 BZ=0.702 4M=0.666 U3=0.653 Cent=2.82 MMFF=13.3 | K80 BZ=0.695 4M=0.597 U3=0.564 Cent=5.82 MMFF=22.7
    # 9O0Z s0: K10 BZ=0.595 4M=0.591 U3=0.589 Cent=4.28 MMFF=32.4 | K20 BZ=0.637 4M=0.578 U3=0.558 Cent=2.39 MMFF=26.9 | K40 BZ=0.641 4M=0.628 U3=0.624 Cent=4.78 MMFF=25.3 | K80 BZ=0.787 4M=0.648 U3=0.602 Cent=6.48 MMFF=34.8
    # 9THT s0: K10 BZ=0.448 4M=0.515 U3=0.537 Cent=5.23 MMFF=29.3 | K20 BZ=0.557 4M=0.576 U3=0.583 Cent=1.30 MMFF=29.5 | K40 BZ=0.550 4M=0.578 U3=0.587 Cent=1.02 MMFF=29.9 | K80 BZ=0.615 4M=0.581 U3=0.570 Cent=5.33 MMFF=36.7
    bz_k   = [np.mean([0.552, 0.595, 0.448]), np.mean([0.773, 0.637, 0.557]), np.mean([0.702, 0.641, 0.550]), np.mean([0.695, 0.787, 0.615])]
    u3_k   = [np.mean([0.308, 0.589, 0.537]), np.mean([0.681, 0.558, 0.583]), np.mean([0.653, 0.624, 0.587]), np.mean([0.564, 0.602, 0.570])]
    cent_k = [np.mean([1.62, 4.28, 5.23]),    np.mean([6.48, 2.39, 1.30]),    np.mean([2.82, 4.78, 1.02]),    np.mean([5.82, 6.48, 5.33])]
    mmff_k = [np.mean([23.1, 32.4, 29.3]),    np.mean([20.8, 26.9, 29.5]),    np.mean([13.3, 25.3, 29.9]),    np.mean([22.7, 34.8, 36.7])]

    ax1.axvspan(1.72, 2.28, color="#F0FDFA", alpha=0.95, zorder=0)
    ax1.plot(ks, u3_k, "-o", color=C_NAVY, lw=2.3, ms=5.5, label="Unseen 3-Cofolder Mean", zorder=5)
    ax1.plot(ks, bz_k, "--s", color=C_CORAL, lw=1.8, ms=4.5, label="Boltz-2 3s (In-Loop Oracle)", zorder=4)

    for i, (vu, vb) in enumerate(zip(u3_k, bz_k)):
        ax1.text(ks[i], vu - 0.030, f"{vu:.3f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_NAVY)
        y_off_b = 0.024 if i == 0 else 0.016
        ax1.text(ks[i], vb + y_off_b, f"{vb:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_CORAL)

    ax1.annotate("Goodhart:\nBZ +0.068,\nUnseen −0.042!", xy=(3, u3_k[3]), xytext=(2.48, 0.43),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95),
                 fontsize=5.9, fontweight="bold", color=C_CORAL, ha="center")

    ax1.text(
        0.02, 0.05,
        "8 paired runs (4p): K=40 (0.662) > K=20 (0.625) on 6/8 & 4/4p\n"
        f"MMFF strain: K40={mmff_k[2]:.1f} vs K80={mmff_k[3]:.1f} kcal/mol",
        transform=ax1.transAxes, va="bottom", fontsize=5.8, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    ax1.set_xticks(ks)
    ax1.set_xticklabels(k_lbls, fontweight="bold", fontsize=6.8)
    ax1.set_ylabel("Mean Global ipSAE")
    ax1.set_ylim(0.32, 0.80)
    ax1.yaxis.grid(True, linestyle="--", zorder=0)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(C_AMBER)
    ax1r.plot(ks, cent_k, ":^", color=C_AMBER, lw=1.7, ms=4.5, label="Pose Spread CentA (Å)", zorder=3)
    ax1r.set_ylabel("Pose Spread CentA (Å)", color=C_AMBER)
    ax1r.tick_params(axis="y", colors=C_AMBER)
    ax1r.set_ylim(0.0, 8.2)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=5.8, handlelength=1.1)
    ax1.set_title("A. Theorem 6B: Inverted-U K_screen Goodhart Curve")

    # --- Panel B: Amortization, Decoders, & Double Falsification of 3x Mining ---
    # 3 crisp zones: Decoders (21ER) | Zero-Refit Unseen Obj & XProt | 3x Mining Falsification
    lbls = [
        "COATI\n21ER", "CDDD\n21ER", "LOL-BO\n21ER",
        "21ER\nIntf*", "9THT\nAff*", "21ER\nXProt",
        "36EN\n(2s)", "9THT\n(s0)"
    ]
    x_pos = np.array([0.0, 0.78, 1.56,  2.65, 3.43, 4.21,  5.30, 6.08])
    v_main = [0.753, 0.856, 0.626,  0.700, 0.496, 0.836,  0.478, 0.578]
    v_ref  = [0.619, 0.619, 0.619,  0.598, 0.439, 0.698,  0.448, 0.536]
    cols_m = [C_TEAL, C_TEAL, C_TEAL,  C_TEAL, C_TEAL, C_PURPLE,  C_TEAL, C_TEAL]
    cols_r = [C_AMBER, C_AMBER, C_AMBER,  C_AMBER, C_CORAL, C_SLATE,  C_CORAL, C_CORAL]

    wb = 0.30
    ax2.bar(x_pos - wb / 2, v_main, wb, color=cols_m, zorder=3)
    ax2.bar(x_pos + wb / 2, v_ref,  wb, color=cols_r, alpha=0.82, zorder=3)

    for xi, (vm, vr, cm) in zip(x_pos, zip(v_main, v_ref, cols_m)):
        ax2.text(xi - wb / 2, vm + 0.015, f"{vm:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=cm)
        ax2.text(xi + wb / 2, vr - 0.035, f"{vr:.2f}", ha="center", va="top", fontsize=5.0, fontweight="bold", color="white", zorder=6)

    ax2.axvline(2.10, color="#CBD5E1", linestyle=":", lw=1.1)
    ax2.axvline(4.75, color="#CBD5E1", linestyle=":", lw=1.1)

    ax2.text(0.78, 1.03, "3 Decoders (vs GP)", ha="center", va="center", fontsize=5.9, fontweight="bold",
             color="#1E293B", bbox=dict(boxstyle="round,pad=0.15", facecolor="#F1F5F9", edgecolor="none"))
    ax2.text(3.43, 1.03, "Amortized (*0-Refit & XProt)", ha="center", va="center", fontsize=5.9, fontweight="bold",
             color="#1E293B", bbox=dict(boxstyle="round,pad=0.15", facecolor="#F1F5F9", edgecolor="none"))
    ax2.text(5.69, 1.03, "3× Mining Falsified", ha="center", va="center", fontsize=5.9, fontweight="bold",
             color=C_CORAL, bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEF2F2", edgecolor="none"))

    # Custom compact legend patches
    handles = [
        mpatches.Patch(color=C_TEAL, label="GS-1hZ (Unfilt.)"),
        mpatches.Patch(color=C_PURPLE, label="XProt N_T=200"),
        mpatches.Patch(color=C_AMBER, label="GP_Full"),
        mpatches.Patch(color=C_SLATE, label="TgtOnly N=200"),
        mpatches.Patch(color=C_CORAL, label="msSat / 3× InPkt"),
    ]
    ax2.legend(handles=handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16),
               fontsize=5.6, handlelength=0.9, columnspacing=0.55)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(lbls, fontweight="bold", fontsize=6.4)
    ax2.set_ylabel("4-Cofolder Mean Global ipSAE")
    ax2.set_ylim(0.0, 1.13)
    ax2.yaxis.grid(True, linestyle="--", zorder=0)
    ax2.set_title("B. Generalization, Amortization & Bimodal Mining Falsification", pad=20)

    fig.tight_layout(w_pad=1.30)
    fig.savefig(FIGS_DIR / "fig4_kscreen_and_generalization.pdf", bbox_inches="tight")
    fig.savefig(FIGS_DIR / "fig4_kscreen_and_generalization.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    post, anat, cp = load_data()
    make_fig1(post, anat, cp)
    make_fig2(post)
    make_fig3(post)
    make_fig4()
    print(f"Generated 4 locked-down 3-page figures in {FIGS_DIR}")


if __name__ == "__main__":
    main()
