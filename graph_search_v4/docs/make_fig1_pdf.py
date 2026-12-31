#!/usr/bin/env python3
"""Generate publication-grade 2-panel Figure 1 for the Clean-v5.3 3-page locked method brief.

Reads 100% of plotted values directly from graph_search_v4/results/phase29_clean_v5_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/bumblebee/Github_repos/DTU/Bachelor/mosaic-graph-search/graph_search_v4")
SUMMARY_PATH = ROOT / "results" / "phase29_clean_v5_summary.json"
OUT_DIR = ROOT / "docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    p29 = json.loads(SUMMARY_PATH.read_text())
    F = p29["frontier"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.58), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.21, wspace=0.16)

    def fmt2(v: float) -> str:
        s = f"{v:.2f}"
        return s[1:] if s.startswith("0.") else s

    # ------------------------------------------------------------------
    # Panel A: Simplification & Recovery Ladder (all 324 co-folds, n=8)
    # ------------------------------------------------------------------
    arms_a = [
        ("3af3_v417", "Legacy\nv4.17"),
        ("3af3_v5_N108", "v5.0\n(loose)"),
        ("3af3_v51_N108", "v5.1\n(QED^.5)"),
        ("3af3_v52_N108", "v5.2\n(0 ZINC)"),
        ("3af3_v53_N108", "Clean-v5.3\n(LOCKED)"),
    ]
    metrics_a = [
        ("cal_ch", "Unseen calChai (n=6)", "#1B4F72"),
        ("px", "Protenix (n=8)", "#2E86C1"),
        ("cnn", "Unseen CNN (n=8)", "#148F77"),
        ("qed", "QED (n=8)", "#D68910"),
    ]
    x_a = np.arange(len(arms_a))
    w = 0.195
    for idx, (mkey, mlab, col) in enumerate(metrics_a):
        vals = [F[ak]["means"][mkey] for ak, _ in arms_a]
        offset = (idx - 1.5) * w
        bars = ax1.bar(
            x_a + offset, vals, width=w * 0.90, color=col, label=mlab,
            edgecolor="white", linewidth=0.4, zorder=3
        )
        bars[-1].set_edgecolor("#111111")
        bars[-1].set_linewidth(0.85)
        for bi, b in enumerate(bars):
            if bi in (0, 3, 4):
                dy = 0.042 if (bi == 4 and idx == 3) else 0.014
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + dy,
                    fmt2(vals[bi]),
                    ha="center", va="bottom", fontsize=5.7,
                    fontweight="bold" if bi == 4 else "normal",
                    color="#111111" if bi == 4 else "#333333",
                )

    ax1.axvspan(3.55, 4.45, color="#EAF2F8", alpha=0.85, zorder=0)
    ax1.axhline(F["3af3_v417"]["means"]["cal_ch"], color="#1B4F72", ls="--", lw=0.65, alpha=0.55, zorder=1)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels([lab for _, lab in arms_a], fontsize=7.2)
    ax1.get_xticklabels()[-1].set_fontweight("bold")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Mean Score (higher is better)")
    ax1.set_title("A. Simplification & Recovery Ladder (324 Co-Folds)", fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="y", ls=":", lw=0.5, alpha=0.5, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False, handlelength=1.1, columnspacing=0.9)

    # ------------------------------------------------------------------
    # Panel B: Compute-Matched Oracle Frontier (~324-336 Co-Folds)
    # ------------------------------------------------------------------
    arms_b = [
        ("1af3_v5_N324", "1-AF3*\n(v5.0, 324f)"),
        ("2af3_N168", "2-AF3\n(Leg., 336f)"),
        ("3af3_v417", "v4.17\n(3-AF3, 324f)"),
        ("3af3_v53_N108", "Clean-v5.3\n(3-AF3, 324f)"),
    ]
    metrics_b = [
        ("cal_ch", "Unseen calChai (n=6)", "#1B4F72"),
        ("cnn", "Unseen CNN (n=8)", "#148F77"),
        ("qed", "QED (n=8)", "#D68910"),
        ("chai_pb", "Unseen Chai PB75 (n=8)", "#7D3C98"),
    ]
    x_b = np.arange(len(arms_b))
    w2 = 0.195
    for idx, (mkey, mlab, col) in enumerate(metrics_b):
        vals = [F[ak]["means"][mkey] for ak, _ in arms_b]
        offset = (idx - 1.5) * w2
        bars = ax2.bar(
            x_b + offset, vals, width=w2 * 0.90, color=col, label=mlab,
            edgecolor="white", linewidth=0.4, zorder=3
        )
        bars[-1].set_edgecolor("#111111")
        bars[-1].set_linewidth(0.85)
        for bi, b in enumerate(bars):
            dy = 0.044 if (bi == 3 and idx == 2) else 0.015
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + dy,
                fmt2(vals[bi]),
                ha="center", va="bottom", fontsize=5.8,
                fontweight="bold" if bi == 3 else "normal",
                color="#111111" if bi == 3 else "#333333",
            )

    c36_108 = [F["1af3_v5_N108"]["per_slot"][k] for k in ("36en_s0", "36en_s1")]
    c36_324 = [F["1af3_v5_N324"]["per_slot"][k] for k in ("36en_s0", "36en_s1")]
    bz_108 = sum(r["bz"] for r in c36_108) / 2
    bz_324 = sum(r["bz"] for r in c36_324) / 2
    cnn_108 = sum(r["cnn"] for r in c36_108) / 2
    cnn_324 = sum(r["cnn"] for r in c36_324) / 2
    bo_108 = sum(r["rmsd_bz_of3"] for r in c36_108) / 2
    bo_324 = sum(r["rmsd_bz_of3"] for r in c36_324) / 2

    ax2.axvspan(2.55, 3.45, color="#EAF2F8", alpha=0.85, zorder=0)
    ax2.text(
        -0.42, 0.905,
        f"1-AF3 36EN Goodhart (108→324f):\nBZ {bz_108:.3f}→{bz_324:.3f}, CNN {cnn_108:.3f}→{cnn_324:.3f}\nBZ↔OF3 {bo_108:.1f}→{bo_324:.1f} Å",
        fontsize=5.8, color="#922B21", fontweight="bold", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec="#C0392B", lw=0.6),
        zorder=5,
    )
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lab for _, lab in arms_b], fontsize=7.0)
    ax2.get_xticklabels()[-1].set_fontweight("bold")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_title("B. Compute-Matched Frontier (~324–336 Co-Folds)", fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", ls=":", lw=0.5, alpha=0.5, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False, handlelength=1.1, columnspacing=0.9)

    pdf_out = OUT_DIR / "fig1_clean_v53_evidence.pdf"
    png_out = OUT_DIR / "fig1_clean_v53_evidence.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=220, bbox_inches="tight")
    print(f"Saved: {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
