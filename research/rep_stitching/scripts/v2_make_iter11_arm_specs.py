#!/usr/bin/env python3
"""Generate standardized Iteration 11A-D arm specification JSONs for wide-anchor stitching."""
import argparse
import json
from pathlib import Path


def build_specs():
    # 11A: Anchor Scaling (256 -> 1k -> 3k -> 10k) x Dimensionality (PCA-225, PCA-1024, Full-Raw ~20.6k)
    arms_11a = [
        dict(arm_name="N256_PCA225_PlainRidge",        n_anchors=256,   dim_mode="pca225",   selector="rand", operator="PlainRidge",       anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N256_Full_PlainRidge",          n_anchors=256,   dim_mode="full_raw", selector="rand", operator="PlainRidge",       anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N256_Full_CovMatch_BW_wsrc",    n_anchors=256,   dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N1000_Full_CovMatch_BW_wsrc",   n_anchors=1000,  dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N3000_Full_CovMatch_BW_wsrc",   n_anchors=3000,  dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_PCA225_CovMatch_BW_wsrc",  n_anchors=10000, dim_mode="pca225",   selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_PCA1024_CovMatch_BW_wsrc", n_anchors=10000, dim_mode="pca1024",  selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_CovMatch_BW_wsrc",    n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
    ]

    # 11B: Converged irp_keyswap Operator Face-Off at N=10,000 Full-Raw (~20.6k dims, 50k unpaired Sigma_COATI)
    arms_11b = [
        dict(arm_name="N10k_Full_PlainRidge",          n_anchors=10000, dim_mode="full_raw", selector="rand", operator="PlainRidge",         anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_wsrc_tuned",          n_anchors=10000, dim_mode="full_raw", selector="rand", operator="wsrc_tuned",         anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_CovMatch_BW_Plain",   n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_Plain",  anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_CCA_Factor1",         n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CCA_Factor1",        anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_Fine_Alone",          n_anchors=10000, dim_mode="full_raw", selector="rand", operator="Fine_Alone",         anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_LIRP_LocalResidual",  n_anchors=10000, dim_mode="full_raw", selector="rand", operator="LIRP_LocalResidual", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_GREL_Mean_Bank",      n_anchors=10000, dim_mode="full_raw", selector="rand", operator="GREL_Mean",          anchor_mode="grel_bank",   step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="N10k_Full_GREL_PerScaffold",    n_anchors=10000, dim_mode="full_raw", selector="rand", operator="GREL_PerScaffold",   anchor_mode="grel_bank",   step_mode="unit_clipped", use_unpaired_sigma=True),
    ]

    # 11C: Direction C — Relaxing Delta-U Anchoring & Step-Size Caps on Upgraded 10k Full-Raw Bridges
    arms_11c = [
        dict(arm_name="DirC_CovMatch_DirectGlobal_Unit",   n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="direct_global", step_mode="unit_clipped",     use_unpaired_sigma=True),
        dict(arm_name="DirC_CovMatch_DirectGlobal_Native", n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="direct_global", step_mode="native_unclipped", use_unpaired_sigma=True),
        dict(arm_name="DirC_CCA1_DirectGlobal_Native",     n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CCA_Factor1",      anchor_mode="direct_global", step_mode="native_unclipped", use_unpaired_sigma=True),
        dict(arm_name="DirC_CovMatch_LocalDelta_MagPres",  n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta",   step_mode="mag_pres",         use_unpaired_sigma=True),
        dict(arm_name="DirC_CovMatch_LocalDelta_Native",   n_anchors=10000, dim_mode="full_raw", selector="rand", operator="CovMatch_BW_wsrc", anchor_mode="local_delta",   step_mode="native_unclipped", use_unpaired_sigma=True),
        dict(arm_name="DirC_FineAlone_LocalDelta_MagPres", n_anchors=10000, dim_mode="full_raw", selector="rand", operator="Fine_Alone",       anchor_mode="local_delta",   step_mode="mag_pres",         use_unpaired_sigma=True),
    ]

    # 11D: Direction D — Lightweight Anchor Selection (Random vs Angular Pruning 1-|cos| vs K-Means Medoids)
    arms_11d = [
        dict(arm_name="Sel_AbsCos_N256_Full_CovMatch",   n_anchors=256,  dim_mode="full_raw", selector="abscos",    operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="Sel_KMeans_N256_Full_CovMatch",   n_anchors=256,  dim_mode="full_raw", selector="kmeans256", operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="Sel_AbsCos_N1000_Full_CovMatch",  n_anchors=1000, dim_mode="full_raw", selector="abscos",    operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=True),
        dict(arm_name="NoUnpSig_N256_Full_CovMatch",     n_anchors=256,  dim_mode="full_raw", selector="rand",      operator="CovMatch_BW_wsrc", anchor_mode="local_delta", step_mode="unit_clipped", use_unpaired_sigma=False),
    ]
    return {
        "arms_11a_scaling_dim.json": arms_11a,
        "arms_11b_operators_10k.json": arms_11b,
        "arms_11c_global_step.json": arms_11c,
        "arms_11d_selection.json": arms_11d,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fn, spec in build_specs().items():
        (out / fn).write_text(json.dumps(spec, indent=2) + "\n")
        print(f"Wrote {out / fn} ({len(spec)} arms)")


if __name__ == "__main__":
    main()
