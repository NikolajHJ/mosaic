# Gradient Stitching (GP-Free Method 2) – Results & Scripts

Branch: `gradient-stitching` (branched from `experiments/rep-stitching`).

## Overview

Pure GP-free two-hop gradient stitching across Boltz-2 diffusion:
`COATI Z <-> Boltz-2 trunk (L21/L42/L63) <-> Boltz-2 post-diffusion readout inputs -> frozen nonlinear Boltz-2 confidence & affinity heads`.

- **Hop 1 (`2hRev` / `raw2h`):** Maps 50k-whitened COATI representations (`Y_space`) to Boltz-2 trunk representations using exact per-target / per-view LOO ridge regression, pulling readout gradients back along the COATI manifold via `b_grad_to_raw_dz`.
- **Hop 2 (`SplitMRCCA` / `MRCCA` / `RawDual`):** Linearly bridges Boltz-2 trunk features across diffusion into post-diffusion readout inputs (`z_conf_pl`, `z_conf_lp`, `s_conf_lig`, `g1_pre`, `g2_pre`), trained once on precomputed post-diffusion anchor banks (`preOnly`, zero online refitting).
- **Curved multi-step ascent (`ms`):** Runs 24 cheap CPU gradient steps inside a trust-region ball through the linear Hop 2 bridge and Boltz-2's frozen nonlinear readout heads (zero extra diffusion calls), then pulls checkpoints back to COATI for candidate decoding.

## Key Pipeline Audit Fixes (2026-12-28)

1. **Consistent `apply_fresh=False` across Hop 2 fit, screening, and pullback (`C1`/`H2`):** Eliminated `apply_fresh=False` vs `apply_fresh=True` coordinate mixing that caused up to `4.47x` tail-PC amplification, degraded `MultiRidgeCCA` at high `cap_x`, and poisoned `online+pre` on `affinity`.
2. **Split confidence and affinity `MultiRidgeCCA` (`SplitMRCCA`, `C2`):** Fits separate `MultiRidgeCCA` bridges for the 3 confidence blocks (`4,992` D) and 2 affinity blocks (`256` D) so high-SNR affinity blocks do not hijack regularization away from confidence blocks.
3. **Zero-PCA `raw2h` centering & natural-gradient Hop 1 (`C3`/`H1`):** Centered raw trunk views, used training centered `x_std_rms` in `multistep_readout_ascent`, and upgraded Hop 1 to 50k-whitened `Y_space` with per-view LOO noise gating.
4. **DSE NAS lock fix (`collect_post_anchors.py`):** Replaced NAS `st_mtime` staleness checks (affected by the DSE NAS clock offset) with wall-clock `claimed_at_epoch` inside lock JSON plus disjoint `--cid-mod`/`--cid-rem` worker partitions.

## Verified Unseen-3D Results (Initial Single-Seed Signals; Multi-Seed & Multi-Protein In Flight)

All numbers below are audited across independent 3D co-folders (`Boltz-2 3-seed + MSA`, unseen `Protenix-Base + MSA`, unseen `Chai-1 + MSA`, unseen `OpenFold3 + MSA`, `Pose/PB75/MMFF94`, and `GNINA` where run on HPC).

### 1. `21ER` Clean Bug-Fixed Head-to-Head (`balanced`, `R=8`, `s=0`, `1,498` pre-anchors, frozen `preOnly`)
Folder: `results/results_m2_21er_clean_raw_vs_splitmrcca_pre1500/`

| Arm | BZ3s (AP / AV) | PX | Chai (pkt) | OF3 | 4M Mean | CentA | PB75 | MMFF | Gen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` | **0.837** (0.688 / -1.08) | 0.749 | **0.903** (0.814) | 0.642 | **0.783** | **0.53 A** | **100%** | **26.7** | 5/5 |
| `M2_raw2h_RawDual_ms_small_preOnly` | 0.810 (0.463 / -0.89) | **0.786** | 0.828 (0.730) | 0.575 | 0.750 | 0.64 A | 80% | 28.7 | 4/5 |
| `M2_raw2h_RawDual_1s_small_preOnly` | 0.807 (0.577 / -0.92) | 0.694 | 0.779 (0.680) | **0.662** | 0.736 | 1.28 A | 80% | 34.1 | 4/5 |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly` | 0.719 (0.746 / -1.06) | 0.655 | 0.700 (0.555) | 0.403 | 0.619 | 0.77 A | 80% | 28.0 | 5/5 |

### 2. `21ER` `R = 17` vs `atR8` Horizon Scaling (`balanced`, `s=0`, `1,498` pre-anchors, bug-fixed `MRCCA`, frozen `preOnly`)
Folder: `results/results_m2lab_m2_21er_r17_pre1500/`

| Arm | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Raw Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_2hRev_MRCCA_1s_small_preOnly` (`R=17`) | **0.854** (0.804 / -1.35) | 0.845 | **0.929** | **0.720** | **0.837** | 0.47 A | **1.00** | 100% | 32.6 | -9.28 / **0.961** |
| `M2_2hRev_MRCCA_ms_small_preOnly` (`R=17`) | 0.843 (0.781 / -1.35) | **0.861** | 0.917 | 0.586 | 0.802 | **0.45 A** | 0.99 | 100% | **25.1** | **-10.12** / 0.840 |
| `M2_2hRev_MRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.801 (0.562 / -0.70) | 0.656 | 0.784 | 0.528 | 0.692 | 1.09 A | 0.95 | 100% | 26.7 | -9.20 / 0.602 |
| `M2_2hRev_MRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.816 (0.692 / -1.01) | 0.580 | 0.585 | 0.462 | 0.611 | 1.05 A | 0.97 | 100% | 20.1 | -9.73 / 0.878 |

### 3. `21ER` `300`-Anchor Scaling Checkpoint (`balanced`, `R=8`, `s=0`, `300` pre-anchors, bug-fixed `MRCCA`)
Folder: `results/results_m2lab_m2_21er_r8_pre300/`

| Arm | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | PB75 | Raw Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_2hRev_MRCCA_ms_small_preOnly` | **0.870** (0.737 / -1.49) | **0.761** | **0.830** | **0.510** | **0.743** | 1.25 A | 100% | -10.35 / 0.710 |
| `M2_2hRev_MRCCA_1s_small_preOnly` | 0.867 (0.633 / -1.11) | 0.741 | 0.778 | 0.433 | 0.705 | **0.95 A** | 100% | -9.83 / **0.888** |

### 4. `21ER` Exact Pairformer Backprop `1s` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,498` pre-anchors, `SplitMRCCA` `--hop2-cap 512`)
Folder: `results/m2_21er_pf_bp_1s_r17/`

| Arm | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly` (`R=17`) | **0.853** (0.775 / -1.74) | **0.765** | **0.885** | 0.627 | **0.782** | **0.85 A** | **0.978** | 100% | 23.9 |
| `M2_bpL21_SplitMRCCA_1s_small_preOnly` (`R=17`) | 0.849 (0.738 / -1.47) | 0.634 | 0.779 | **0.633** | 0.723 | 1.72 A | 0.944 | 100% | **20.0** |
| `M2_bpL63_SplitMRCCA_1s_small_preOnly` (`R=17`) | 0.796 (0.687 / -1.22) | 0.591 | 0.854 | 0.489 | 0.683 | 1.63 A | 0.955 | 100% | 20.5 |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.774 (0.656 / -1.38) | 0.459 | 0.585 | 0.365 | 0.546 | 1.23 A | 0.967 | 80% | 43.7 |
| `M2_bpL21_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.793 (0.719 / -1.01) | 0.546 | 0.539 | 0.482 | 0.590 | 1.24 A | 0.922 | 100% | 31.0 |
| `M2_bpL63_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.745 (0.613 / -1.03) | 0.570 | 0.674 | 0.517 | 0.626 | 0.76 A | 1.000 | 100% | 26.8 |

### 5. `21ER` Exact Pairformer Backprop `ms` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,498` pre-anchors, `SplitMRCCA` `--hop2-cap 512`)
Folder: `results/results_m2lab_m2_21er_pf_bp_ms_r17/`

| Arm | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Raw / Min Vina & CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly` (`R=17`) | **0.845** (0.773 / -1.79) | **0.897** | **0.963** | **0.796** | **0.875** | **0.33 A** | **0.989** | 100% | 36.0 | -8.37/-9.25, CNN **0.869/0.938** |
| `M2_bpML3_SplitMRCCA_ms_small_preOnly` (`R=17`) | 0.834 (0.748 / -1.24) | 0.606 | 0.956 | 0.761 | 0.789 | 2.93 A | 0.865 | 100% | **20.5** | -8.05/-9.01, CNN 0.852/0.881 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.751 (0.491 / -1.12) | 0.596 | 0.631 | 0.573 | 0.637 | 0.73 A | 0.933 | 80% | 24.8 | -7.44/-8.65, CNN 0.716/0.863 |
| `M2_bpML3_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.813 (0.725 / -1.03) | 0.577 | 0.949 | 0.708 | 0.762 | 3.35 A | 0.876 | 80% | 24.8 | -7.25/-8.69, CNN 0.768/0.800 |

### 6. `21ER` Clean `--hop2-cap 512` `2hRev` vs `rec=0 bpML3` `1s` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,498` pre-anchors, `SplitMRCCA`)
Folder: `results/m2_21er_clean_cap512_1s_r17/`

| Arm | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly` (`rec=0`, `R=17`) | 0.769 (0.719 / -1.32) | **0.604** | **0.652** | **0.448** | **0.618** | **0.70 A** | **0.978** | 100% | 27.9 |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly` (`R=17`) | **0.850** (0.800 / -1.14) | 0.430 | 0.319 | 0.345 | 0.486 | 2.15 A | 0.922 | 100% | **12.3** |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly_atR8` (`rec=0`, `R=8`) | 0.775 (0.694 / -1.20) | 0.683 | 0.557 | 0.479 | 0.623 | 0.53 A | 0.966 | 100% | 27.9 |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.837 (0.788 / -1.14) | 0.377 | 0.501 | 0.503 | 0.555 | 3.57 A | 0.933 | 100% | 12.3 |

*Notable diagnostic signal:* `2hRev SplitMRCCA 1s` (`cap=512`) showed strong Boltz-2 overfitting (`BZ 0.850` vs unseen `PX 0.430 / Chai 0.319 / OF3 0.345`, `4M = 0.486`), and switching Pairformer backprop from `rec=3` to `rec=0` dropped `bpML3 1s` from `0.782` -> `0.618` (we restored `rec=3` while keeping `with_pocket=(trunk_mode == "pocket")`).

### 7. Hard Target `9THT` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,500` pre-anchors)
Folders: `results/m2_9tht_s0_core3_r17/`, `results/m2_9tht_s0_ext3_r17/`, `results/m2_9tht_s0_bpml3_r17/`, `results/m2_9tht_s0_bpl21_links102_r17/`, `results/m2_9tht_s0_bpl21l_ms/`, and `results/m2_9tht_s0_bpml3m_fixmrcca_ms_r17/`

| Arm (`9THT s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2h_RawDual_ms_small_preOnly` (`R=17`, zero-PCA, direct, `ms`) | **0.563** (0.593 / -1.73) | 0.600 | **0.838** | 0.406 | **0.602** | 5.02 A | 0.729 | 60% | 30.7 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, zero Pairformer; `atR8 = 0.561`, **NEW RAW-`Z` `9THT` RECORD!** `0.98 A`, **`PJ 0.985`**!) | 0.565 (0.527 / -1.20) | 0.587 | 0.790 (`pkt 0.737`) | 0.443 | **0.596** | **0.98 A** | **0.985** | 60% | 40.7 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, pre-cliff-fix raw-`Z` pure 1-hop `msSat`, zero Pairformer/PCA/whitening; `atR8 = 0.537`, GNINA `-6.17 / 0.552`) | **0.586** (0.558 / -1.28) | 0.557 | 0.806 (`pkt 0.750`) | 0.428 | **0.594** | 5.40 A | 0.727 | 60% | 31.0 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s` (`K=40`)**, zero Pairformer; `atR8 = 0.520`, **`+0.031` over pre-fix `0.547`, `100%` PB75, `1.02 A`!**) | 0.550 (0.561 / -1.18) | 0.539 | 0.815 (`pkt 0.730`) | 0.406 | **0.578** | **1.02 A** | 0.941 | **100%** | 29.9 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` from `4,500`-anchor bank**, `atR8 = 0.516`, `pxOcc 87.1%`, GNINA `-6.97 / 0.632` -> **trails unfiltered `N=1,500` `msSat` `0.596` by `-0.045`!**) | 0.508 (0.529 / -1.14) | 0.556 | 0.757 (`pkt 0.664`) | 0.385 | 0.551 | **0.81 A** | 0.912 | 80% | 30.4 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` from `4,500`-anchor bank**, `atR8 = 0.501`, `pxOcc 83.4%`, GNINA `-6.24 / 0.607` -> **DOUBLE FALSIFICATION of `3x` in-pocket mining: trails unfiltered `1hZ 1s` `0.578` by `-0.042` (`4.56 A` vs `1.02 A`)!**) | 0.502 (0.507 / -1.05) | 0.515 | 0.771 (`pkt 0.711`) | 0.356 | 0.536 | 4.56 A | 0.710 | **100%** | 29.6 |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` screen!)**, **`atR8 = 0.589`**, `pxOcc 73.8%` -> **matches `K=40` (`0.576 vs 0.578`), `+0.061` over `K=10` `0.515`, `4x` tighter `1.30 A`, highest unseen `PX`/`Chai-pkt`/`OF3`!**) | 0.557 (0.572 / -1.23) | 0.559 | 0.801 (`pkt 0.741`) | 0.388 | **0.576** | 1.30 A | 0.942 | 80% | 29.5 |
| `M2_1hZ_RawDual_1s_K80` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 80 -> 10` (`8x` over-screen!)**, `atR8 = 0.517`, `pxOcc 78.5%` -> **textbook Goodhart: `BZ` jumps `+0.058`, while `Cent` explodes `1.30 -> 5.33 A`, `PJ` drops `0.942 -> 0.725`, `MMFF` rises `29.5 -> 36.7`, & all 3 unseen oracles drop!**) | **0.615** (0.563 / -1.16) | 0.544 | 0.778 (`pkt 0.717`) | 0.387 | 0.581 | 5.33 A | 0.725 | 80% | 36.7 |
| `M2_1hZ_RawDual_1s_K10_noScr` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 10` FULL `170/170` folds, ZERO surrogate screening**, `atR8 = 0.530`, `pxOcc 80.6%` -> `-0.061` below `K=20`, `5.23 A` centroid!) | 0.448 (0.541 / -0.91) | 0.545 | 0.798 (`pkt 0.680`) | 0.268 | 0.515 | 5.23 A | 0.756 | 80% | 29.3 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` `1hZ` + Pairformer `40->10` screen**, `atR8 = 0.449`, `pxOcc 74.4%` — **confirms ZERO Pairformer-screening lift on bimodal `9THT`** vs pure `1hZ 1s` `0.578`!) | 0.529 (0.533 / -1.01) | 0.595 | 0.776 (`pkt 0.662`) | 0.393 | 0.573 | 1.80 A | 0.892 | 60% | 27.7 |
| `M2_1hZScr_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` `1hZScr` + `msSat`**, `atR8 = 0.459`, `pxOcc 67.7%` — trails pure `1hZ msSat` `0.596` by `-0.145`!) | 0.535 (0.526 / -1.10) | 0.475 | 0.453 (`pkt 0.397`) | 0.343 | 0.451 | 4.17 A | 0.736 | **100%** | 31.5 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=868`**, pure 1-hop `1s`, zero Pairformer/ms; `atR8 = 0.594`, `+0.044` vs full-`1,498` `1hZ 1s`!) | **0.592** (**0.628** / -1.44) | 0.599 | 0.810 (`pkt 0.753`) | 0.364 | **0.591** | **0.96 A** | **0.910** | **100%** | 44.3 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **matched-`N` `ctrl_rand868`**, `atR8 = 0.585`) | 0.547 (0.566 / -1.26) | 0.518 | 0.801 (`pkt 0.746`) | 0.460 | 0.581 | 1.48 A | 0.864 | 80% | 35.2 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **matched-`N` `ctrl_rand868`**, `atR8 = 0.539`; beat `soft20` `0.344` on 30k-D trunk!) | 0.508 (0.589 / -1.29) | 0.576 | 0.803 (`pkt 0.739`) | 0.394 | 0.570 | 1.73 A | 0.864 | 80% | 40.7 |
| `M2_1hZ_NNLin_1s_small_preOnly` (`R=17`, **plain PyTorch `nn.Linear` + AdamW baseline**, zero ridge/CCA; `atR8 = 0.514`, GNINA `-6.40 / 0.576`) | 0.496 (0.567 / -1.13) | **0.642** | 0.833 (`pkt 0.731`) | 0.279 | 0.563 | 5.66 A | 0.756 | **100%** | 36.5 |
| `M2_1hMR_FixedMRCCA_1s_small_preOnly` (`R=17`, **1-hop COATI->G_post**, zero Pairformer trunk!) | 0.548 (0.496 / -1.08) | 0.536 | 0.803 | **0.470** | 0.589 | 5.42 A | 0.756 | **100%** | 37.2 |
| `M2_bpML3_RawDual_ms_small_preOnly` (`R=17`, zero-PCA, PF-BP ML3, `ms`) | 0.526 (**0.643** / -1.55) | 0.590 | 0.834 | 0.384 | 0.584 | 4.82 A | 0.755 | 80% | 35.2 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` (`R=17`) | 0.526 (0.488 / -1.35) | **0.666** | 0.783 | 0.277 | 0.563 | 1.02 A | 0.804 | **100%** | **16.1** |
| `M2_1hMR_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **1-hop `RawDual 1s`**, zero Pairformer; `atR8 = 0.562`, `CentA 1.33 A`) | 0.537 (0.518 / -1.20) | 0.520 | 0.788 (`pkt 0.722`) | 0.401 | 0.562 | 1.45 A | 0.926 | **100%** | 29.0 |
| `Base_GP_Pre1500` (`R=17`, equal-budget `1,500` pre-anchors + online folds + `FixedMRCCA` Hop 1) | 0.570 (0.478 / -1.22) | 0.603 | 0.715 | 0.338 | 0.556 | **0.96 A** | **0.925** | **100%** | 37.2 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` pure 1-hop `1s`**, zero Pairformer/ms/whitening; `atR8 = 0.556`, GNINA **`-6.71 / 0.640`**) | 0.496 (0.554 / -1.08) | 0.564 | 0.790 (`pkt 0.722`) | 0.338 | 0.547 | **0.90 A** | **0.955** | 60% | 31.3 |
| `Base_GP_Full` (`R=17`) | 0.528 (0.558 / -1.33) | 0.549 | 0.696 | 0.390 | 0.541 | 2.20 A | 0.849 | 80% | 37.0 |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`, zero-PCA, zero-BP, `1s`) | 0.506 (0.467 / -1.33) | 0.618 | 0.726 | 0.265 | 0.529 | 5.18 A | 0.695 | 60% | 23.6 |
| `M2_bpML3_RawDual_msMP_small_preOnly` (`R=17`, `DSE`, PF-BP ML3 `msMP`, `atR8 = 0.460`) | 0.526 (0.544 / -1.24) | 0.515 | 0.706 | 0.380 | 0.532 | **0.82 A** | **0.910** | **100%** | 34.4 |
| `M2_1hMR_RawDual_msMP_small_preOnly` (`R=17`, `DSE`, legacy radial `msMP`, `atR8 = 0.465`) | 0.475 (0.602 / -1.38) | 0.507 | 0.710 (`pkt 0.639`) | 0.373 | 0.516 | 6.13 A | 0.743 | **100%** | 44.4 |
| `M2_bpML3M_FixedMRCCA_ms_small_preOnly` (`R=17`, zero-PCA `FixedMultiRidgeCCA`, PF-BP ML3, `ms`) | 0.494 (0.502 / -1.09) | 0.546 | 0.715 | 0.293 | 0.512 | 1.33 A | **0.892** | **100%** | 25.8 |
| `M2_bpL63M_FixedMRCCA_ms_small_preOnly` (`R=17`, **L63-only** `FixedMultiRidgeCCA`, zero PF-BP, `ms`) | 0.579 (0.644 / -1.36) | 0.494 | 0.727 | 0.212 | 0.503 | 2.45 A | 0.632 | **100%** | 29.1 |
| `M2_raw2hL_Links102_ms_small_preOnly` (`R=17`, zero-PCA Gen 4 `Links102`, direct 3-layer, `ms`) | 0.532 (0.525 / -1.02) | 0.463 | 0.763 | 0.250 | 0.502 | **0.83 A** | 0.805 | **100%** | 26.4 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` 2-hop `1s`**, paired vs `1hZ`; `atR8 = 0.407`, GNINA `-6.69 / 0.550`) | 0.495 (0.573 / -1.07) | 0.610 | 0.516 (`pkt 0.492`) | 0.344 | 0.491 | 5.27 A | 0.727 | **100%** | 23.0 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=170`, `DSE`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening; `atR8 = 0.503`) | 0.442 (0.476 / -0.77) | 0.431 | 0.738 (`pkt 0.631`) | 0.402 | **0.503** | **1.04 A** | 0.874 | **100%** | 41.0 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=170`, `DSE`, **`--propose-mode chain` 1-mol-at-a-time**, beats `screen` `raw2hZ 1s` `0.491`!) | 0.497 (0.485 / -0.78) | 0.476 | 0.741 (`pkt 0.623`) | 0.382 | **0.524** | 5.22 A | 0.689 | **100%** | 41.0 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, HPC, **`--propose-mode direct` ZERO screening**, GNINA `-6.87 / 0.681`, beats `screen` `0.491`!) | 0.520 (0.507 / -0.95) | 0.453 | 0.720 (`pkt 0.651`) | 0.392 | **0.521** | **1.06 A** | **0.926** | 80% | 33.1 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, HPC, **`--propose-mode direct` ZERO screening**, GNINA `-6.60 / 0.712`, beats `screen` `0.462`!) | 0.499 (0.505 / -0.77) | 0.443 | 0.715 (`pkt 0.605`) | 0.362 | 0.505 | **1.35 A** | 0.899 | 80% | 34.0 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=170`, `DSE`, **`--propose-mode chain` 1-mol-at-a-time**, beats `screen` `raw2hZ msBS` `0.462`!) | 0.455 (0.457 / -0.75) | 0.428 | 0.697 (`pkt 0.595`) | 0.383 | 0.491 | **1.15 A** | 0.847 | 60% | 28.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, `atR8 = 0.414`, `pxOcc 75.2%` — trails screened `1hZ 1s 0.578` by `-0.082`!) | 0.476 (0.474 / -0.71) | 0.476 | 0.652 (`pkt 0.563`) | 0.382 | 0.496 | 9.23 A | 0.476 | 80% | 42.0 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, `atR8 = 0.459`, `pxOcc 76.5%` — trails screened `msSat 0.596` by `-0.099`!) | 0.483 (0.462 / -0.76) | 0.419 | 0.675 (`pkt 0.602`) | 0.408 | 0.497 | 4.89 A | 0.661 | 60% | 33.0 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **`--propose-mode direct` ZERO 40->10 screening!**, `atR8 = 0.467`) | 0.532 (0.508 / -0.78) | 0.458 | 0.700 (`pkt 0.582`) | 0.329 | **0.505** | **0.78 A** | 0.872 | **100%** | 27.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`--propose-mode direct` ZERO 40->10 screening!**) | 0.490 (0.437 / -0.74) | 0.488 | 0.642 (`pkt 0.527`) | 0.372 | 0.498 | **0.96 A** | 0.856 | **100%** | 27.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=170`, `DSE`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening; `atR8 = 0.503`) | 0.478 (0.500 / -0.65) | 0.482 | 0.635 (`pkt 0.510`) | 0.349 | 0.486 | 5.04 A | 0.689 | **100%** | 25.2 |
| `M2_1hZ_NNMLP_1s_small_preOnly` (`R=17`, **2-layer LayerNorm+GELU+Dropout MLP + AdamW baseline**; `atR8 = 0.495`, GNINA `-6.49 / 0.557`) | 0.456 (0.542 / -0.81) | 0.501 | 0.744 (`pkt 0.658`) | 0.277 | 0.495 | 4.99 A | 0.727 | 60% | 40.6 |
| `M2_raw2hZ_NNLin_1s_small_preOnly` (`R=17`, **factorized rank-256 `nn.Linear` on 36k-D ML3 trunk**; `atR8 = 0.423`, GNINA `-5.84 / 0.635`) | 0.518 (0.502 / -1.53) | 0.421 | 0.484 (`pkt 0.391`) | 0.208 | 0.408 | 5.35 A | 0.646 | 80% | 31.0 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, `DSE`, **raw-`Z` intrinsic Alg B `msBS`**; `atR8 = 0.507`, `CentA 1.68 A`) | 0.408 (0.485 / -1.16) | 0.510 | 0.648 (`pkt 0.502`) | 0.283 | 0.462 | 1.97 A | 0.899 | 80% | 32.1 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, 1-hop grad + 2-hop trunk screen; `atR8 = 0.409`) | 0.503 (0.392 / -0.96) | 0.293 | 0.456 (`pkt 0.402`) | 0.154 | 0.351 | 6.37 A | 0.534 | 80% | 31.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=868`**, `atR8 = 0.329` -> cutting `N` hurt high-D 2-hop trunk!) | 0.567 (0.544 / -1.16) | 0.286 | 0.361 (`pkt 0.245`) | 0.162 | 0.344 | 2.95 A | 0.855 | 80% | 22.9 |
| `M2_raw2h_RawDual_msMN_small_preOnly` (`R=17`, legacy radial `msMP` — confirmed `-0.143` signal loss vs `ms` `0.602`, GNINA `-5.49 / 0.808`) | 0.489 (0.483 / -1.13) | 0.432 | 0.679 | 0.235 | 0.459 | 7.64 A | 0.543 | **100%** | 31.4 |
| `M2_bpL21M_FixedMRCCA_1s_small_preOnly` (`R=17`, zero-PCA bug-fixed `FixedMultiRidgeCCA`, PF-BP L21, `1s`, GNINA `-6.22 / 0.623`) | 0.433 (0.420 / -0.90) | 0.489 | 0.674 | 0.215 | 0.453 | 1.98 A | 0.702 | 80% | 21.2 |
| `M2_bpL21M_FixedMRCCA_ms_small_preOnly` (`R=17`, zero-PCA `FixedMultiRidgeCCA`, PF-BP L21, `ms`) | 0.368 (0.421 / -1.03) | 0.453 | 0.688 | 0.204 | 0.428 | **0.70 A** | **0.906** | **100%** | 30.6 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly` (`R=17`) | 0.421 (0.465 / -1.46) | 0.445 | 0.599 | 0.232 | 0.424 | 4.80 A | 0.584 | **100%** | 24.3 |
| `M2_bpL21L_Links102_ms_small_preOnly` (`R=17`, zero-PCA Gen 4 `Links102`, PF-BP L21, `ms`) | 0.427 (0.495 / -0.81) | 0.472 | 0.535 | 0.239 | 0.418 | 5.34 A | 0.620 | **100%** | 23.3 |
| `M2_bpL63M_FixedMRCCA_1s_small_preOnly` (`R=17`, **L63-only** `FixedMultiRidgeCCA`, zero PF-BP, `1s`) | 0.396 (0.503 / -1.31) | 0.466 | 0.604 | 0.186 | 0.413 | 6.40 A | 0.553 | **100%** | 26.7 |
| `M2_raw2hM_FixedMRCCA_ms_small_preOnly` (`R=17`, zero-PCA `FixedMultiRidgeCCA`, direct 3-layer, `ms`) | 0.420 (0.487 / -1.00) | 0.495 | 0.504 | 0.202 | 0.405 | 14.19 A | 0.343 | **100%** | 28.6 |
| `M2_bpL21L_Links102_1s_small_preOnly` (`R=17`, zero-PCA Gen 4 `Links102`, PF-BP L21, `1s`) | 0.431 (0.600 / -1.00) | 0.444 | 0.507 | 0.151 | 0.383 | 5.48 A | 0.765 | **100%** | 35.1 |
| `M2_bpML3_RawDual_1s_small_preOnly` (`R=17`, zero-PCA, PF-BP ML3, `1s`) | 0.458 (0.465 / -0.88) | 0.407 | 0.403 | 0.191 | 0.365 | 5.18 A | 0.610 | **100%** | 22.6 |
| `M2_bpL21_RawDual_1s_small_preOnly` (`R=17`) | 0.381 (0.489 / -0.96) | 0.361 | 0.388 | 0.135 | 0.316 | 7.14 A | 0.682 | **100%** | 28.0 |
| `Base_GP_Full_atR8` (`R=8`) | 0.529 (0.514 / -1.35) | 0.589 | 0.690 | 0.369 | 0.544 | 2.03 A | 0.829 | 80% | 37.0 |
| `M2_bpML3_RawDual_ms_small_preOnly_atR8` (`R=8`) | 0.495 (0.503 / -1.03) | 0.438 | 0.757 | 0.307 | 0.499 | 1.04 A | 0.926 | 80% | 28.1 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.441 (0.447 / -1.12) | 0.456 | 0.733 | 0.260 | 0.472 | 5.21 A | 0.609 | 80% | 24.9 |
| `M2_bpL21L_Links102_ms_small_preOnly_atR8` (`R=8`) | 0.444 (0.509 / -0.78) | 0.491 | 0.605 | 0.259 | 0.450 | 5.84 A | 0.587 | 100% | 25.1 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.389 (0.455 / -1.12) | 0.401 | 0.476 | 0.213 | 0.370 | 4.78 A | 0.571 | 80% | 24.9 |
| `M2_bpL21L_Links102_1s_small_preOnly_atR8` (`R=8`) | 0.330 (0.528 / -0.96) | 0.375 | 0.498 | 0.231 | 0.358 | 1.45 A | 0.771 | 60% | 26.7 |
| `M2_bpML3_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.341 (0.360 / -0.79) | 0.458 | 0.424 | 0.142 | 0.341 | 9.69 A | 0.308 | 100% | 23.6 |

### 8. Hard Target `36EN` Full 9-Arm 3-Axis Factorial + New-Regime `10.5k`-Trunk Runs (`balanced`, `R=17`, `s=0`, `1,500` pre-anchors)
Folders: `results/m2_36en_s0_all9_r17/`, `results/m2_36en_s0_bpl21_links102_10k_r17/`, `results/m2_36en_s0_bpl21_links102_ms_10k_r17/`

| Arm (`36EN s=0`, `R=17`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Base_GP_Full` | 0.667 (0.419 / -0.58) | 0.471 | 0.579 | **0.608** | **0.581** | **3.59 A** | **0.895** | 80% | 26.6 |
| `Base_GP_Pre1500` (`1,500` pre-anchors + online folds, equal budget; `atR8 = 0.498`, GNINA `-9.18 / 0.776`) | 0.687 (0.532 / -0.31) | 0.475 | **0.850** | 0.274 | 0.572 | 15.82 A | 0.166 | 80% | 33.6 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` | **0.778** (0.662 / -0.62) | 0.357 | 0.585 | 0.344 | 0.516 | 14.37 A | 0.270 | 60% | 32.3 |
| `M2_bpML3_RawDual_1s_small_preOnly` | 0.664 (0.527 / -0.31) | 0.462 | 0.633 | 0.232 | 0.498 | 13.34 A | 0.383 | 80% | 29.9 |
| `M2_bpL21M_FixedMRCCA_ms_small_preOnly` (`DSE`, `FixedMultiRidgeCCA` PF-BP L21 `ms`, `atR8 = 0.441`) | 0.624 (0.468 / +0.02) | 0.511 | **0.700** | 0.158 | 0.498 | 4.65 A | 0.713 | **100%** | 29.6 |
| `M2_bpML3M_FixedMRCCA_ms_small_preOnly` (`10.5k` trunks, `FixedMultiRidgeCCA` PF-BP ML3 `ms`, GNINA `-9.59 / 0.811`) | 0.612 (0.472 / -0.07) | 0.381 | 0.655 | 0.314 | 0.491 | 10.22 A | 0.432 | 80% | 28.7 |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly` | 0.672 (0.372 / -0.05) | 0.489 | 0.485 | 0.311 | 0.489 | 3.79 A | 0.819 | 80% | 18.1 |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly` | 0.632 (0.422 / -0.45) | 0.364 | 0.504 | 0.426 | 0.481 | 8.38 A | 0.503 | **100%** | 29.3 |
| `M2_bpL21M_FixedMRCCA_1s_small_preOnly` (`10.5k` trunks, bug-fixed `FixedMultiRidgeCCA`, GNINA `-8.96 / 0.734`) | 0.750 (0.569 / -0.59) | 0.412 | 0.430 | 0.296 | 0.472 | 8.95 A | 0.599 | **100%** | 31.6 |
| `M2_bpL21L_Links102_ms_small_preOnly` (`10.5k` trunks, Gen 4 `Links102 ms`, GNINA `-9.15 / 0.900`) | 0.676 (0.362 / +0.26) | 0.373 | **0.683** | 0.152 | 0.471 | 13.20 A | 0.265 | **100%** | 20.9 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly` | 0.561 (0.409 / -0.42) | 0.428 | 0.633 | 0.219 | 0.460 | 18.67 A | 0.042 | 80% | 25.2 |
| `M2_raw2h_RawDual_ms_small_preOnly` | 0.593 (0.418 / -0.15) | **0.552** | 0.432 | 0.236 | 0.453 | 7.77 A | 0.537 | 80% | 37.7 |
| `M2_bpL21_RawDual_1s_small_preOnly` | 0.618 (0.445 / -0.17) | 0.396 | 0.601 | 0.165 | 0.445 | 17.28 A | 0.130 | **100%** | 30.4 |
| `M2_raw2h_RawDual_1s_small_preOnly` | 0.574 (0.419 / -0.08) | 0.289 | 0.582 | 0.207 | 0.413 | 11.68 A | 0.349 | **100%** | 30.1 |
| `M2_raw2h_RawDual_msMP_small_preOnly` (`DSE`, legacy radial `msMP`, `atR8 = 0.416`) | 0.427 (0.441 / -0.09) | 0.322 | 0.570 (`pkt 0.352`) | 0.332 | 0.413 | 9.56 A | 0.434 | 80% | 18.9 |
| `M2_raw2h_RawDual_1s_small` (`DSE`, **ONLINE+PRE** refitting on bimodal `36EN`; `atR8 = 0.411` -> online refit HURT `-0.097` vs frozen `preOnly` due to off-pocket mode mixing!) | 0.466 (0.343 / -0.23) | 0.270 | 0.376 (`pkt 0.281`) | 0.153 | 0.316 | 12.15 A | 0.563 | 60% | 20.5 |
| `M2_bpL21L_Links102_1s_small_preOnly` (`10.5k` trunks, Gen 4 `Links102`, GNINA `-9.13 / 0.757`) | 0.594 (0.446 / -0.02) | 0.289 | 0.316 | 0.417 | 0.404 | 11.52 A | 0.460 | **100%** | **15.3** |
| `M2_bpL63M_FixedMRCCA_1s_small_preOnly` (`DSE`, final-layer-only L63 `1s`, `atR8 = 0.472` -> overfitted Boltz-2!) | 0.660 (0.496 / -0.30) | 0.255 | 0.540 | 0.176 | 0.408 | 11.37 A | 0.422 | 80% | 18.3 |
| `M2_raw2hM_FixedMRCCA_1s_small` (`DSE`, **ONLINE+PRE** updating, `atR8 = 0.388`; tight pocket consensus!) | 0.592 (0.361 / +0.01) | 0.344 | 0.403 | 0.175 | 0.378 | 6.79 A | 0.857 | **100%** | 17.2 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **`in_pocket_soft20` `n=619` + 24-step `msSat`**, zero Pairformer; `atR8 = 0.348`, `of3_pkt_occ = 79.1%`, matches best Plain Ridge on `36EN`!) | 0.595 (0.277 / -0.37) | 0.448 | **0.634** (`pkt 0.517`) | 0.313 | **0.498** | 8.57 A | 0.606 | 80% | 28.3 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`DSE`, `in_pocket_soft20` `n=619` + `msBS`; `atR8 = 0.379`; high-D 30k-D variance hurt vs full-1,498 `0.479`!) | 0.681 (0.435 / -0.57) | 0.317 | 0.529 (`pkt 0.387`) | 0.138 | 0.416 | 16.77 A | 0.206 | **100%** | 24.5 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`in_pocket_soft20`, `n=619`, GNINA `-8.37 / 0.643`; `+0.094` vs matched `rand620`!) | 0.482 (0.314 / -0.23) | 0.499 | 0.609 | 0.252 | 0.461 | 12.62 A | 0.394 | 80% | 34.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **CLIFF-FIXED `a>=1` FULL `1,498` pure 1-hop `1s` (`K=40`)**, zero Pairformer; **`atR8 = 0.520`**, **`+0.071` over pre-fix `0.442` -> BEATS 2-Hop `0.479`, `K=20 0.400`, & `soft20`/`w_off`!!**) | **0.681** (0.400 / -0.18) | 0.468 | 0.690 (`pkt 0.538`) | 0.212 | **0.513** | 11.52 A | 0.421 | 80% | 36.8 |
| `M2_1hZ_RawDual_1s_K20` (`DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` screen)**, `atR8 = 0.348`, `pxOcc 57.6%` -> `-0.113` below `K=40 0.513`, locking `K=40`!) | 0.560 (0.391 / -0.47) | 0.366 | 0.455 (`pkt 0.318`) | 0.221 | 0.400 | 8.35 A | 0.582 | 60% | 22.9 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` (`80.3%` in-pocket from `4,500`-anchor bank!)**, `atR8 = 0.509`, GNINA `-10.11 / 0.705`, `pxOcc 21.0%` -> modest `+0.050` vs unfiltered `msSat 0.472`, still off-pocket!) | 0.601 (0.468 / -0.59) | 0.495 | 0.666 (`pkt 0.461`) | 0.324 | **0.522** | 13.38 A | 0.295 | 80% | 21.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` (`80.3%` in-pocket from `4,500`-anchor bank!)**, `atR8 = 0.352`, GNINA `-7.81 / 0.707`, `pxOcc 21.3%` -> **FALSIFIES `3x` mining/filtering**: trails unfiltered `1hZ 1s 0.513` by `-0.065`!) | 0.626 (0.405 / -0.30) | 0.349 | 0.600 (`pkt 0.382`) | 0.215 | 0.448 | 16.13 A | 0.201 | **100%** | 32.4 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **CLIFF-FIXED `a>=1` FULL `1,498` pure 1-hop `msSat`**, zero Pairformer; `atR8 = 0.368`, `21.3` MMFF) | 0.512 (0.383 / -0.43) | 0.393 | **0.702** (`pkt 0.529`) | 0.280 | 0.472 | 8.45 A | 0.290 | 60% | 21.3 |
| `M2_1hZScr_RawDual_msSat_small_preOnly` (`DSE`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen `msSat`**, `atR8 = 0.434`, `100%` PB75, `pxOcc 52.9%` -> trails pure `1hZ 1s 0.513`) | 0.636 (0.417 / -0.49) | 0.368 | 0.643 (`pkt 0.497`) | 0.165 | 0.453 | 10.06 A | 0.537 | **100%** | 24.4 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`DSE`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen `1s`**, `atR8 = 0.417`, `100%` PB75, `pxOcc 48.9%` -> **confirms Pairformer screening does NOT rescue bimodal `36EN`**: trails pure `1hZ 1s 0.513` by `-0.080`!) | **0.733** (0.515 / **-0.66**) | 0.320 | 0.486 (`pkt 0.378`) | 0.196 | 0.433 | 8.94 A | 0.550 | **100%** | 21.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`DSE`, **FULL `1,498` raw-`Z` control**, `atR8 = 0.335`; **`px_pkt_occ = 96.0%`**, beats `soft20`, `w_off=0.10`, and `rand620`!) | 0.592 (0.446 / -0.01) | 0.478 | 0.591 (`pkt 0.448`) | 0.255 | **0.479** | **1.86 A** | **0.890** | 80% | 25.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **`w_off=0.10` weighted ridge**, `n=1,498`, `atR8 = 0.459`; `100%` PB75, `px_occ 18.5%`) | 0.577 (0.285 / -0.33) | 0.394 | 0.551 (`pkt 0.414`) | 0.303 | 0.456 | 12.88 A | 0.251 | **100%** | 32.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **FULL `1,498` raw-`Z` control**, `atR8 = 0.327`; `px_pkt_occ = 51.8%`, high strain `54.4` vs `soft20` `21.8`!) | 0.522 (0.394 / -0.34) | 0.331 | 0.565 (`pkt 0.457`) | 0.352 | 0.442 | 4.66 A | 0.629 | 40% | 54.4 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`DSE`, **`w_off=0.10` weighted ridge**, `n=1,498`, `atR8 = 0.426`; hurt vs unweighted `0.479`!) | 0.549 (0.367 / -0.18) | 0.349 | 0.462 (`pkt 0.300`) | 0.298 | 0.414 | 11.31 A | 0.418 | 80% | 28.5 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **`w_off=0.10` weighted ridge**, `n=1,498`, `atR8 = 0.300`, `of3_occ 72.4%`) | 0.513 (0.345 / -0.31) | 0.224 | 0.527 (`pkt 0.327`) | 0.239 | 0.376 | 16.78 A | 0.176 | 80% | 24.5 |
| `M2_1hZ_NNMLP_1s_small_preOnly` (`DSE`, **1-hop 2-layer GELU MLP + AdamW**, `atR8 = 0.434`, `px_pkt_occ = 55.3%`; trails `RawDual` `0.442`/`0.498`) | 0.547 (0.488 / -0.19) | 0.322 | 0.694 (`pkt 0.560`) | 0.181 | 0.436 | 7.50 A | 0.510 | **100%** | 22.6 |
| `M2_1hZ_NNLin_1s_small_preOnly` (`DSE`, **1-hop plain `nn.Linear` + AdamW**, `atR8 = 0.345`, `px_pkt_occ = 69.4%`) | 0.459 (0.337 / -0.37) | 0.233 | 0.388 (`pkt 0.259`) | 0.151 | 0.308 | 7.25 A | 0.562 | 80% | 27.8 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`in_pocket_soft20`, `n=619`, **zero Pairformer**, GNINA `-9.48 / 0.808`; `px_pkt_occ=74.1%`!) | 0.545 (0.455 / -0.29) | 0.489 | 0.418 | 0.302 | 0.438 | **5.72 A** | **0.665** | 80% | 21.8 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`ctrl_rand620`, `n=620` matched random, GNINA `-10.18 / 0.853`; off-pocket `px_pkt_occ=19.3%`) | 0.598 (0.292 / +0.07) | 0.389 | 0.378 | **0.535** | 0.475 | 13.52 A | 0.252 | **100%** | 26.6 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`ctrl_rand620`, `n=620` matched random, GNINA `-8.75 / 0.634`; `px_pkt_occ=30.6%`) | 0.509 (0.461 / -0.07) | 0.192 | 0.573 | 0.193 | 0.367 | 15.12 A | 0.405 | 80% | 32.1 |

### 9. Hard Target `9THT` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `1,500` pre-anchors)
Folders: `results/m2_9tht_s1_top2_r17/`, `results/dse_9tht_s1_msmp_vs_mssat/`

| Arm (`9THT s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen `1s`**, `atR8 = 0.465`, `pxOcc 76.4%`, `20.2` MMFF -> **NEW ALL-TIME `9THT s=1` RECORD (`+0.085` over pure `1hZ 1s 0.443`, `+0.147` over `1hZScr msSat 0.381` -> 2-seed `9THT` `1hZScr 1s` mean `0.551` beats `1hZ 1s` `0.511`!!)**) | **0.526** (0.542 / **-1.50**) | **0.543** | **0.731** (`pkt 0.579`) | **0.312** | **0.528** | 4.89 A | 0.787 | 80% | 20.2 |
| `M2_1hZScr_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `1hZScr` + `msSat`**, `atR8 = 0.466`, `pxOcc 71.3%` — trails `1s` by `-0.147`) | 0.425 (0.483 / -1.50) | 0.424 | 0.514 (`pkt 0.404`) | 0.163 | 0.381 | 5.98 A | 0.556 | 80% | 21.9 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=888`**, `atR8 = 0.405`, tight `1.52 A`, `18.8` MMFF!) | 0.497 (0.419 / -1.32) | 0.533 | 0.697 (`pkt 0.559`) | 0.247 | 0.494 | **1.52 A** | 0.683 | 80% | **18.8** |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` unfiltered `1,497` pure 1-hop `1s`**, `atR8 = 0.366`, beats pre-fix `0.438` & `raw2hZ msBS 0.381`!) | 0.467 (0.432 / -1.26) | 0.527 | 0.561 (`pkt 0.430`) | 0.219 | **0.443** | 5.95 A | 0.407 | 80% | 25.0 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` unfiltered `1,497` pure 1-hop `msSat`**, `atR8 = 0.362`, off-pocket drift `10.69 A` vs `soft20` `0.494` at `1.52 A`!) | 0.395 (0.405 / -1.15) | 0.352 | 0.470 (`pkt 0.305`) | 0.104 | 0.330 | 10.69 A | 0.397 | **100%** | 30.8 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=888`**, `atR8 = 0.348`, `px_occ 87.2%` tight pocket lock but lower `1s` score from reduced `N`) | 0.467 (0.430 / -1.29) | 0.457 | 0.326 (`pkt 0.264`) | 0.176 | 0.357 | **1.25 A** | **0.848** | **100%** | 38.2 |
| `M2_raw2h_RawDual_msSat_small_preOnly` (`R=17`, Euclidean `ms` + sat-gate, `atR8 = 0.315`) | **0.506** (0.479 / **-1.55**) | 0.487 | 0.543 | 0.244 | 0.445 | 5.80 A | 0.605 | 80% | 32.5 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.464`, `+0.135` vs legacy `raw2h 1s`!) | 0.495 (0.448 / -1.53) | 0.444 | 0.632 (`pkt 0.467`) | 0.180 | 0.438 | **1.69 A** | 0.570 | 80% | 21.8 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, `DSE`, **raw-`Z` intrinsic Alg B `msBS`**; `atR8 = 0.360`) | 0.466 (0.431 / -1.43) | 0.366 | 0.531 (`pkt 0.411`) | 0.162 | 0.381 | **1.04 A** | **0.888** | 60% | 26.8 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO 40->10 screening!**, `atR8 = 0.342`) | **0.545** (0.422 / -1.19) | 0.448 | **0.676** (`pkt 0.489`) | 0.151 | **0.455** | 5.76 A | 0.342 | **100%** | 22.2 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO 40->10 screening!**, `atR8 = 0.377`) | 0.417 (0.440 / -1.00) | 0.469 | 0.542 (`pkt 0.364`) | 0.121 | 0.387 | **1.91 A** | 0.462 | **100%** | **16.4** |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO 40->10 screening!**, `atR8 = 0.358`) | 0.403 (0.496 / -1.10) | 0.402 | 0.491 (`pkt 0.308`) | 0.098 | 0.348 | 13.03 A | 0.286 | **100%** | 23.7 |
| `M2_raw2h_RawDual_msMP_small_preOnly` (`R=17`, Mahal-proj `3.0 sigma` + sat-gate, `atR8 = 0.380`) | 0.444 (**0.561** / -1.46) | **0.487** | 0.535 | 0.233 | 0.425 | 5.02 A | 0.583 | **100%** | **19.2** |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly` (`R=17`, `--hop2-cap 512`) | 0.376 (0.425 / -0.89) | 0.460 | 0.380 | 0.109 | 0.332 | 4.55 A | 0.503 | **100%** | 27.1 |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`, `--hop2-cap 512`) | 0.488 (0.436 / -1.12) | 0.341 | 0.294 | 0.090 | 0.303 | **4.42 A** | **0.720** | **100%** | 27.2 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.410 (0.428 / -0.78) | 0.493 | 0.313 | 0.128 | 0.336 | 7.56 A | 0.568 | 100% | 21.9 |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.409 (0.390 / -0.80) | 0.446 | 0.224 | 0.117 | 0.299 | 4.08 A | 0.581 | 100% | 27.1 |

### 9b. Hard Target `9THT` 3rd-Seed Confirmation (`seed = 2`, `balanced`, `R=17` vs `atR8`, `1,500` pre-anchors)
Folders: `results_dse_9tht_s2_1hz_1s_ms/`, `results/dse_9tht_s2_raw2hz/`, `results/dse_9tht_s2_1hzfix_1s_ms/` (completes **3-seed `9THT` pre-fix & cliff-fixed**!)

| Arm (`9THT s=2`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 2-hop `1s`**; `atR8 = 0.456`, `px_occ 77.3%`) | 0.478 (0.465 / -1.60) | **0.510** | **0.622** (`pkt 0.428`) | 0.177 | **0.447** | 5.57 A | 0.559 | **100%** | 25.0 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s`**, `atR8 = 0.382`, **`+0.049` over pre-fix `0.327`**, `100%` PB75, `pxOcc 74.9%`, **`AP 0.690 / AV -2.09`**!) | 0.455 (**0.690** / **-2.09**) | 0.426 | 0.560 (`pkt 0.453`) | 0.065 | **0.376** | 4.78 A | 0.599 | **100%** | 34.6 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, pre-fix `msSat`; `atR8 = 0.351`) | **0.579** (0.518 / -1.23) | 0.290 | 0.349 (`pkt 0.295`) | 0.274 | 0.373 | **1.57 A** | 0.652 | 80% | 26.7 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 2-hop `msBS`**; `atR8 = 0.306`) | 0.546 (0.520 / -0.96) | 0.302 | 0.207 (`pkt 0.136`) | **0.427** | 0.371 | 5.26 A | 0.680 | **100%** | 27.2 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, `atR8 = 0.326`, `100%` PB75, `23.1` MMFF) | 0.505 (0.340 / -1.46) | 0.451 | 0.258 (`pkt 0.193`) | 0.230 | 0.361 | 5.35 A | **0.692** | **100%** | **23.1** |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, pre-fix `1hZ 1s`; `atR8 = 0.268`) | 0.386 (0.418 / -1.11) | 0.393 | 0.366 (`pkt 0.255`) | 0.162 | 0.327 | 7.00 A | 0.459 | **100%** | 23.2 |

*3-seed `9THT` (`s=0,1,2`) summary:* **COMPLETE 3-seed cliff-fixed `9THT`:** pure 1-Hop `1hZ 1s` (`0.578, 0.443, 0.376`; mean **`0.466`**) beats pre-fix `1hZ 1s` (`0.547, 0.438, 0.327`; mean `0.437`) on **3/3 seeds (`+0.029`)**, beats cliff-fixed `1hZ msSat` (`0.596, 0.330, 0.361`; mean `0.429`) by `+0.037`, and beats 2-Hop `raw2hZ msBS` (`0.462, 0.381, 0.371`; mean `0.405`) by `+0.061`! Also `dse_9tht_s0_1hzscr_fix` confirmed **zero Pairformer-screening lift on bimodal `9THT`** (`1hZScr 1s = 0.573` vs `1hZ 1s = 0.578`; `1hZScr msSat = 0.451` vs `1hZ msSat = 0.596`). (Combined with `9O0Z`, `36EN`, `21ER`, `3ZME`, cliff-fixed **`1s` now beats `msSat` on 5/5 proteins**!)

### 10. Hard Target `9O0Z` Core 5-Arm Head-to-Head + Gen 4 `Links102` (`balanced`, `R=17`, `s=0`, `1,500` pre-anchors)
Folders: `results/m2_9o0z_s0_core5_r17/`, `results/m2_9o0z_s0_bpl21_links102_r17/`

| Arm (`9O0Z s=0`, `R=17`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_bpL21_RawDual_1s_small_preOnly` | **0.727** (0.651 / -1.01) | 0.497 | **0.871** | **0.496** | **0.648** | 3.40 A | 0.829 | **100%** | 33.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s` (`K=40`)**, zero Pairformer; `atR8 = 0.540`, **`+0.164` over pre-fix `0.464` -> BEATS `NNMLP` `0.606`, `raw2hZ 1s` `0.592`, `1hZScr` `0.571`, `NNLin` `0.551`, `FixedMRCCA` `0.540`, `raw2h` `0.494`, & `GP` `0.490`!!**) | 0.641 (0.515 / -0.90) | **0.624** | 0.768 (`pkt 0.630`) | 0.480 | **0.628** | 4.78 A | 0.651 | **100%** | 25.3 |
| `M2_1hZ_RawDual_1s_K80` (`DSE`, **CLIFF-FIXED `K_screen = 80 -> 10` (`8x` over-screen)**, `atR8 = 0.660`, `pxOcc 71.6%` -> `BZ` jumps `0.787`, while **`Cent` blows up to `6.48 A`**, `PJ` drops `0.655`, `MMFF` rises `34.8`!) | **0.787** (**0.653** / -1.34) | 0.479 | 0.783 (`pkt 0.700`) | **0.544** | **0.648** | 6.48 A | 0.655 | **100%** | 34.8 |
| `M2_1hZ_RawDual_1s_K10_noScr` (`DSE`, **CLIFF-FIXED `K_screen = 10` FULL `170/170` folds, ZERO surrogate screening**, `atR8 = 0.542`, `pxOcc 73.6%` — `-0.037` below `K=40`) | 0.595 (0.474 / -0.99) | 0.643 | 0.644 (`pkt 0.502`) | 0.481 | 0.591 | 4.28 A | 0.761 | **100%** | 32.4 |
| `M2_1hZ_RawDual_1s_K20` (`DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` screen)**, `atR8 = 0.567`, tight `2.39 A`, `pxOcc 89.3%`, `100%` PB75 -> 3-curve `{9O0Z s1, 9O0Z s0, 9THT s0}` mean: `K=10 0.492 -> K=20 0.619 -> K=40 0.624 -> K=80 0.609`!) | 0.637 (0.568 / -1.45) | 0.426 | 0.835 (`pkt 0.702`) | 0.414 | 0.578 | 2.39 A | 0.774 | **100%** | 26.9 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`DSE`, **raw-`Z` direct 2-hop `1s`**, `atR8 = 0.520`, `100%` PB75, `pxOcc 71.5%` -> completes 3-seed `9O0Z` `raw2hZ 1s` mean `0.639`, trails cliff-fixed pure `1hZ 1s` `0.649`!) | 0.659 (0.475 / -1.16) | 0.511 | 0.702 (`pkt 0.665`) | 0.495 | 0.592 | 7.12 A | 0.702 | **100%** | 24.8 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`DSE`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `atR8 = 0.461`, tight `1.37 A`, `PJ 0.815`, `100%` PB75, `pxOcc 92.5%` -> completes 3-seed `9O0Z` `1hZScr` mean `0.611`, trails pure `1hZ 1s` `0.649`!) | 0.657 (0.573 / -1.56) | 0.426 | 0.834 (`pkt 0.718`) | 0.368 | 0.571 | 1.37 A | 0.815 | **100%** | 22.9 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, zero Pairformer; `atR8 = 0.495`) | 0.581 (0.500 / -1.02) | 0.552 | 0.689 (`pkt 0.575`) | 0.329 | 0.538 | 5.98 A | 0.607 | 80% | 31.2 |
| `M2_1hZ_NNMLP_1s_small_preOnly` (`DSE`, **1-hop 2-layer GELU MLP + AdamW**, zero Pairformer/ridge; `atR8 = 0.627`!) | 0.694 (0.517 / -1.41) | 0.410 | 0.840 (`pkt 0.679`) | 0.482 | **0.606** | 3.10 A | 0.719 | **100%** | 23.1 |
| `M2_1hZ_NNMLP_msSat_small_preOnly` (`DSE`, **1-hop 2-layer GELU MLP + 24-step `msSat`**; `atR8 = 0.568`, confirms reproducible `9O0Z` 1-hop MLP strength!) | 0.604 (0.419 / -0.91) | **0.561** | 0.816 (`pkt 0.683`) | 0.382 | **0.591** | 2.03 A | 0.725 | **100%** | 23.9 |
| `M2_1hZ_NNLin_1s_small_preOnly` (`DSE`, **1-hop plain `nn.Linear` + AdamW**, zero Pairformer/ridge; `atR8 = 0.495`) | 0.626 (0.441 / -0.75) | 0.453 | 0.725 (`pkt 0.610`) | 0.401 | 0.551 | 5.35 A | 0.698 | **100%** | **12.7** |
| `M2_1hZ_NNLin_msSat_small_preOnly` (`DSE`, **1-hop `nn.Linear` + 24-step `msSat`**; `atR8 = 0.491`, high strain `52.1`) | 0.612 (0.487 / -1.15) | 0.501 | 0.658 (`pkt 0.560`) | 0.285 | 0.514 | 4.03 A | 0.774 | 60% | 52.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **1-hop closed-form ridge on raw `Z`**, paired vs `NNLin`/`NNMLP`; `atR8 = 0.504`) | 0.514 (0.354 / -1.14) | 0.544 | 0.436 (`pkt 0.407`) | 0.364 | 0.464 | **2.81 A** | 0.812 | **100%** | 32.5 |
| `M2_raw2h_RawDual_msMP_small_preOnly` (`DSE`, `atR8 = 0.401`, `+0.095` over unconstrained `raw2h ms`!) | 0.654 (0.473 / -1.20) | **0.644** | 0.729 | 0.341 | 0.592 | 3.61 A | 0.718 | **100%** | 30.0 |
| `M2_raw2hZ_RawDual_msDM_small_preOnly` (`DSE`, **raw-`Z` Clean Alg A full-rank dual-mirror**, `atR8 = 0.564`; `+0.082` vs `raw2h ms`!) | 0.642 (0.545 / -1.43) | 0.446 | 0.820 (`pkt 0.725`) | 0.408 | 0.579 | 4.03 A | 0.708 | **100%** | 34.8 |
| `M2_1hMR_RawDual_1s_small_preOnly` (`DSE`, **1-hop COATI->G_post**, zero Pairformer, `atR8 = 0.542`) | 0.723 (0.443 / -0.99) | 0.429 | 0.776 | 0.323 | 0.563 | 3.22 A | 0.726 | **100%** | 34.8 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`DSE`, **raw-`Z` Clean Alg B intrinsic `Z`-space**, `atR8 = 0.405`) | 0.619 (0.541 / -0.92) | 0.370 | 0.579 (`pkt 0.440`) | 0.270 | 0.459 | **1.68 A** | 0.757 | 80% | **17.6** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **`--propose-mode direct` ZERO 40->10 screening!**, beats `Base_GP_Full` `0.490`!) | 0.577 (0.379 / -1.00) | 0.527 | 0.482 (`pkt 0.454`) | 0.418 | 0.501 | 4.80 A | 0.696 | **100%** | 34.2 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`DSE`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening!) | 0.450 (0.311 / -0.48) | 0.544 | 0.571 (`pkt 0.474`) | 0.345 | 0.477 | 4.11 A | 0.764 | 80% | 33.4 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening; **`atR8 = 0.553`, `PB75 100%`**, beats `direct` `0.390`!) | 0.464 (0.309 / -0.87) | 0.540 | 0.524 (`pkt 0.439`) | 0.250 | 0.444 | 4.15 A | 0.721 | **100%** | 32.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`DSE`, **`--propose-mode direct` ZERO screening!**, `atR8 = 0.416`) | 0.538 (0.342 / -0.67) | 0.432 | 0.499 (`pkt 0.431`) | 0.422 | 0.473 | 3.08 A | 0.760 | **100%** | 33.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`DSE`, **`--propose-mode direct` ZERO screening!**, `atR8 = 0.411`) | 0.419 (0.362 / -0.64) | 0.410 | 0.419 (`pkt 0.354`) | 0.314 | 0.390 | 4.32 A | 0.692 | 80% | 23.8 |
| `M2_bpL21M_FixedMRCCA_1s_small_preOnly` (`1,500` anchors, `FixedMultiRidgeCCA`, GNINA `-10.50 / 0.843`) | 0.550 (0.552 / -1.56) | **0.558** | 0.665 | 0.388 | 0.540 | 5.36 A | 0.673 | 60% | 35.1 |
| `M2_raw2h_RawDual_ms_small_preOnly` | 0.639 (0.527 / -0.98) | 0.530 | 0.490 | 0.327 | 0.497 | 1.82 A | 0.743 | **100%** | 33.9 |
| `M2_bpL21L_Links102_1s_small_preOnly` (`1,500` anchors, Gen 4 `Links102`, GNINA `-11.20 / 0.880`) | 0.652 (**0.682** / **-1.81**) | 0.451 | 0.497 | 0.384 | 0.496 | **0.77 A** | **0.859** | 80% | 25.0 |
| `M2_raw2h_RawDual_1s_small_preOnly` | 0.637 (0.617 / -1.29) | **0.556** | 0.540 | 0.244 | 0.494 | 1.80 A | 0.730 | **100%** | 29.4 |
| `Base_GP_Full` | 0.580 (0.445 / -1.17) | 0.478 | 0.592 | 0.310 | 0.490 | 1.76 A | 0.773 | **100%** | 22.4 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` | 0.611 (0.433 / -1.32) | 0.444 | 0.563 | 0.190 | 0.452 | 2.73 A | 0.741 | **100%** | 24.6 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly` | 0.551 (0.537 / -1.57) | 0.312 | 0.373 | 0.271 | 0.377 | 2.61 A | 0.755 | **100%** | **12.5** |

### 10b. Hard Target `9O0Z` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `1,500` pre-anchors, raw-`Z`)
Folders: `results/dse_9o0z_s1_1hzfix_all3/`, `results_dse_9o0z_s1_rawz/` (`mypc` 5-oracle audits)

| Arm (`9O0Z s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.597`, **`+0.084` over pre-fix `0.582` -> BEATS 2-Hop `0.645`!!**) | 0.702 (0.469 / -0.98) | 0.576 | **0.858** (`pkt 0.723`) | **0.526** | **0.666** | 2.82 A | 0.765 | 80% | 13.3 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `1hZ` + Pairformer `40->10` screen**; `atR8 = 0.532`, also beats 2-Hop `0.645`!) | **0.747** (0.532 / -1.26) | **0.603** | 0.740 (`pkt 0.616`) | 0.512 | **0.650** | 3.56 A | 0.739 | **100%** | 17.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` direct 2-hop `1s`**, zero PF-BP; `atR8 = 0.580`) | **0.747** (0.617 / **-1.55**) | 0.487 | 0.819 (`pkt 0.637`) | **0.526** | 0.645 | 3.23 A | **0.820** | 60% | **12.8** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, zero Pairformer; **`atR8 = 0.613`**, **`+0.114` over pre-fix `0.526`!!**) | 0.700 (**0.662** / -1.26) | 0.577 | 0.841 (`pkt 0.686`) | 0.443 | **0.640** | 4.11 A | 0.759 | **100%** | 32.9 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, pre-cliff-fix `96.5%` null-space bug; `atR8 = 0.523`) | 0.694 (0.579 / -1.33) | 0.457 | 0.789 (`pkt 0.648`) | 0.389 | 0.582 | 3.06 A | 0.770 | **100%** | 15.6 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, pre-cliff-fix `96.5%` null-space bug; `atR8 = 0.503`) | 0.647 (0.436 / -1.51) | 0.481 | 0.681 (`pkt 0.533`) | 0.294 | 0.526 | **2.64 A** | 0.750 | 80% | 21.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, **`n_ok = 69/170` mols folded (`68.1%` jitter)**; `atR8 = 0.507`, `100%` PB75, `16.8` MMFF!) | 0.650 (0.371 / -1.11) | 0.532 | 0.774 (`pkt 0.608`) | 0.450 | 0.601 | 2.98 A | 0.793 | **100%** | 16.8 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, **`n_ok = 90/170` (`53.1%` jitter)**; `atR8 = 0.443`, `100%` PB75) | 0.537 (0.398 / -0.74) | 0.404 | 0.529 (`pkt 0.432`) | 0.406 | 0.469 | 2.81 A | 0.687 | **100%** | 28.8 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, **`n_ok = 70/170` (`a045=0`, `51.4%` jitter -> Voronoi starvation!)**; `atR8 = 0.446`, **`-0.285` vs `screen 0.666`!**) | 0.440 (0.376 / -1.04) | 0.447 | 0.415 (`pkt 0.337`) | 0.221 | 0.381 | 5.68 A | 0.555 | **100%** | 28.8 |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `mypc`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` stitched screening!)**, `atR8 = 0.651` -> **NEW `9O0Z s=1` RECORD `+0.335` over unscreened `K=10` `0.369`, beats `K=40` `0.666` & `K=80` `0.597`!**) | **0.773** (0.570 / **-1.56**) | 0.496 | **0.893** (`pkt 0.740`) | **0.653** | **0.704** | 6.48 A | 0.707 | **100%** | 20.8 |
| `M2_1hZ_RawDual_1s_K80` (`R=17`, `mypc`, **CLIFF-FIXED `K_screen = 80 -> 10` (`8x` over-screening!)**, `atR8 = 0.586` -> **Goodhart rollover `-0.107` below `K=20` & `-0.069` below `K=40`!**) | 0.695 (0.630 / -1.36) | 0.407 | 0.768 (`pkt 0.667`) | 0.517 | 0.597 | 5.82 A | 0.687 | 80% | 22.7 |
| `M2_1hZ_RawDual_1s_K10_noScr` (`R=17`, `mypc`, **CLIFF-FIXED `K_screen = 10` FULL `170/170` folds, ZERO surrogate screening!** `atR8 = 0.432` -> **proves screening adds `+0.30`–`+0.34` by filtering discrete Voronoi decoding variance!**) | 0.552 (0.380 / -1.26) | 0.348 | 0.338 (`pkt 0.319`) | 0.237 | 0.369 | **1.62 A** | 0.765 | 80% | 23.1 |

### 10c. Hard Target `9O0Z` 3rd Seed Confirmation (`seed = 2`, `balanced`, `R=17` vs `atR8`, `1,499` pre-anchors, raw-`Z`)
Folders: `results/dse_9o0z_s2_rawz/`, `results/dse_9o0z_s2_1hzfix_all3/` (`DSE` -> `mypc` 5-oracle audits; completes **3-seed `9O0Z`**!)

| Arm (`9O0Z s=2`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, pre-fix pure 1-hop `1s`, zero Pairformer; `atR8 = 0.560`, **ALL-TIME `9O0Z` HIGH `+0.084`!**) | **0.789** (0.621 / -1.14) | **0.609** | **0.895** (`pkt 0.760`) | **0.624** | **0.729** | 1.99 A | 0.797 | **100%** | **15.3** |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 2-hop `1s`**; `atR8 = 0.643`) | 0.713 (**0.634** / -1.14) | 0.539 | 0.883 (`pkt 0.749`) | 0.590 | 0.681 | 2.71 A | **0.836** | **100%** | 18.5 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s` (`K=40`)**, zero Pairformer; `atR8 = 0.536`, beats `1hZScr` `0.613`, `K=20` `0.613`, & `msSat` `0.521`, `100%` PB75!) | 0.708 (0.434 / -0.82) | 0.590 | 0.839 (`pkt 0.698`) | 0.471 | **0.652** | 2.34 A | 0.764 | **100%** | 16.0 |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 20 -> 10`**, `atR8 = 0.622`, `pxOcc 81.7%` -> 3-seed `9O0Z`: `K=40` `0.649` beats `K=20` `0.632`!) | 0.586 (0.493 / -1.32) | 0.643 | 0.775 (`pkt 0.582`) | 0.447 | 0.613 | 4.53 A | 0.669 | **100%** | 15.7 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `1hZ` + Pairformer `40->10` screen**; `atR8 = 0.621`, tightest `1.18 A`, `100%` PB75, trails pure `1hZ 1s` `0.652`) | 0.632 (0.584 / **-1.22**) | 0.528 | 0.839 (`pkt 0.631`) | 0.452 | 0.613 | **1.18 A** | 0.812 | **100%** | 24.6 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**; `atR8 = 0.580`, `100%` PB75) | 0.561 (0.423 / -1.06) | 0.545 | 0.494 (`pkt 0.420`) | 0.483 | 0.521 | 6.50 A | 0.611 | **100%** | 19.9 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, `atR8 = 0.520`, `100%` PB75, `14.2` MMFF, `pxOcc 83.1%` -> matches screened `0.681`!) | 0.700 (0.528 / -0.74) | 0.505 | 0.856 (`pkt 0.705`) | **0.703** | **0.691** | 2.62 A | 0.709 | **100%** | **14.2** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, `atR8 = 0.524`, `pxOcc 90.2%`) | 0.541 (0.402 / -1.16) | 0.453 | 0.516 (`pkt 0.431`) | 0.440 | 0.488 | 2.20 A | 0.736 | 80% | 28.2 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `--propose-mode direct` ZERO screening**, `atR8 = 0.468`, `100%` PB75, `pxOcc 91.6%` -> `-0.232` vs screened `1hZ 1s 0.652`!) | 0.514 (0.480 / -0.31) | 0.409 | 0.510 (`pkt 0.434`) | 0.246 | 0.420 | 2.18 A | 0.764 | **100%** | 15.1 |

*3-seed `9O0Z` (`s=0,1,2`) summary:* **COMPLETE 3-seed cliff-fixed `9O0Z` (`s=0,1,2`):** pure trunk-free 1-Hop **`1hZ 1s` (`0.628, 0.666, 0.652`; mean `0.649`, SD `0.019`)** jumps `+0.057` over pre-fix `1hZ 1s` (`0.592`, SD `0.133`), beats 2-Hop `raw2hZ 1s` (`0.592, 0.645, 0.681`; mean `0.639`), beats Pairformer-screened `1hZScr 1s` (`0.571, 0.650, 0.613`; mean `0.611`, tight `1.18–3.56 A` & `100%` PB75), sweeps cliff-fixed `1hZ msSat` (`0.538, 0.640, 0.521`; mean `0.566`) **3/3 seeds (`+0.083`)**, and beats `Base_GP_Full` (`0.490`) by `+0.159`!

### 11. `21ER` `R = 17` Direct `SplitMRCCA` vs Zero-PCA `RawDual` vs `Base_GP_Full` (`balanced`, `s=0`, `1,498` pre-anchors, `--hop2-cap 512`)
Folder: `results/m2_21er_r17_split_raw_gp/`

| Arm (`21ER s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2h_RawDual_ms_small_preOnly` (`R=17`) | **0.882** (0.861 / -2.00) | **0.797** | **0.805** | **0.612** | **0.774** | **0.94 A** | **0.978** | **100%** | **26.1** | -10.46 / **0.951** |
| `Base_GP_Full` (`R=17`) | 0.832 (0.697 / -0.95) | 0.627 | 0.497 | 0.520 | 0.619 | 2.96 A | 0.956 | 100% | 27.7 | -10.55 / 0.911 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` (`R=17`) | 0.878 (0.739 / -1.58) | 0.522 | 0.374 | 0.381 | 0.539 | 0.99 A | 0.955 | 80% | 28.6 | **-11.20** / 0.896 |
| `M2_raw2h_RawDual_ms_small_preOnly_atR8` (`R=8`) | 0.846 (0.748 / -1.42) | 0.739 | 0.949 | 0.730 | 0.816 | 1.44 A | 0.967 | 100% | 21.5 | -10.40 / 0.950 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.721 (0.594 / -1.12) | 0.607 | 0.707 | 0.587 | 0.655 | 1.10 A | 0.954 | 80% | 26.7 | -9.86 / 0.877 |
| `Base_GP_Full_atR8` (`R=8`) | 0.803 (0.667 / -1.06) | 0.585 | 0.680 | 0.368 | 0.609 | 4.45 A | 0.922 | 80% | 31.6 | -10.52 / 0.941 |

### 12. `21ER` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `1,498` pre-anchors, `--hop2-cap 512` & raw-`Z`)
Folders: `results/m2_21er_s1_top3_r17/`, `results/m2_21er_s1_rawz_l40s/`

| Arm (`21ER s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **raw-`Z` Clean Alg B intrinsic `Z`-space**, zero PCA/whitening/PF-BP; `atR8 = 0.839`!) | 0.838 (**0.908** / **-1.87**) | 0.879 | **0.973** (`pkt 0.846`) | **0.685** | **0.844** | **0.60 A** | 0.989 | **100%** | 24.9 | -9.82 / **0.957** |
| `M2_bpL21_RawDual_1s_small_preOnly` (`R=17`, zero-PCA + BP + `1s`) | **0.854** (0.782 / -1.67) | 0.865 | 0.954 | 0.668 | 0.835 | 1.16 A | **1.000** | 80% | 22.6 | -10.94 / 0.883 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` direct 2-hop `1s`**; `atR8 = 0.665`) | 0.815 (0.680 / -0.98) | 0.778 | 0.955 (`pkt 0.826`) | 0.607 | 0.789 | 5.51 A | 0.744 | **100%** | 17.0 | -8.04 / 0.859 |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly` (`R=17`) | 0.837 (0.898 / -1.80) | **0.931** | 0.779 | 0.604 | 0.788 | 0.91 A | 0.922 | **100%** | 28.0 | -10.70 / 0.948 |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`) | 0.760 (0.603 / -0.99) | 0.625 | 0.852 | 0.608 | 0.711 | 1.92 A | 0.919 | **100%** | 20.9 | -9.06 / 0.946 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `mypc`, **cliff-fixed 1-hop grad + Pairformer `40->10` screen**, `atR8 = 0.649`; **`+0.051` over cliff-fixed `1hZ 1s`!**) | 0.783 (0.640 / -0.94) | 0.734 | 0.941 (`pkt 0.753`) | 0.518 | 0.744 | 2.29 A | 0.933 | **100%** | 19.0 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` pure 1-hop `1s`**, pre-fix, zero Pairformer; `atR8 = 0.653`) | 0.822 (0.721 / -1.00) | 0.695 | 0.926 (`pkt 0.831`) | 0.383 | 0.707 | 1.45 A | 0.967 | **100%** | **13.2** | **-11.27** / 0.942 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `mypc`, **cliff-fixed `a>=1` pure 1-hop `1s` (`K=40`)**, `atR8 = 0.671`, `PJ 0.989` -> **wins `K_screen` sweep on `21ER s=1`: `K=10 0.616 -> K=20 0.671 -> K=40 0.693`!**) | 0.804 (0.712 / -1.18) | 0.750 | 0.821 (`pkt 0.673`) | 0.396 | 0.693 | 1.16 A | 0.989 | 80% | 14.3 | — |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` screen)**, `atR8 = 0.606`, `pxOcc 74.3%`, `Top-3 = 0.721`, `BCov3.5 = 0.389`, `Div = 0.734` -> `+0.055` over `K=10`, `-0.022` below `K=40 0.693`!) | 0.757 (0.556 / -0.72) | 0.513 | 0.865 (`pkt 0.772`) | 0.548 | 0.671 | 1.30 A | 0.978 | **100%** | 23.6 | — |
| `M2_1hZ_RawDual_1s_K10_noScr` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 10` FULL `170/170` folds, ZERO surrogate screening**, `atR8 = 0.633`, `pxOcc 70.4%`, `BCov3.5 = 0.322` -> `-0.077` below `K=40 0.693`!) | 0.694 (0.545 / -0.61) | 0.485 | 0.763 (`pkt 0.626`) | 0.523 | 0.616 | 1.20 A | 0.919 | 80% | 17.6 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `mypc`, **cliff-fixed `a>=1` pure 1-hop `msSat`**, `ms_active=1.0`, `atR8 = 0.582`) | 0.776 (0.718 / -1.55) | 0.716 | 0.803 (`pkt 0.646`) | 0.407 | 0.675 | 1.04 A | 0.966 | **100%** | 22.9 | — |
| `M2_bpL21_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.805 (0.754 / -1.06) | 0.762 | 0.631 | 0.537 | 0.684 | 1.97 A | 0.856 | 100% | 40.0 | -10.12 / 0.842 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.713 (0.610 / -1.12) | 0.553 | 0.798 | 0.562 | 0.656 | 2.04 A | 0.933 | 100% | 34.0 | -9.07 / 0.921 |
| `M2_bpL21_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.716 (0.441 / -0.82) | 0.484 | 0.859 | 0.538 | 0.649 | 1.06 A | 0.965 | 100% | 24.4 | -8.93 / 0.909 |

### 12b. `21ER` 3rd-Seed Confirmation (`seed = 2`, `balanced`, `R=17` vs `atR8`, `1,498` pre-anchors, raw-`Z`)
Folders: `results/m2_21er_s2_1hzfix_all3_v100/` (CLIFF-FIXED `n=1,498`, HPC `gpuv100`, completes **3-seed cliff-fixed `21ER`!**), `results/m2_21er_s2_rawz_l40s/` (pre-fix)

| Arm (`21ER s=2`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.696`, `pxOcc 70.0%` -> beats pre-fix `1hZ 1s 0.688` & 2-Hop `0.562` by `+0.159`!) | **0.842** (**0.778** / **-1.66**) | **0.648** | 0.904 (`pkt 0.800`) | 0.490 | **0.721** | **1.04 A** | **0.966** | **100%** | **15.9** | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `a>=1` pure 1-hop `1s` (`K=40`)**, zero Pairformer; `atR8 = 0.638`, `pxOcc 74.5%`, **`Top-3 = 0.744`**, `BCov3.5 = 0.389`, `Succ = 1.00`, `Div = 0.667` -> **CRUSHES `msSat 0.621` (`+0.093`) & `1hZScr 0.511` (`+0.203`)! 3-seed cliff-fixed `21ER` `1hZ 1s` mean = `0.753` vs `msSat 0.643` (`3/3` seeds, `+0.110`), `1hZScr 0.667`, & 2-Hop `0.715`!!**) | 0.770 (0.703 / -1.35) | 0.552 | **0.928** (`pkt 0.735`) | **0.608** | **0.714** | 1.34 A | 0.963 | **100%** | 25.4 | -8.75 / 0.852 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, `atR8 = 0.573`, `pxOcc 75.2%`, `Succ = 1.00` — loses `3/3` seeds on `21ER` to `1s`!) | 0.781 (0.764 / -1.33) | 0.479 | 0.853 (`pkt 0.779`) | 0.372 | 0.621 | 1.33 A | 0.911 | **100%** | 19.3 | **-11.05** / **0.963** |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `atR8 = 0.567`, `pxOcc 69.7%`, `Top-3 = 0.586`, `Succ = 1.00` — trails pure `1hZ 1s 0.714` by `-0.203`!) | 0.761 (0.746 / -1.66) | 0.424 | 0.579 (`pkt 0.487`) | 0.282 | 0.511 | 2.59 A | 0.850 | **100%** | 21.4 | -10.09 / 0.947 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix **raw-`Z` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.604`, beats both 2-hop arms by `+0.126–0.156`!) | 0.679 (0.662 / -0.73) | 0.646 | **0.935** (`pkt 0.805`) | **0.491** | 0.688 | 1.83 A | 0.944 | 80% | 17.6 | **-9.83** / 0.820 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `atR8 = 0.595`) | 0.719 (0.543 / -1.30) | 0.391 | 0.698 (`pkt 0.594`) | 0.439 | 0.562 | 1.72 A | 0.933 | **100%** | 18.1 | -9.59 / **0.959** |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, `atR8 = 0.615`) | **0.776** (**0.735** / **-1.35**) | 0.427 | 0.571 (`pkt 0.482`) | 0.355 | 0.532 | **1.26 A** | **0.955** | **100%** | 21.0 | -9.68 / 0.875 |

### 13. `21ER` `R = 17` Zero-PCA Head-to-Head (`balanced`, `s=0`, `1,498` pre-anchors)
Folders: `results/m2_21er_nopca_1s_r17/`, `results/m2_21er_s0_bpl21_links102_10k_r17/`

| Arm (`21ER s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `a>=1` pure 1-hop `1s` (`n=1,498`, `K=40`)**, zero Pairformer; `atR8 = 0.674`, `pxOcc 75.7%` -> **CRUSHES `msSat` `0.632` by `+0.219`, `Base_GP_Full` `0.619` by `+0.232`, `K=20 0.737` by `+0.114`, & 2-Hop `raw2hZ 1s` `0.794` by `+0.057`!!**) | 0.847 (0.728 / -1.43) | 0.865 | 0.946 (`pkt 0.825`) | 0.744 | **0.851** | 0.72 A | 0.989 | **100%** | 22.9 | -10.51 / 0.900 |
| `M2_1hZ_RawDual_1s_K20` (`R=17`, `DSE`, **CLIFF-FIXED `K_screen = 20 -> 10` (`2x` screen)**, `atR8 = 0.658`, `pxOcc 82.9%`, `BCov3.5 = 0.478`, `Succ = 1.00`, `QED = 0.72` -> `-0.114` below `K=40 0.851`, making **`K=40 > K=20` on 6/8 runs & 4/4 proteins (`0.662 vs 0.625`)**!) | 0.814 (0.682 / -1.38) | 0.699 | 0.879 (`pkt 0.754`) | 0.559 | 0.737 | 0.77 A | 0.967 | 80% | 27.4 | — |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `atR8 = 0.728`, `pxOcc 82.1%` -> `+0.113` over `msSat`, `+0.126` over `Base_GP_Full`!) | 0.851 (0.759 / -1.81) | 0.759 | 0.773 (`pkt 0.745`) | 0.595 | **0.745** | 0.72 A | 0.989 | **100%** | 27.2 | -10.15 / 0.945 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `HPC`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat` (`n=1,498`)**, `atR8 = 0.636`, `pxOcc 72.5%` — trails `1s 0.851` by `-0.219`!) | 0.783 (0.674 / -1.02) | 0.514 | 0.646 (`pkt 0.547`) | 0.583 | 0.632 | 3.26 A | 0.933 | **100%** | 25.9 | -9.56 / 0.944 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, pre-cliff-fix `n=1,498` paired vs `NNLin`/`NNMLP`, zero Pairformer; `atR8 = 0.761`) | **0.885** (0.853 / -1.92) | 0.888 | 0.958 (`pkt 0.883`) | **0.843** | **0.893** | 0.50 A | 0.955 | **100%** | 28.4 | — |
| `M2_1hZ_NNLin_msSat_small_preOnly` (`R=17`, `DSE`, `n=998` paired 24-step `msSat` `nn.Linear` + AdamW; `atR8 = 0.731`) | 0.865 (0.766 / -1.49) | **0.934** | 0.821 (`pkt 0.754`) | 0.744 | 0.841 | **0.34 A** | 0.989 | **100%** | 23.5 | — |
| `M2_1hZ_NNMLP_1s_small_preOnly` (`R=17`, `DSE`, `n=1,498` paired 2-layer GELU MLP + AdamW; `atR8 = 0.681`) | 0.827 (0.696 / -1.31) | 0.847 | 0.929 (`pkt 0.820`) | 0.753 | 0.839 | 0.56 A | **1.000** | **100%** | 46.5 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, `n=998` paired **pure 1-hop `msSat`**, zero Pairformer; `atR8 = 0.771`, matches `raw2hZ msBS` `0.806`!) | 0.814 (0.656 / -1.37) | 0.841 | 0.935 (`pkt 0.806`) | 0.627 | 0.804 | 1.76 A | 0.887 | **100%** | 23.3 | — |
| `M2_1hZ_NNMLP_msSat_small_preOnly` (`R=17`, `DSE`, `n=998` paired 2-layer GELU MLP + 24-step `msSat`; `atR8 = 0.673` -> **nonlinear MLP collapses `-0.196` under 24-step ascent!**) | 0.825 (0.765 / -1.55) | 0.647 | 0.635 (`pkt 0.551`) | 0.467 | 0.643 | 0.72 A | 0.966 | 80% | 23.5 | — |
| `M2_raw2hZ_NNMLP_1s_small_preOnly` (`R=17`, HPC `n=1,498` 2-hop MLP + AdamW; `atR8 = 0.760`, trails `raw2hZ RawDual` `0.794–0.806`) | 0.844 (0.656 / -1.28) | 0.800 | 0.870 (`pkt 0.756`) | 0.591 | 0.776 | 2.43 A | 0.966 | **100%** | 27.9 | -10.37 / 0.909 |
| `M2_1hZ_NNLin_1s_small_preOnly` (`R=17`, HPC `n=1,498` plain `nn.Linear` + AdamW; `atR8 = 0.685`) | 0.864 (0.753 / -1.37) | 0.704 | 0.890 (`pkt 0.800`) | 0.447 | 0.726 | 1.84 A | **1.000** | **100%** | 20.9 | -11.41 / 0.919 |
| `M2_1hZ_NNMLP_1s_small_preOnly` (`R=17`, HPC `n=1,498` 2-layer GELU MLP + AdamW; `atR8 = 0.737`) | 0.869 (0.745 / -1.68) | 0.823 | 0.750 (`pkt 0.704`) | 0.380 | 0.706 | 0.52 A | **1.000** | **100%** | 18.0 | -10.08 / 0.854 |
| `M2_1hZ_NNLin_1s_small_preOnly` (`R=17`, `DSE`, `n=1,498` paired `nn.Linear` + AdamW; `atR8 = 0.559`) | 0.829 (0.741 / -1.41) | 0.572 | 0.540 (`pkt 0.492`) | 0.600 | 0.635 | 3.34 A | 0.789 | 40% | 46.1 | — |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`) | 0.834 (0.855 / -2.07) | **0.921** | 0.970 | 0.841 | 0.891 | 0.51 A | 0.989 | **100%** | 23.0 | -10.12 / 0.933 |
| `M2_bpL21_RawDual_1s_small_preOnly` (`R=17`) | 0.849 (**0.911** / -2.02) | 0.919 | **0.976** | 0.731 | 0.869 | **0.35 A** | **1.000** | **100%** | **12.9** | -11.50 / **0.952** |
| `M2_raw2h_RawDual_msMN_small_preOnly` (`R=17`, legacy radial `msMP`, `atR8 = 0.618`) | **0.878** (0.800 / -1.53) | 0.743 | 0.924 | 0.701 | 0.811 | 1.41 A | **1.000** | **100%** | 31.0 | -11.80 / **0.958** |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **raw-`Z` Clean Alg B intrinsic `Z`-space**, zero PCA/whitening; `atR8 = 0.762`) | 0.869 (0.754 / -1.47) | 0.855 | 0.798 (`pkt 0.742`) | 0.703 | **0.806** | **0.36 A** | **1.000** | **100%** | 36.8 | -10.84 / 0.948 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` direct 2-hop `1s`**, zero PCA/whitening; `atR8 = 0.733`) | 0.849 (0.793 / -1.85) | 0.820 | **0.968** (`pkt 0.874`) | 0.537 | 0.794 | 0.51 A | **1.000** | **100%** | 31.4 | -9.81 / **0.983** |
| `M2_bpL21M_FixedMRCCA_1s_small_preOnly` (`10.5k`, `R=17`, `FixedMultiRidgeCCA`) | 0.820 (0.793 / -1.65) | 0.828 | 0.910 | 0.569 | 0.782 | 1.05 A | 0.978 | **100%** | 25.3 | -10.53 / 0.864 |
| `M2_bpL21L_Links102_1s_small_preOnly` (`10.5k`, `R=17`) | 0.825 (0.761 / -1.40) | 0.583 | 0.931 | 0.682 | 0.755 | 1.00 A | 0.966 | **100%** | 24.8 | -10.53 / 0.877 |
| `M2_1hMR_RawDual_msMP_small_preOnly` (`DSE`, **1-hop COATI->G_post**, zero Pairformer, `atR8 = 0.653`) | 0.828 (0.743 / -1.34) | 0.814 | 0.464 (`pkt 0.425`) | 0.707 | 0.703 | 1.02 A | 0.966 | **100%** | 22.3 | — |
| `M2_1hMR_RawDual_1s_small_preOnly` (`DSE`, **1-hop COATI->G_post**, zero Pairformer, `atR8 = 0.611`) | 0.807 (0.711 / -1.17) | 0.688 | 0.795 (`pkt 0.680`) | 0.514 | 0.701 | 1.55 A | 0.978 | **100%** | **13.7** | — |
| `M2_bpML3_RawDual_1s_small_preOnly` (`R=17`) | **0.850** (0.713 / -1.40) | 0.561 | 0.652 | 0.565 | 0.657 | 1.69 A | 0.944 | **100%** | 22.6 | **-11.92** / 0.923 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO 40->10 screening!**, beats `Base_GP_Full` `0.619`!) | 0.789 (0.539 / -1.02) | 0.628 | 0.692 (`pkt 0.580`) | 0.531 | 0.660 | 1.87 A | 0.889 | 80% | 26.2 | -9.63 / 0.781 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO screening!**, `atR8 = 0.516`) | 0.803 (0.477 / -0.94) | 0.742 | 0.484 (`pkt 0.413`) | 0.440 | 0.617 | 0.81 A | 0.966 | **100%** | 32.8 | -10.62 / 0.878 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO screening!**, `atR8 = 0.512`) | 0.799 (0.474 / -0.66) | 0.680 | 0.464 (`pkt 0.364`) | 0.338 | 0.570 | 1.64 A | 0.956 | **100%** | 28.9 | -10.34 / 0.877 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, **`--propose-mode direct` ZERO screening!**, `atR8 = 0.563`) | 0.816 (0.535 / -0.88) | 0.475 | 0.418 (`pkt 0.359`) | 0.488 | 0.549 | 2.54 A | 0.944 | **100%** | 34.9 | -10.81 / 0.941 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` pure 1-hop `1s`**, zero Pairformer/PCA/whitening; `atR8 = 0.575`) | 0.816 (0.684 / -1.28) | 0.677 | 0.571 (`pkt 0.496`) | 0.517 | 0.645 | 1.35 A | 0.922 | **100%** | 29.3 | -10.67 / 0.905 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=170`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening!) | 0.723 (0.422 / -0.68) | 0.631 | 0.512 (`pkt 0.422`) | 0.504 | 0.592 | 1.34 A | 0.976 | **100%** | 35.4 | -9.67 / 0.853 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=170`, **`--propose-mode chain` 1-mol-at-a-time**, zero batch/screening!) | 0.779 (0.401 / -0.62) | 0.436 | 0.527 (`pkt 0.412`) | 0.448 | 0.548 | 1.98 A | 0.965 | **100%** | 26.5 | -10.56 / 0.899 |
| `M2_bpL21_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.843 (0.885 / -1.61) | 0.885 | 0.976 | 0.715 | 0.855 | 0.69 A | 1.000 | 100% | 12.8 | -11.51 / 0.951 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.820 (0.628 / -1.21) | 0.706 | 0.825 | 0.647 | 0.750 | 0.86 A | 0.967 | 80% | 27.9 | -10.28 / 0.936 |
| `M2_bpL21L_Links102_1s_small_preOnly_atR8` (`10.5k`, `R=8`) | 0.790 (0.588 / -1.11) | 0.538 | 0.766 | 0.616 | 0.677 | 2.11 A | 0.944 | 80% | 33.7 | -10.37 / 0.948 |
| `M2_bpML3_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.805 (0.608 / -1.17) | 0.639 | 0.521 | 0.542 | 0.626 | 2.22 A | 0.966 | 100% | 25.0 | -10.75 / 0.853 |

### 14. Hard Target `2P15` 4-Arm Head-to-Head (`balanced`, `R=17` vs `atR8`, `s=0`, `1,500` pre-anchors, cliff-fixed raw-`Z` vs `Base_GP_Full`)
Folders: `results/m2_2p15_s0_1hzfix_raw2hz_v100/` (**CLIFF-FIXED valid `n=1,498`**, HPC `gpuv100`), `results/m2_2p15_s0_gp_r17/`, `results/m2_2p15_s0_raw1s_r17/`, `results/m2_2p15_s0_bpl21raw1s_r17/`, `results/m2_2p15_s0_bpl21rawms_r17/`

| Arm (`2P15 s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **NOTE: `n_pre = 0` online-only due to `anchors_2p15_300` path typo — excluded from `preOnly` comparisons!** `atR8 = 0.676`) | 0.848 (0.729 / **-1.73**) | 0.693 | 0.784 (`pkt 0.749`) | **0.662** | **0.746** | **0.32 A** | 0.867 | **100%** | 36.9 | -11.03 / **0.967** |
| `Base_GP_Full` (`R=17`) | 0.764 (0.790 / -1.48) | **0.738** | 0.721 | 0.416 | **0.660** | 0.51 A | 0.795 | **100%** | 28.4 | **-12.62** / 0.960 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `n=1,498`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `scr_oof_rho = 0.692 vs 0.518 (+0.174!)`, `atR8 = 0.607`, `pxOcc 96.8%`, `QED 0.79` -> **BEATS 2-Hop `raw2hZ 1s` `0.583` by `+0.061`, `1hZ 1s` `0.548` by `+0.096`, & `msSat` `0.514` by `+0.130`!!**) | 0.726 (**0.805** / -1.21) | 0.670 | 0.754 (`pkt 0.634`) | 0.427 | **0.644** | **0.41 A** | 0.775 | **100%** | **13.3** | — |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`) | 0.713 (0.595 / -1.06) | 0.592 | **0.787** | 0.421 | 0.628 | 0.44 A | 0.822 | **100%** | 19.4 | -10.82 / 0.954 |
| `M2_bpL21_RawDual_1s_small_preOnly` (`R=17`) | **0.861** (0.754 / -1.68) | 0.642 | 0.379 | 0.587 | 0.618 | 0.59 A | **0.883** | **100%** | 31.0 | -10.87 / 0.961 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `n=1,498`, **CLIFF-FIXED valid paired 2-hop `1s`**, `atR8 = 0.470`, `pxOcc 90.2%`) | 0.753 (0.780 / -1.34) | 0.557 | 0.635 (`pkt 0.553`) | 0.387 | 0.583 | 1.30 A | 0.762 | **100%** | 31.3 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `n=1,498`, **CLIFF-FIXED valid pure 1-hop `1s`**, `atR8 = 0.548`, `pxOcc 93.6%` — beats `msSat 0.514`!) | 0.660 (0.531 / -1.04) | 0.550 | 0.617 (`pkt 0.522`) | 0.365 | 0.548 | 0.71 A | 0.831 | **100%** | 23.9 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `n=1,498`, **CLIFF-FIXED valid pure 1-hop `msSat`**, `atR8 = 0.429`, `pxOcc 85.1%`) | 0.682 (0.419 / -1.01) | 0.500 | 0.595 (`pkt 0.551`) | 0.278 | 0.514 | 2.69 A | 0.786 | **100%** | 34.4 | — |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` direct 2-hop `1s`**; **`n_pre = 0` online-only due to `anchors_2p15_300` path typo!**, `atR8 = 0.599`) | 0.746 (0.708 / -1.32) | **0.749** | 0.537 (`pkt 0.516`) | 0.357 | 0.597 | **0.30 A** | 0.786 | 80% | 16.3 | -9.40 / 0.887 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **raw-`Z` Clean Alg B `msBS`**; **`n_pre = 0` online-only due to `anchors_2p15_300` path typo!**, `atR8 = 0.595`) | 0.698 (0.559 / -1.56) | 0.675 | 0.561 (`pkt 0.513`) | 0.437 | 0.593 | 0.63 A | 0.818 | 60% | 37.5 | -11.06 / 0.938 |
| `M2_bpL21L_Links102_1s_small_preOnly` (`R=17`, Gen 4 `Links102`, `1,500` anchors) | 0.748 (0.758 / -1.33) | 0.550 | 0.658 | 0.363 | 0.580 | **0.42 A** | 0.810 | **100%** | **13.8** | -9.26 / 0.849 |
| `M2_bpML3M_FixedMRCCA_msSat_small_preOnly` (`R=17`, `FixedMultiRidgeCCA` PF-BP ML3 `msSat`) | 0.779 (0.534 / -0.90) | 0.519 | 0.538 | 0.418 | 0.564 | 0.88 A | 0.795 | 80% | 22.8 | -11.57 / **0.966** |
| `M2_bpL21_RawDual_ms_small_preOnly` (`R=17`) | 0.735 (0.606 / -1.17) | 0.516 | 0.525 | 0.402 | 0.544 | 1.55 A | 0.796 | **100%** | 26.9 | -11.61 / 0.922 |
| `M2_bpL21_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.701 (0.549 / -1.26) | 0.537 | 0.534 | 0.459 | 0.558 | 1.73 A | 0.854 | 100% | 27.3 | -10.72 / 0.866 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.701 (0.557 / -0.88) | 0.523 | 0.547 | 0.336 | 0.527 | 0.41 A | 0.821 | 100% | 22.3 | -11.60 / 0.941 |
| `Base_GP_Full_atR8` (`R=8`) | 0.641 (0.558 / -0.89) | 0.559 | 0.509 | 0.290 | 0.500 | 0.45 A | 0.790 | 80% | 27.2 | -10.48 / 0.855 |
| `M2_bpL21_RawDual_ms_small_preOnly_atR8` (`R=8`) | 0.610 (0.580 / -1.10) | 0.420 | 0.497 | 0.308 | 0.459 | 1.35 A | 0.757 | 100% | 25.1 | -10.76 / 0.819 |

### 14b. Hard Target `2P15` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `997`/`1,497` pre-anchors, raw-`Z`)
Folders: `results/m2_2p15_s1_1hzfix_all3_v100/` (**CLIFF-FIXED `n=1,497`**, HPC `gpuv100`), `results/m2_2p15_s1_1hz_raw2hz_r17/` (pre-fix `n=997`, HPC `gpuv100` + chained GNINA)

| Arm (`2P15 s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` 2-hop `msBS`**; `atR8 = 0.761`, **ALL-TIME `2P15` RECORD!**) | **0.856** (0.698 / -1.45) | 0.764 | 0.843 (`pkt 0.788`) | **0.716** | **0.795** | **0.27 A** | **0.876** | **100%** | 20.7 | -10.64 / 0.906 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `scr_oof_rho = 0.693 vs 0.522 (+0.171!)`, `atR8 = 0.677`, `pxOcc 94.2%` -> **BEATS 2-Hop `raw2hZ 1s` `0.718` by `+0.048`, `1hZ msSat` `0.736` by `+0.030`, & pure `1hZ 1s` `0.504` by `+0.262`!!**) | 0.749 (0.804 / -1.26) | 0.784 | 0.848 (`pkt 0.730`) | 0.681 | **0.766** | 0.64 A | 0.811 | **100%** | **15.3** | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED pure 1-hop `msSat`**, `atR8 = 0.626`, `pxOcc 96.1%`, `0.29 A`!) | 0.700 (0.731 / **-1.60**) | **0.816** | **0.876** (`pkt 0.767`) | 0.552 | **0.736** | 0.29 A | 0.800 | **100%** | 18.0 | — |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` 2-hop `1s`**; `atR8 = 0.694`) | 0.730 (**0.816** / -1.34) | 0.753 | 0.878 (`pkt 0.710`) | 0.511 | 0.718 | 0.85 A | 0.772 | **100%** | 15.5 | -9.54 / **0.970** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, pre-fix `n=997`, pure 1-hop `msSat`; `atR8 = 0.510`) | 0.770 (0.667 / -1.52) | 0.765 | 0.835 (`pkt 0.707`) | 0.490 | 0.715 | 0.36 A | 0.832 | **100%** | 28.1 | -10.70 / 0.950 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix `n=997`, pure 1-hop `1s`; `atR8 = 0.572`) | 0.647 (0.552 / -1.16) | 0.574 | 0.682 (`pkt 0.578`) | 0.217 | 0.530 | 0.87 A | 0.820 | **100%** | 21.9 | **-10.85** / 0.912 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED pure 1-hop `1s`**, `atR8 = 0.505`, `pxOcc 90.1%`, `0.54 A` — stalled after R8 under `K=40` linear screening where `Δρ = +0.171`!) | 0.705 (0.585 / -1.15) | 0.551 | 0.483 (`pkt 0.374`) | 0.277 | 0.504 | 0.54 A | 0.833 | **100%** | 24.7 | — |

### 15. Hard Target `36EN` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `1,500` pre-anchors, pre-`Links102`)
Folder: `results/m2_36en_s1_all6_r17/`

| Arm (`36EN s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.456`, **`px_pkt_occ = 78.6%`**, **CRUSHES `Base_GP_Full` by `+0.115`!**) | **0.653** (**0.554** / -0.17) | **0.593** | **0.709** (`pkt 0.650`) | **0.361** | **0.579** | **1.58 A** | **0.847** | 60% | 21.9 | — |
| `Base_GP_Full` (`R=17`) | 0.632 (0.406 / -0.15) | 0.268 | 0.653 | 0.301 | 0.464 | 9.91 A | 0.338 | **100%** | 34.2 | **-9.27** / 0.805 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` (`79.9%` in-pocket from `4,500`-anchor bank!)**, `atR8 = 0.468`, `pxOcc 54.5%`, `100%` PB75 -> `+0.008` over unfiltered `0.455`!) | 0.594 (0.499 / -0.45) | 0.516 | 0.525 (`pkt 0.403`) | 0.217 | 0.463 | 7.48 A | 0.563 | **100%** | 29.9 | **-9.97** / **0.842** |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `A100`, **CLIFF-FIXED matched-`N=1,500` `in_pocket_soft20` (`79.9%` in-pocket from `4,500`-anchor bank!)**, `atR8 = 0.415`, `pxOcc 5.3%` -> ties unfiltered `0.443` (`+0.004`), **2-seed mean `0.448` vs unfiltered `0.478` -> DROP ALL ANCHOR FILTERING!**) | 0.568 (0.448 / -0.09) | 0.388 | 0.669 (`pkt 0.402`) | 0.162 | 0.447 | 18.50 A | 0.128 | 80% | 22.7 | -7.36 / 0.588 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` full `1,497`**, `atR8 = 0.415`, `100%` PB75, `23.1` MMFF; off-pocket bimodal drift `px_occ 22.4%`) | 0.548 (0.399 / **-0.59**) | 0.321 | 0.618 (`pkt 0.457`) | 0.336 | 0.455 | 13.85 A | 0.313 | **100%** | 23.1 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` full `1,497`**, `atR8 = 0.429`, `100%` PB75; off-pocket bimodal drift `px_occ 10.4%`) | 0.604 (0.527 / -0.17) | 0.298 | 0.662 (`pkt 0.435`) | 0.208 | 0.443 | 15.62 A | 0.270 | **100%** | 28.1 | — |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`) | 0.607 (0.554 / -0.37) | 0.314 | 0.524 | 0.330 | 0.444 | 12.46 A | 0.415 | **100%** | 20.3 | -8.65 / 0.517 |
| `M2_raw2h_RawDual_msMP_small_preOnly` (`R=17`, `DSE`, `atR8 = 0.433`, `+0.088` over `raw2h ms`!) | 0.532 (0.374 / -0.25) | 0.434 | 0.536 | 0.266 | 0.442 | 17.08 A | 0.115 | 80% | 18.0 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=620`**, `atR8 = 0.407`, `px_occ 5.0%` -> **hard-filtering hurt `-0.139` vs unfiltered `0.579`!**) | 0.635 (0.412 / -0.34) | 0.340 | 0.541 (`pkt 0.371`) | 0.243 | 0.440 | 12.77 A | 0.175 | 80% | 24.2 | — |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 2-hop `1s`**; `atR8 = 0.441`, `px_pkt_occ = 7.9%` off-pocket!) | 0.468 (0.454 / -0.45) | 0.396 | 0.675 (`pkt 0.424`) | 0.150 | 0.422 | 16.02 A | 0.273 | 80% | 42.6 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`w_off=0.10` weighted ridge + cliff-fix**, `n=1,497`, `atR8 = 0.306`, `px_occ 59.1%` -> downweighting hurt `-0.153` vs unweighted `0.579`!) | 0.603 (0.471 / -0.44) | 0.270 | 0.551 (`pkt 0.371`) | 0.279 | 0.426 | 7.76 A | 0.546 | 80% | 22.4 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **`w_off=0.10` weighted ridge + cliff-fix**, `n=1,497`, `atR8 = 0.320`, `px_occ 0.0%` drifted off-pocket!) | 0.581 (0.378 / -0.10) | 0.321 | 0.220 (`pkt 0.154`) | 0.137 | 0.314 | 19.00 A | 0.111 | **100%** | 27.5 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **`in_pocket_soft20` `n=620`**, `atR8 = 0.329`, `px_occ 24.5%` -> **hard-filtering collapsed `-0.225` vs unfiltered `0.579`!**) | 0.667 (0.434 / -0.16) | 0.215 | 0.454 (`pkt 0.264`) | 0.082 | 0.354 | 16.78 A | 0.240 | 80% | 16.2 | — |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly` (`R=17`) | 0.458 (0.362 / +0.05) | 0.269 | 0.493 | 0.246 | 0.367 | 10.94 A | 0.339 | **100%** | 16.1 | -6.80 / 0.473 |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly` (`R=17`) | 0.542 (0.389 / -0.31) | 0.239 | 0.430 | 0.224 | 0.359 | **7.52 A** | **0.677** | 40% | 31.0 | -8.92 / 0.451 |
| `M2_raw2h_RawDual_ms_small_preOnly` (`R=17`) | 0.544 (0.488 / -0.31) | 0.264 | 0.444 | 0.165 | 0.354 | 11.62 A | 0.372 | 60% | 27.8 | -8.21 / 0.586 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly` (`R=17`) | **0.727** (0.444 / +0.24) | 0.234 | 0.306 | 0.097 | 0.341 | 14.15 A | 0.285 | **100%** | **11.9** | -6.71 / **0.814** |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.628 (0.440 / +0.27) | 0.578 | 0.603 | 0.271 | 0.520 | 4.89 A | 0.700 | 100% | 33.8 | -9.22 / 0.677 |
| `M2_raw2h_RawDual_ms_small_preOnly_atR8` (`R=8`) | 0.495 (0.406 / -0.13) | 0.295 | 0.593 | 0.240 | 0.406 | 13.77 A | 0.320 | 80% | 26.9 | -9.14 / 0.653 |
| `M2_bpML3_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.500 (0.387 / -0.22) | 0.269 | 0.437 | 0.246 | 0.363 | 10.20 A | 0.454 | 40% | 30.7 | -8.58 / 0.612 |
| `M2_2hRev_SplitMRCCA_1s_small_preOnly_atR8` (`R=8`) | 0.420 (0.307 / -0.05) | 0.265 | 0.456 | 0.230 | 0.342 | 14.21 A | 0.175 | 80% | 19.2 | -7.89 / 0.510 |
| `M2_2hRev_SplitMRCCA_ms_small_preOnly_atR8` (`R=8`) | 0.706 (0.427 / +0.57) | 0.216 | 0.365 | 0.079 | 0.342 | 15.07 A | 0.296 | 100% | 12.1 | -6.69 / 0.833 |
| `Base_GP_Full_atR8` (`R=8`) | 0.417 (0.329 / -0.45) | 0.305 | 0.287 | 0.268 | 0.319 | 5.47 A | 0.660 | 100% | 36.7 | -6.77 / 0.494 |

### 15b. Hard Target `36EN` 3rd-Seed Confirmation (`seed = 2`, `balanced`, `R=17` vs `atR8`, `1,499` unfiltered pre-anchors, cliff-fixed)
Folder: `results/dse_36en_s2_1hzfix_1s_ms/` (`DSE` -> `mypc` 5-oracle audit; completes **3-seed unfiltered cliff-fixed `36EN`**, awaiting `4,500`-anchor matched-`N=1,500` in-pocket A100 runs!)

| Arm (`36EN s=2`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED unfiltered `1,499` `msSat`**, `atR8 = 0.439`, off-pocket `Cent 10.98 A`, `pxOcc 39.6%`) | **0.593** (0.382 / **-0.36**) | **0.605** | **0.524** (`pkt 0.373`) | **0.301** | **0.506** | 10.98 A | 0.446 | **100%** | **24.1** |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED unfiltered `1,499` `1s`**, `atR8 = 0.293`, `pxOcc 58.2%` — severely bimodal `67%` off-pocket anchor dilution!) | 0.345 (**0.537** / -0.21) | 0.201 | 0.410 (`pkt 0.241`) | 0.189 | 0.286 | **6.52 A** | **0.476** | **100%** | 25.5 |

*3-seed unfiltered `36EN` (`s=0,1,2`, `67%` off-pocket anchors) & `4,500`-anchor matched-`N=1,500` (`80%` in-pocket) falsification summary:* Unfiltered cliff-fixed `1hZ 1s` (`0.513, 0.443, 0.286`; mean `0.414`) vs `1hZ msSat` (`0.472, 0.455, 0.506`; mean `0.478`, off-pocket `Cent 8.5–13.9 A`, `pxOcc 22–40%`). **Decisive `3x`-mining falsification (`m2_36en_s0/s1_inpkt1500_fix_a100`, `80%` in-pocket, exact `N=1,500`):** `1hZ 1s` scored `0.448, 0.447` (mean `0.448`, `pxOcc 5–21%`) — **failing to beat unfiltered `N=1,500`** (`0.513, 0.443`; mean `0.478`) while `msSat` gained only `+0.029` (`0.522, 0.463`; mean `0.493` vs `0.464`). **Decision locked:** drop all anchor filtering/reweighting/extra-mining heuristics; report severely bimodal `36EN` honestly as a verified failure boundary of global linear stitching.

### 16. Hard Target `3ZME` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,500` pre-anchors — 6th Audited Protein)
Folders: `results/m2_3zme_s0_1hzfix_all4_l40s/`, `results/m2_3zme_s0_direct_v100/`, `results/m2_3zme_s0_bpml3m_fixmrcca_mssat_r17/`, `results/m2_3zme_s0_1hz_raw2hz_r17/`

| Arm (`3ZME s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, L40S, **CLIFF-FIXED 1-Hop grad + Pairformer `40->10` screen**; `atR8 = 0.681`, **NEW ALL-TIME `3ZME` RECORD!!** Beats 2-Hop `0.689`/`0.702` & `Base_GP_Full` `0.696`!) | 0.703 (0.646 / -1.12) | **0.667** | **0.876** (`pkt 0.745`) | 0.596 | **0.710** | 0.96 A | 0.926 | **100%** | 16.9 | — |
| `Base_GP_Full` (`R=17`, V100, paired online GP baseline, `atR8 = 0.672`, `pxOcc 98.5%` -> beaten by `1hZScr 1s` `0.710` at `0.96 A` & `16.9` MMFF!) | 0.729 (0.669 / -1.19) | 0.655 | 0.869 (`pkt 0.693`) | 0.531 | 0.696 | 1.90 A | 0.924 | **100%** | 22.4 | -7.47 / 0.650 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` direct 2-hop `1s`**, zero PF-BP/PCA/CCA/ms) | **0.791** (0.691 / -1.41) | 0.630 | 0.841 (`pkt 0.814`) | 0.547 | 0.702 | 0.79 A | 0.958 | **100%** | 23.5 | **-8.82** / 0.673 |
| `M2_bpML3M_FixedMRCCA_msSat_small_preOnly` (`R=17`) | 0.755 (**0.724** / **-1.45**) | 0.624 | 0.813 | 0.611 | 0.701 | 0.91 A | 0.942 | **100%** | 18.3 | -8.23 / 0.693 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, L40S paired 4-way control; `atR8 = 0.686`) | 0.728 (0.696 / -1.26) | 0.607 | 0.807 (`pkt 0.659`) | **0.614** | 0.689 | 1.96 A | 0.880 | **100%** | 17.1 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, V100, **CLIFF-FIXED `--propose-mode direct` ZERO screening!** `atR8 = 0.519`; **BEATS 2-Hop `direct` `0.596` by `+0.064` AND linear-screened `1hZ` `0.549` by `+0.111`!!**) | 0.664 (0.579 / -0.78) | 0.599 | 0.788 (`pkt 0.686`) | 0.589 | **0.660** | 2.03 A | 0.913 | 80% | **13.7** | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix raw-`Z` pure 1-hop `1s`, zero Pairformer; `100%` pkt occ!) | 0.676 (0.621 / -0.79) | 0.575 | 0.692 (`pkt 0.620`) | 0.462 | 0.601 | 0.80 A | 0.927 | **100%** | 26.0 | -8.48 / **0.876** |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, V100, **`--propose-mode direct` ZERO screening!** `atR8 = 0.621` -> **loses `-0.064` to 1-Hop `direct` once Pairformer screening is removed!**) | 0.578 (0.609 / -0.74) | 0.599 | 0.651 (`pkt 0.527`) | 0.554 | 0.596 | 1.07 A | 0.950 | 80% | 20.4 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, L40S, cliff-fixed pure 1-hop `1s` w/ COATI linear `40->10` screen; `atR8 = 0.467`, `PJ 1.000`, high strain `33.2` vs `direct` `13.7`!) | 0.664 (0.540 / -0.91) | 0.601 | 0.546 (`pkt 0.474`) | 0.386 | 0.549 | 1.97 A | **1.000** | **100%** | 33.2 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, L40S, cliff-fixed pure 1-hop `msSat`; `atR8 = 0.468`, tightest `0.63 A`) | 0.614 (0.632 / -0.88) | 0.504 | 0.530 (`pkt 0.429`) | 0.388 | 0.509 | **0.63 A** | 0.889 | 60% | 42.0 | — |
| `M2_bpML3M_FixedMRCCA_msSat_small_preOnly_atR8` (`R=8`) | 0.732 (0.679 / -1.05) | 0.674 | 0.757 | 0.560 | 0.681 | 0.91 A | 0.932 | 100% | 19.0 | -7.64 / 0.836 |
| `M2_raw2hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.713 (0.595 / -0.93) | 0.532 | 0.775 (`pkt 0.696`) | 0.466 | 0.621 | 1.95 A | 0.923 | 100% | 22.5 | -8.25 / 0.604 |
| `M2_1hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.618 (0.447 / -0.52) | 0.404 | 0.622 (`pkt 0.533`) | 0.379 | 0.506 | 2.76 A | 0.899 | 80% | 31.5 | -8.15 / 0.596 |

### 16a. Hard Target `3ZME` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `997`/`1,497` pre-anchors, raw-`Z`)
Folders: `results/m2_3zme_s1_1hzfix_all3_v100/` (CLIFF-FIXED `n=1,497`, HPC `gpuv100`), `results/m2_3zme_s1_1hz_raw2hz_r17/` (pre-fix `n=997`, HPC `gpuv100` + chained GNINA; completes **2-seed cliff-fixed `3ZME`**!)

| Arm (`3ZME s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `atR8 = 0.578`, `pxOcc 97.3%` -> **SHATTERS ALL `3ZME s=1` RECORDS BY `+0.118` (`0.585` vs 2-Hop `0.467`/`0.440`), `PJ 1.000`, `0.78 A`!!**) | 0.659 (0.566 / -1.22) | **0.608** | 0.504 (`pkt 0.458`) | **0.568** | **0.585** | **0.78 A** | **1.000** | **100%** | 19.6 | — |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED pure 1-hop `1s`**, zero Pairformer; **`atR8 = 0.608` (`19.6` MMFF, R9–R17 `K=40` linear Goodhart dip!)**, **`+0.129` over pre-fix `0.400`, beats 2-Hop `0.440` & `msSat` `0.473`**, `pxOcc 100.0%`!) | **0.693** (0.506 / -0.57) | 0.497 | **0.578** (`pkt 0.515`) | 0.347 | **0.529** | 1.98 A | 0.982 | **100%** | 25.5 | — |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `n=1,497`, **CLIFF-FIXED pure 1-hop `msSat`**, `atR8 = 0.457`, `pxOcc 91.6%`, **`+0.117` over pre-fix `0.356`**) | 0.568 (0.728 / -1.93) | 0.426 | 0.442 (`pkt 0.367`) | 0.456 | 0.473 | 3.28 A | 0.932 | **100%** | 36.9 | — |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` 2-hop `msBS`**; `atR8 = 0.425`) | 0.580 (**0.808** / **-2.18**) | 0.425 | 0.511 (`pkt 0.438`) | 0.350 | 0.467 | 2.06 A | 0.903 | **100%** | 57.1 | **-7.58** / 0.332 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` 2-hop `1s`**; `atR8 = 0.472`) | 0.697 (0.740 / -1.14) | 0.418 | 0.292 (`pkt 0.260`) | 0.354 | 0.440 | 1.89 A | 0.831 | **100%** | **15.5** | -7.22 / **0.606** |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` pure 1-hop `1s`**; `atR8 = 0.319`) | 0.539 (0.614 / -1.64) | 0.355 | 0.461 (`pkt 0.423`) | 0.244 | 0.400 | 2.52 A | 0.838 | 60% | 83.6 | -7.52 / 0.355 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, pre-fix `n=997`, **raw-`Z` pure 1-hop `msSat`**; `atR8 = 0.344`) | 0.518 (0.651 / -1.69) | 0.341 | 0.321 (`pkt 0.268`) | 0.242 | 0.356 | 1.69 A | 0.782 | 80% | 29.4 | -6.63 / 0.454 |

*2-seed cliff-fixed `3ZME` (`s=0,1`) summary:* **`1hZScr 1s` (`0.710, 0.585`; mean **`0.648`**, `100%` PB75, `0.78–0.96 A`, `PJ 0.926–1.000`)** sweeps BOTH seeds by `+0.077` over 2-Hop `raw2hZ 1s` (`0.571`) and `+0.109` over linear-screened `1hZ 1s` (`0.549, 0.529`; mean `0.539`). Cliff-fixed `1hZ 1s` beats `1hZ msSat` (`0.509, 0.473`; mean `0.491`) on **2/2 seeds (`+0.048`)** — and on `s=1`, `1hZ 1s` hit `atR8 = 0.608` before `K=40` linear Goodhart dipped R9–R17 to `0.529` (`K=20` test `31177913` queued!).

### 16b. Hard Target `4ZZN` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,500` vs `998` pre-anchors — 7th Audited Protein / 8th Cliff-Fixed Protein!)
Folders: `results/m2_4zzn_s0_1hzfix_all3_v100/` (CLIFF-FIXED `n=1,499`, HPC `gpuv100`), `results/m2_4zzn_s0_1hz_raw2hz_r17/` (`n=998`, pre-fix raw-`Z`), `results/m2_4zzn_s0_raw2h_msmn_r17/` (`n=1,500`, legacy `Y_space`)

| Arm (`4ZZN s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `n=1,499`, **CLIFF-FIXED `1hZ` grad + Pairformer `40->10` screen**, `atR8 = 0.673`, `pxOcc 93.5%`, `BCov3.5 = 0.336`, `Succ = 1.00`, `MMFF = 12.9` -> **PREDICTED A PRIORI BY THEOREM 3B (`Δρ = +0.155`)**: `+0.074` over `1hZ 1s 0.654` (`+0.127` Top-3: `0.713 vs 0.586`) with `100%` PB75 & lowest strain `12.9`!) | 0.787 (0.818 / -1.87) | **0.880** | 0.773 (`pkt 0.598`) | 0.473 | **0.728** | 0.97 A | 0.950 | **100%** | **12.9** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `n=1,499`, **CLIFF-FIXED pure 1-hop `msSat`**, `atR8 = 0.693`, `pxOcc 92.3%`, `BCov3.5 = 0.328`, `Succ = 1.00`, `PJ 1.000`, higher strain `19.7` vs `1hZScr 12.9`) | 0.796 (0.778 / -1.89) | 0.871 | 0.738 (`pkt 0.600`) | 0.502 | **0.727** | 0.85 A | **1.000** | **100%** | 19.7 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `n=1,499`, **CLIFF-FIXED pure 1-hop `1s`**, `atR8 = 0.615`, `pxOcc 98.9%`, `BCov3.5 = 0.296`, `Succ = 1.00`) | 0.694 (0.688 / -1.86) | 0.795 | 0.656 (`pkt 0.516`) | 0.472 | 0.654 | 1.86 A | 0.919 | 80% | 15.3 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, `n=998`, **raw-`Z` 2-hop `1s`**, `atR8 = 0.681`, **all-time `4ZZN` record!**) | **0.821** (**0.847** / **-2.39**) | 0.873 | 0.868 (`pkt 0.713`) | **0.631** | **0.798** | 0.47 A | 0.942 | **100%** | 17.0 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, `n=998`, **raw-`Z` 2-hop `msBS`**, **`atR8 = 0.769` at `0.49 A`!**) | 0.782 (0.831 / -1.87) | **0.892** | 0.871 (`pkt 0.659`) | 0.590 | 0.784 | 0.49 A | 0.927 | **100%** | 16.2 |
| `M2_raw2h_RawDual_msMN_small_preOnly` (`R=17`, `n=1,500`, legacy `Y_space`) | 0.804 (0.785 / -2.02) | 0.869 | **0.874** (`pkt 0.684`) | 0.572 | 0.780 | 0.52 A | 0.861 | **100%** | 16.1 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `n=998`, pre-cliff-fix raw-`Z` pure 1-hop `1s`; `atR8 = 0.537`) | 0.765 (0.734 / -1.52) | 0.845 | 0.670 (`pkt 0.545`) | 0.525 | 0.701 | **0.35 A** | **0.992** | **100%** | 19.6 |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`, `n=1,500`, legacy `Y_space`) | 0.734 (0.785 / -2.05) | 0.779 | 0.767 (`pkt 0.560`) | 0.445 | 0.681 | 0.61 A | 0.920 | **100%** | **14.9** |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `n=998`, pre-cliff-fix pure 1-hop `msSat` — froze before R8: `atR8 = 0.541`) | 0.697 (0.462 / -1.34) | 0.637 | 0.415 (`pkt 0.293`) | 0.415 | 0.541 | 1.80 A | 0.893 | **100%** | 26.2 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly_atR8` (`R=8`, `n=998`) | 0.773 (0.748 / -1.48) | 0.879 | 0.865 (`pkt 0.658`) | 0.558 | 0.769 | 0.49 A | 0.926 | **100%** | 17.0 |
| `M2_raw2h_RawDual_msMN_small_preOnly_atR8` (`R=8`, `n=1,500`) | 0.726 (0.535 / -1.39) | 0.826 | 0.847 (`pkt 0.607`) | 0.491 | 0.722 | 0.78 A | 0.883 | **100%** | 18.9 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`, `n=1,500`) | 0.710 (0.632 / -1.51) | 0.852 | 0.811 (`pkt 0.616`) | 0.478 | 0.713 | 0.61 A | 0.951 | **100%** | 19.7 |
| `M2_raw2hZ_RawDual_1s_small_preOnly_atR8` (`R=8`, `n=998`) | 0.724 (0.558 / -1.41) | 0.808 | 0.680 (`pkt 0.539`) | 0.513 | 0.681 | 1.19 A | 0.920 | **100%** | 22.0 |
| `M2_1hZ_RawDual_1s_small_preOnly_atR8` (`R=8`, `n=998`, pre-cliff-fix) | 0.684 (0.303 / -0.75) | 0.569 | 0.548 (`pkt 0.426`) | 0.347 | 0.537 | 0.81 A | 0.917 | **100%** | 23.8 |

### 16c. Hard Target `4ZZN` Multi-Seed Confirmation (`seed = 1`, `balanced`, `R=17` vs `atR8`, `997` pre-anchors, pre-cliff-fix raw-`Z`)
Folder: `results/m2_4zzn_s1_1hz_raw2hz_r17/` (`Boltz3s+PX` on HPC + `Chai/OF3/Pose` on `mypc`; completes **2-seed `4ZZN`**!)

| Arm (`4ZZN s=1`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, pre-fix pure 1-hop `msSat`, zero Pairformer; `atR8 = 0.680`, **beats both 2-hop arms on `s=1`!**) | 0.748 (0.768 / -1.20) | 0.831 | **0.793** (`pkt 0.608`) | 0.456 | **0.707** | **0.77 A** | 0.900 | **100%** | 25.0 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, pre-fix pure 1-hop `1s`, zero Pairformer; `atR8 = 0.685`, also beats both 2-hop arms!) | 0.728 (0.709 / -1.58) | 0.821 | 0.749 (`pkt 0.495`) | 0.515 | **0.703** | 1.35 A | 0.848 | **100%** | **18.8** |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, raw-`Z` 2-hop `1s`; `atR8 = 0.707` at `0.80 A`) | **0.769** (**0.777** / **-1.88**) | **0.889** | 0.460 (`pkt 0.296`) | **0.597** | 0.679 | 0.79 A | **0.952** | **100%** | 30.4 |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, raw-`Z` 2-hop `msBS`; `atR8 = 0.650`) | 0.685 (0.705 / -1.72) | 0.657 | 0.746 (`pkt 0.474`) | 0.372 | 0.615 | 2.85 A | 0.900 | 80% | 21.8 |

*2-seed `4ZZN` (`s=0,1`, pre-cliff-fix) summary:* Split `1–1`: 2-Hop `raw2hZ 1s` won `s=0` (`0.798 vs 0.701`), while pure 1-Hop (`1hZ msSat 0.707`, `1hZ 1s 0.703`, both `100%` PB75) swept both 2-Hop arms (`0.679 / 0.615`) on `s=1`. 2-seed means: `raw2hZ 1s = 0.739`, `1hZ 1s = 0.702`, `raw2hZ msBS = 0.700`.

### 16d. Strictly Held-Out 8th Protein: DBMol Target `2IOK` (`balanced`, `R=17` vs `atR8`, `s=0`, `1,498` pre-anchors, ZERO Pairformer Trunks!)
Folder: `results/m2_2iok_s0_1hzfix_v100/` (HPC `gpuv100`, strictly out-of-sample cliff-fix validation — `2IOK` was never used to diagnose/tune `lam_floor`, and ran with **zero Pairformer trunk files**!)

| Arm (`2IOK s=0`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **CLIFF-FIXED `a>=1` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.442`, **`+0.132` R8->R17**, `pxOcc 88.8%` -> **extends `1s > msSat` to 6/6 independent proteins (`p = 0.031`)!!**) | 0.622 (0.562 / -0.79) | **0.714** | 0.437 (`pkt 0.392`) | **0.525** | **0.574** | 1.15 A | **0.883** | **100%** | 36.1 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, zero Pairformer; `atR8 = 0.508`, `pxOcc 95.1%`) | **0.703** (**0.612** / **-1.25**) | 0.627 | **0.551** (`pkt 0.491`) | 0.347 | 0.557 | **0.97 A** | 0.869 | **100%** | **19.2** |
| `M2_1hZ_RawDual_msSat_small_preOnly_atR8` (`R=8`) | 0.640 (0.502 / -0.94) | 0.576 | 0.370 (`pkt 0.296`) | 0.448 | 0.508 | 1.90 A | 0.798 | **100%** | 28.1 |
| `M2_1hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.498 (0.488 / -1.04) | 0.525 | 0.438 (`pkt 0.389`) | 0.305 | 0.442 | 2.89 A | 0.761 | 80% | 37.3 |

### 17. Hard Target `9THT` Held-Out Unseen Objective = `affinity` (`R=17` vs `atR8`, `s=0`, `1,498` pre-anchors, frozen `preOnly`)
Folders (`mypc`): `results_m2_9tht_s0_aff_raw2h_1s_msmp_r17/`, `results_m2_9tht_s0_aff_rawz_r17/`

| Arm (`9THT s=0`, `--objective affinity`) | BZ3s ipSAE (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_raw2hZ_RawDual_msBS_small_preOnly` (`R=17`, **raw-`Z` + Clean Alg B intrinsic ascent**, `atR8 = 0.548`) | **0.572** (0.606 / -1.42) | **0.584** | **0.744** | **0.356** | **0.564** | **1.09 A** | **0.957** | **100%** | 37.8 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `1s`**, zero Pairformer; `atR8 = 0.495`, `pxOcc 82.6%` -> **`+0.072` over pre-fix `0.424` (`10x` tighter `1.34 A` vs `13.10 A`!), beats `msSat 0.439`, `1hZScr 0.395`, & 2-Hop `raw2hZ 1s 0.456`!!**) | 0.501 (0.529 / -1.31) | 0.495 | 0.670 (`pkt 0.548`) | 0.316 | **0.496** | 1.34 A | 0.816 | 80% | 23.0 |
| `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` 2-hop `1s`**) | 0.368 (**0.842** / **-2.09**) | 0.553 | 0.729 | 0.173 | 0.456 | 4.95 A | 0.588 | **100%** | 32.5 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `a>=1` pure 1-hop `msSat`**, `atR8 = 0.408`, `pxOcc 68.0%`) | 0.473 (0.510 / -1.04) | 0.510 | 0.534 (`pkt 0.410`) | 0.238 | 0.439 | 2.35 A | 0.610 | 80% | 38.2 |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **CLIFF-FIXED `1hZ` + Pairformer `40->10` screen**, `atR8 = 0.408`, `pxOcc 59.7%` — off-pocket, confirms zero PF-screen gain on bimodal `9THT`) | 0.361 (0.602 / -1.35) | 0.471 | 0.643 (`pkt 0.428`) | 0.103 | 0.395 | 10.24 A | 0.395 | **100%** | 23.2 |
| `M2_1hZ_RawDual_msSat_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 1-hop `msSat`**, `atR8 = 0.544`, `0.93 A`!) | 0.475 (0.601 / -1.35) | 0.368 | 0.709 (`pkt 0.540`) | 0.213 | 0.441 | 9.78 A | 0.301 | **100%** | 30.7 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, `DSE`, **raw-`Z` 1-hop `1s`**, `atR8 = 0.396`) | 0.451 (0.583 / -1.07) | 0.517 | 0.590 (`pkt 0.434`) | 0.173 | 0.433 | 7.97 A | 0.545 | **100%** | 39.6 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **raw-`Z` 1-hop zero Pairformer**) | 0.496 (0.600 / -1.29) | 0.509 | 0.551 | 0.139 | 0.424 | 13.10 A | 0.276 | **100%** | **20.8** |
| `M2_raw2h_RawDual_1s_small_preOnly` (`R=17`, legacy `Y_space`) | 0.471 (0.545 / -1.01) | 0.435 | 0.530 | 0.232 | 0.417 | 6.53 A | 0.729 | **100%** | 30.2 |
| `M2_raw2h_RawDual_msMP_small_preOnly` (`R=17`, legacy `Y_space` + radial `msMP`) | 0.405 (0.603 / -1.49) | 0.461 | 0.558 | 0.175 | 0.400 | 1.64 A | 0.805 | **100%** | 48.5 |
| `M2_raw2h_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.437 (0.491 / -0.87) | 0.442 | 0.615 | 0.356 | 0.463 | 10.03 A | 0.476 | **100%** | 26.8 |

### 18. Decoder-Agnostic Generalization (`21ER s=0`, `balanced`, `R=17` vs `atR8`, `998` pre-anchors, raw-`Z` ZERO `Y_space`)
Folders (HPC): `results_m2lab_m2_21er_s0_cddd_1hz_raw2hz_r17/`, `results_m2lab_m2_21er_s0_lolbo_1hz_raw2hz_r17/`

| Decoder & Arm (`21ER s=0`, `n=998` anchors) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `CDDD` (512-D GRU) `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`) | **0.862** (**0.928** / **-2.10**) | 0.913 | 0.971 | **0.741** | **0.872** | 0.36 A | **1.000** | **100%** | 45.0 | **-11.12** / 0.934 |
| `CDDD` (512-D GRU) `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **zero Pairformer!**) | 0.858 (0.839 / -1.59) | **0.939** | **0.972** | 0.658 | 0.856 | **0.35 A** | 0.978 | **100%** | **17.7** | -10.62 / **0.963** |
| `CDDD` `M2_raw2hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.884 (0.888 / -1.64) | 0.817 | 0.963 | 0.718 | 0.845 | 0.59 A | 1.000 | 100% | 30.8 | -11.71 / 0.930 |
| `CDDD` `M2_1hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.816 (0.679 / -1.28) | 0.834 | 0.859 | 0.584 | 0.773 | 0.42 A | 0.966 | 100% | 26.4 | -9.87 / 0.878 |
| `LOL-BO` (256-D SELFIES VAE) `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **zero Pairformer!**) | 0.798 (0.541 / -0.55) | 0.502 | 0.833 | 0.371 | 0.626 | 1.55 A | 0.966 | 80% | 26.1 | -10.89 / 0.887 |
| `LOL-BO` (256-D SELFIES VAE) `M2_raw2hZ_RawDual_1s_small_preOnly` (`R=17`) | 0.707 (0.520 / -0.48) | 0.668 | 0.565 | 0.404 | 0.586 | 1.44 A | 0.965 | 80% | 29.3 | -8.72 / 0.697 |
| `LOL-BO` `M2_1hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.767 (0.496 / -0.35) | 0.564 | 0.546 | 0.245 | 0.531 | 0.89 A | 0.922 | 80% | 25.9 | -10.46 / 0.879 |
| `LOL-BO` `M2_raw2hZ_RawDual_1s_small_preOnly_atR8` (`R=8`) | 0.707 (0.517 / -0.44) | 0.609 | 0.459 | 0.312 | 0.522 | 1.38 A | 0.954 | 80% | 29.3 | -9.02 / 0.761 |

*Key finding:* Raw-`Z` gradient stitching generalizes out-of-the-box across three distinct decoder families (`COATI`, `CDDD`, `LOL-BO`). On `CDDD` (512-D GRU, only `998` anchors), pure 1-hop `1hZ` (zero Pairformer trunk) hit **`4M = 0.856`, `PX = 0.939` (all-time unseen Protenix high), `Chai = 0.972`, `CentA = 0.35 A`, `PB75 100%`, `MMFF = 17.7`, `GNINA CNN = 0.963`**, closely matching 2-hop `raw2hZ` (`4M = 0.872`, `AP = 0.928`, `OF3 = 0.741`, `MMFF = 45.0`). On `LOL-BO` (256-D SELFIES VAE), `1hZ` (`0.626`) beat both COATI `Base_GP_Full` (`0.619`) and `raw2hZ` (`0.586`).

### 19. Cross-Protein Post-Diffusion Anchor Reuse (`XProt`, `N_T = 200` target anchors + 6 other proteins = `9,000` folds, zero leakage)
Folders (HPC): `results/m2_21er_s0_xprot6p_n200_l40s/`, `results/m2_9tht_s0_xprot6p_n200_v100/` (pre-cliff-fix `XProt`; cliff-fixed `XProt` queued on L40S!)

| Target & Arm (`N_T = 200` target anchors, `R=17`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`21ER s=0`** `M2_1hZ_XProt_1s_small_preOnly` (**CLIFF-FIXED +6-protein prior `N_T=200`**, L40S, `atR8 = 0.704`, `pxOcc 80.5%` -> **ALL-TIME `XProt` RECORD `0.836` (`+0.138` over TargetOnly `0.698`, `+0.228` over `XProt msSat 0.608`, `+0.217` over `Base_GP_Full 0.619`, beats full-`1,500` `raw2hZ 1s 0.794` at `7.5x` fewer anchors!!)**) | 0.836 (0.689 / -1.38) | **0.836** | **0.913** (`pkt 0.831`) | **0.761** | **0.836** | **0.57 A** | **0.989** | **100%** | 30.5 |
| **`21ER s=0`** `M2_1hZ_RawDual_1s_small_preOnly` (**CLIFF-FIXED matched TargetOnly `N_T=200` control**, L40S, `atR8 = 0.608`, `pxOcc 73.8%` -> `+0.085` over pre-fix TargetOnly `0.613`) | **0.843** (**0.697** / **-1.60**) | 0.601 | 0.799 (`pkt 0.709`) | 0.548 | 0.698 | 1.12 A | 0.932 | **100%** | **26.1** |
| **`21ER s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (**CLIFF-FIXED +6-protein prior + `msSat`**, L40S, `atR8 = 0.606`, `pxOcc 71.6%` — trails `1s` by `-0.228`!) | 0.832 (0.629 / -1.11) | 0.616 | 0.473 (`pkt 0.405`) | 0.513 | 0.608 | 1.57 A | 0.888 | 80% | 41.8 |
| **`21ER s=0`** `M2_1hZ_XProt_1s_small_preOnly` (pre-fix **+6-protein prior**, `atR8 = 0.555`; `+0.176` vs pre-fix TargetOnly `0.613`) | **0.849** (0.703 / -1.52) | 0.671 | 0.899 (`pkt 0.805`) | **0.736** | **0.789** | 1.98 A | **0.978** | **100%** | **26.4** |
| **`21ER s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (**+6-protein prior + `msSat`**, **`atR8 = 0.765` at `0.74 A`** vs TargetOnly `0.488` -> **`+0.277` at R8!**) | 0.831 (**0.771** / **-1.59**) | **0.783** | **0.921** (`pkt 0.805`) | 0.558 | **0.773** | **1.06 A** | 0.966 | **100%** | 28.9 |
| **`21ER s=0`** `M2_1hZ_RawDual_1s_small_preOnly` (matched TargetOnly `N=200` control; `atR8 = 0.488`) | 0.814 (0.678 / -1.11) | 0.605 | 0.727 (`pkt 0.573`) | 0.308 | 0.613 | 2.80 A | 0.902 | **100%** | 32.8 |
| **`21ER s=0`** `M2_1hZ_XProt_1s_small_preOnly` (DSE pre-fix **+3-prot bimodal-heavy prior** `9THT/9O0Z/36EN`; `atR8 = 0.675` at `0.42 A`, `0.56 A` tightest centroid vs DSE TargetOnly `0.782` at `0.73 A`!) | 0.828 (0.671 / -0.93) | **0.774** | 0.773 (`pkt 0.679`) | **0.598** | 0.743 | **0.56 A** | 0.966 | **100%** | **23.8** |
| **`21ER s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (DSE pre-fix +3-prot prior + `msSat`; `atR8 = 0.586`) | 0.812 (**0.728** / **-1.57**) | 0.472 | 0.749 (`pkt 0.672`) | 0.451 | 0.621 | 2.04 A | 0.944 | **100%** | 35.0 |
| **`21ER s=0`** `M2_1hZ_RawDual_1s_small_preOnly` (DSE pre-fix matched TargetOnly `N=200` control from `1,000`-row trunk split; `atR8 = 0.746`) | **0.837** (0.718 / -1.17) | 0.755 | **0.950** (`pkt 0.834`) | 0.588 | **0.782** | 0.73 A | **0.967** | **100%** | 23.9 |
| **`9THT s=0`** `M2_1hZ_XProt_1s_small_preOnly` (**+6-protein prior**, `atR8 = 0.554`; **`+0.067` vs TargetOnly `N=200`**, beats full-`1,498` `1hZ 1s` `0.547` & GP `0.541`!) | 0.499 (0.521 / -0.89) | **0.575** | **0.809** (`pkt 0.712`) | **0.346** | **0.557** | 4.89 A | 0.681 | 80% | 32.6 |
| **`9THT s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (**+6-protein prior + `msSat`**, **`atR8 = 0.560` at `1.31 A`**, `PJ 0.915`) | 0.495 (**0.538** / -1.05) | 0.522 | 0.769 (`pkt 0.691`) | 0.331 | 0.529 | 5.57 A | 0.730 | **100%** | 31.4 |
| **`9THT s=0`** `M2_1hZ_RawDual_1s_small_preOnly` (matched TargetOnly `N=200` control; `atR8 = 0.544`) | **0.504** (0.530 / **-1.28**) | 0.442 | 0.702 (`pkt 0.586`) | 0.314 | 0.490 | **0.91 A** | **0.938** | **100%** | **27.7** |
| **`9THT s=0`** `M2_1hZ_XProt_1s_small_preOnly` (**+3-prot DSE prior** `21ER/9O0Z/36EN`, **`atR8 = 0.571` at `0.88 A`, `PJ 0.969`!** `8.3x` tighter centroid vs TargetOnly `9.13 A`!) | **0.505** (**0.541** / -0.97) | 0.515 | 0.800 (`pkt 0.734`) | **0.371** | **0.548** | **1.10 A** | **0.969** | 80% | 30.6 |
| **`9THT s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (**CLIFF-FIXED +3-prot DSE prior + `msSat`**, `atR8 = 0.479`, **`+0.030` over pre-fix `0.498`, sub-Å `0.91 A` centroid, `PJ 0.941`, `pxOcc 76.6%`!**) | **0.557** (0.533 / -1.11) | 0.479 | 0.736 (`pkt 0.644`) | 0.341 | 0.528 | **0.91 A** | 0.941 | 60% | 31.7 |
| **`9THT s=0`** `M2_1hZ_XProt_1s_small_preOnly` (**CLIFF-FIXED +3-prot DSE prior**, **`atR8 = 0.553` at `0.98 A`, `PJ 0.953`**, R17 sub-Å **`0.85 A`**, `pxOcc 82.9%`!) | 0.522 (0.474 / -0.89) | 0.509 | 0.633 (`pkt 0.517`) | 0.365 | 0.507 | **0.85 A** | 0.861 | 60% | **27.1** |
| **`9THT s=0`** `M2_1hZ_XProt_msSat_small_preOnly` (**+3-prot DSE prior + `msSat`**, `atR8 = 0.541`, `2.26 A`) | 0.527 (0.537 / -0.78) | 0.485 | 0.612 (`pkt 0.496`) | 0.369 | 0.498 | 2.26 A | 0.865 | 80% | 31.1 |
| **`9THT s=0`** `M2_1hZ_RawDual_1s_small_preOnly` (DSE matched TargetOnly `N=200` control; `atR8 = 0.469`, off-pocket `9.13 A`, `PB75 60%`) | 0.461 (0.530 / -1.00) | 0.542 | **0.826** (`pkt 0.711`) | 0.328 | 0.539 | 9.13 A | 0.585 | 60% | 29.0 |
| **`9THT s=0` (`N_T=1,498`)** `M2_1hZ_XProt_msSat_small_preOnly` (DSE, +3-prot prior at full `1,498`; `atR8 = 0.515`, tight `1.23 A`, saturates to neutral vs `0.594` TargetOnly!) | 0.544 (**0.600** / -1.33) | **0.575** | 0.796 (`pkt 0.732`) | **0.396** | 0.578 | 1.23 A | **0.957** | 80% | 35.6 |
| **`9THT s=0` (`N_T=1,498`)** `M2_1hZ_XProt_1s_small_preOnly` (DSE, +3-prot prior at full `1,498`; `atR8 = 0.533`, saturates to neutral vs `0.547` TargetOnly!) | 0.497 (0.578 / **-1.35**) | 0.498 | 0.791 (`pkt 0.733`) | 0.326 | 0.528 | 1.44 A | 0.926 | 80% | 47.0 |
| **`2IOK s=0` (`N_T=200`, 8th target, CLIFF-FIXED)** `M2_1hZ_RawDual_1s_small_preOnly` (TargetOnly `N=200`, `400` total folds; `Top-3 = 0.657`, `BCov3.5 = 0.229`, `Succ = 1.00`, `QED = 0.59`, `SA = 2.43` -> **beats full `N=1,500` `2IOK s=0` `0.531` & beats `XProt7p`!**) | 0.611 | **0.670** | **0.701** | **0.573** | **0.639** | **0.65 A** | — | 80% | 31.1 |
| **`2IOK s=0` (`N_T=200`, CLIFF-FIXED)** `M2_1hZ_XProt_1s_small_preOnly` (+7-protein prior; negative transfer on dissimilar pocket `2IOK` vs `21ER 0.836`!) | 0.530 | 0.383 | 0.170 | 0.332 | 0.354 | 2.96 A | — | **100%** | 30.0 |
| **`2IOK s=0` (`N_T=200`, CLIFF-FIXED)** `M2_1hZ_XProt_msSat_small_preOnly` (+7-protein prior + `msSat`; `Top-3 = 0.627`, `PB75 40%`) | **0.696** | 0.578 | 0.474 | 0.511 | 0.565 | 1.91 A | — | 40% | **26.2** |

### 21. Thesis Batch 1–2 Harvest Wave (2026-12-31 12:25 CET — Equal-Budget `Base_GP_Pre1500`, 3-Seed `9THT` `GS-1hZScr` & `K=20`)
- **`21ER s=0` `Base_GP_Pre1500` (`results_m2lab_m2_21er_s0_gppre1500_v100`, equal `1,700`-fold budget + GNINA):** `4M Glob = 0.801` (`4M Pkt = 0.749`, `Top-3 = 0.825`, `BZ 0.841/ipTM 0.990`, `PX 0.785`, `Chai 0.950`, `OF3 0.627`, `BCov3.5 = 0.478`, `Dist = 3.71 A`, `Succ = 1.00`, `CentA = 0.93 A`, `PB75 = 100%`, `MMFF = 9.4`, `Div = 0.616`, `QED = 0.81`, `SA = 3.15`, `GNINA min Vina -9.57 / CNN 0.964`). **Paired trunk-free `GS-1hZ` (`0.851`) beats equal-budget `Base_GP_Pre1500` (`0.801`) by `+0.050` with zero Pairformer trunks and zero per-round GP fitting.**
- **`9THT s=2` `GS-1hZScr` (`results_dse_9tht_s2_1hzscr_fix`, completes 3-seed `9THT` `GS-1hZScr`!):** `4M Glob = 0.417` (`4M Pkt = 0.356`, `Top-3 = 0.438`, `BZ 0.509/ipTM 0.940`, `PX 0.354`, `Chai 0.670`, `OF3 0.136`, `PB75 = 100%`, `MMFF = 11.9`, `Div = 0.654`, `QED = 0.66`, `SA = 2.82`). 3-seed `9THT` mean: **`GS-1hZScr 0.487`** vs **`GS-1hZ 0.479`** (`+0.008`, much lower strain `MMFF 11.9` on `s=2`).
- **`9THT s=1` & `s=2` `K=20` (`results_dse_9tht_s1_k20` & `results_dse_9tht_s2_k20`, completes 3-seed `9THT` `K=20 vs K=40`!):** `s=1 K=20` = `0.409` (`CentA 1.15 A`, `PB75 100%`, `MMFF 21.8`) vs `K=40` `0.443` (`+0.034`); `s=2 K=20` = `0.361` (`CentA 9.46 A`, `PB75 100%`, `MMFF 28.8`) vs `K=40` `0.415` (`+0.054`). Across ALL 10 paired `K=40 vs K=20` runs (`4` proteins), **`K=40` beats `K=20` on `8/10` runs and `4/4` proteins (`9THT 3/3` seeds: `0.479 vs 0.409`, `+0.070`; `21ER 3/3` seeds: `0.753 vs 0.703`, `+0.050`)**.
- **`2IOK s=1` locked `GS-1hZ` (`results_m2lab_m2_2iok_s1_locked_v100`, 15/16 Batch 1, zero Pairformer trunks + GNINA):** `4M Glob = 0.672` (`Top-3 = 0.700`, `4M Pkt = 0.608`, `BZ 0.667/ipTM 0.969`, `PX 0.729`, `Chai 0.800`, `OF3 0.493`, `BCov3.5 = 0.207`, `Dist = 4.25 A`, `Succ = 1.00`, `CentA = 0.40 A` (`Top-3 0.34 A`), `PB75 = 100%`, `MMFF = 14.8`, `Div = 0.637`, `QED = 0.53`, `SA = 2.94`, `GNINA min Vina -9.85 / CNN 0.918`, `rmsd 0.42 A`). **Exceeds the `2IOK` co-crystal reference (`0.656`, `CentA 1.39 A`, `PB75 False`) across all structure, pose, and validity metrics.**
- **`36EN s=1` locked `GS-1hZScr` (`results_dse_36en_s1_1hzscr_fix`, 13/14 Batch 1):** `4M Glob = 0.471` (`Top-3 = 0.488`, `4M Pkt = 0.375`, `BZ 0.487/ipTM 0.923`, `PX 0.451`, `Chai 0.699`, `OF3 0.248`, `PB75 = 100%`, `MMFF = 24.7`, `Div = 0.715`, `QED = 0.58`, `SA = 2.98`) — beats paired `36EN s=1 GS-1hZ` (`0.443`, `+0.028`).
- **`21ER s=1` `K=80` (`results_dse_21er_s1_k80`):** `4M Glob = 0.738` (`4M Pkt = 0.722`, `BZ 0.745/ipTM 0.968`, `PX 0.692`, `Chai 0.836`, `OF3 0.677`, `BCov3.5 = 0.489`, `Dist = 3.81 A`, `Succ = 1.00`, `CentA = 2.42 A`, `PB75 = 100%`, `MMFF = 24.2`, `Div = 0.731`), completing the monotonic `21ER s=1` `K_screen` sweep (`K=10: 0.616 -> K=20: 0.671 -> K=40: 0.693 -> K=80: 0.738`).
- **`36EN s=2` locked `GS-1hZScr` (`results_dse_36en_s2_1hzscr_fix`, completes 3-seed `36EN` & 100% 3-seed post-cutoff `GS-1hZScr`!):** `4M Glob = 0.406` (`Top-3 = 0.455`, `BZ 0.554/ipTM 0.944`, `PX 0.366`, `Chai 0.275`, `OF3 0.429`, `BCov3.5 = 0.448`, `Dist = 3.82 A`, `PB75 = 80%`, `MMFF = 12.6`, `Div = 0.560`) — beats paired `36EN s=2 GS-1hZ` (`0.286`, `+0.120`). 3-seed `36EN` mean: `GS-1hZScr 0.457` vs `GS-1hZ 0.414` (`+0.043`).
- **`21ER` live downstream anchor scaling (`N_T = 50..1,500`, `GS-1hZ`, 2 seeds):**
  - `s=0`: `N_T=50: 0.614` (`CentA 1.90 A`, `PB75 100%`) -> `N_T=100: 0.699` (`CentA 1.07 A`, `PB75 100%`) -> `N_T=200: 0.698` (`CentA 1.12 A`, `PB75 100%`) -> `N_T=500: 0.781` (`CentA 0.71 A`, `PB75 100%`) -> `N_T=1,000: 0.791` (`CentA 0.54 A`, `PB75 60%`) -> `N_T=1,500: 0.851` (`CentA 0.61 A`, `PB75 100%`).
  - `s=1`: `N_T=200: 0.627` (`Top-3 0.702`, `CentA 2.09 A`, `PB75 100%`) -> `N_T=500: 0.706` (`BZ 0.856`, `Chai 0.948`, `PB75 100%`, `MMFF 16.6`) -> `N_T=1,000: 0.606` (`PB75 100%`, `MMFF 16.5`) -> `N_T=1,500: 0.693`. **2-seed `21ER` mean: `N=200: 0.663`, `N=500: 0.744`, `N=1,000: 0.699`, `N=1,500: 0.772`.**
- **`9THT s=0` unified screener live 3D test (`results_dse_9tht_s0_ul63`, `1hZUL63`):** **`4M Glob = 0.569` (`Top-3 = 0.569`, `BZ 0.561/ipTM 0.948`, `PX 0.539`, `Chai 0.777`, `OF3 0.400`, `CentA = 1.48 A`, `PB75 = 100%`, `Succ = 1.00`, `QED = 0.60`)** — beats `GS-1hZ` (`0.483`, `+0.086`) and old `GS-1hZScr` (`0.506`, `+0.063`).
- **`2P15 s=0` 3-way unified screener live 3D A/B (`results_m2lab_m2_ul63_ab_2p15_s0_a100`, A100):**
  - **Trunk-free `1hZKRR` (ZERO Pairformer trunks!):** **`4M Glob = 0.678` (`4M Pkt = 0.673`, `BZ 0.782/ipTM 0.982`, `PX 0.682`, `Chai 0.765`, `OF3 0.482`, `Succ = 1.00`, `SA = 2.95`)** — beats `GS-1hZ` (`0.616`, `+0.062`), `1hZUL63Pre` (`0.630`, `+0.048`), and `1hZUL63` (`0.616`, `+0.062`), while trailing old `GS-1hZScr` (`0.788`, `-0.110`).
  - `1hZUL63Pre` (frozen `L63`): `4M Glob = 0.630` (`BZ 0.801`, `PX 0.558`, `Chai 0.653`, `OF3 0.509`, `Div 0.707`) — #1 on Boltz-2 (`0.801`), yet overfit Boltz-2's `ipSAE` relative to unseen Protenix (`0.558`).
  - `1hZUL63` (online `L63`): `4M Glob = 0.616` (`BZ 0.787`, `PX 0.627`, `Chai 0.708`, `OF3 0.343`).
- **`36EN s=1` frozen `1hZUL63Pre` live 3D test (`results_dse_36en_s1_ul63pre`):** `4M = 0.372` (`Top-3 0.350`, `BZ 0.585`, `PX 0.306`, `Chai 0.402`, `OF3 0.195`, `Div 0.710`, `PB75 80%`) vs paired `GS-1hZ 0.443` and `GS-1hZScr 0.471`.
- **`9THT` live downstream anchor scaling (`N_T = 50..3,000`, `GS-1hZ`, 2 seeds):**
  - `s=0`: `N_T=50: 0.576` -> `N_T=100: 0.585` -> `N_T=200: 0.445` -> `N_T=500: 0.567` -> `N_T=1,000: 0.601` (`CentA 0.94 A`) -> `N_T=1,500: 0.483` -> `N_T=3,000: 0.530` (`PB75 100%`).
  - `s=1`: `N_T=1,000: 0.427` (`PB75 80%`) -> `N_T=1,500: 0.443` -> `N_T=3,000: 0.429` (`CentA 1.48 A`, `PB75 100%`). **2-seed `9THT` mean: `N=1,000` `0.514`, `N=1,500` `0.463`, `N=3,000` `0.480` (saturated by `1,000–1,500`).**
- **`36EN s=0` live downstream anchor scaling past `1,500` (`N_T = 1,500..4,500`, `GS-1hZ`):** `N_T=1,500: 0.436` -> `N_T=3,000: 0.499` (`PB75 100%`, `BCov3.5 0.438`, `+0.063`) -> `N_T=4,500` (`results_m2lab_m2_36en_s0_n4500_v100`): `4M = 0.424` (`PB75 60%`, `BZ 0.504`, `PX 0.429`, `Chai 0.560`, `OF3 0.204`) — **saturated by `1,500–3,000` (no gain at `4,500`).**
- **`9O0Z s=0` COMPLETE 5-point live downstream anchor scaling (`N_T = 50..1,500`, `GS-1hZ`):** `N_T=50: 0.600` (`PB75 100%`) -> `N_T=200: 0.503` -> `N_T=500: 0.647` (`CentA 1.55 A`, `PB75 100%`) -> `N_T=1,000` (`results_dse_9o0z_s0_n1000`): `4M = 0.567` (`Top-3 0.624`, `PB75 80%`) -> `N_T=1,500: 0.625` (**already saturated by `N_T = 500`!**).
- **`9O0Z s=1` frozen `1hZUL63Pre` (`results_dse_9o0z_s1_ul63pre`):** `4M = 0.643` (`Top-3 0.670`, `BZ 0.702`, `PX 0.453`, `Chai 0.869`, `OF3 0.547`, `PB75 80%`, `MMFF 20.8`, `SA 2.45`) vs paired `GS-1hZ 0.625` and `GS-1hZScr 0.630`.
- **`2IOK s=0` pocket unified screener live 3D A/B (`results_m2lab_m2_ul63_ab_2iok_s0_pkt_v100`, `54 MB` `L63`-only pocket trunks):**
  - **`1hZUL63` (online `L63`):** **ALL-TIME `2IOK` RECORD `4M Glob = 0.699` (`Top-3 = 0.719`, `4M Pkt = 0.656`, `BZ 0.743`, `PX 0.800`, `Chai 0.782`, `OF3 0.471`, `CentA = 0.14 A`!!, `PB75 = 100%`, `Succ = 1.00`, `MMFF = 20.3`, `QED = 0.67`)** — beats `2IOK` co-crystal (`0.656`, `+0.043`), `GS-1hZ` (`0.562`, `+0.137`), and frozen `1hZUL63Pre` (`0.593`, `+0.106`)!
  - `1hZUL63Pre` (frozen `L63`): `4M Glob = 0.593` (`Top-3 0.653`, `CentA 0.59 A`, `PB75 100%`, `MMFF 15.6`, `Div 0.728`).
- **`21ER s=2` pocket `1hZUL63` vs `1hZUL63Pre` (`results_m2lab_m2_ul63_21er_s2_pkt_v100` vs `results_m2lab_m2_ul63pre_21er_s2_pkt_v100`):** Online **`1hZUL63 = 0.750`** (`Top-3 0.764`, `PX 0.719`, `OF3 0.531`, `PB75 100%`) beat frozen `1hZUL63Pre = 0.671` (`PX 0.571`, `OF3 0.388`, `Chai 0.932`, `PB75 100%`, `QED 0.85`) by **`+0.079`** (both beat old blind `GS-1hZScr 0.608`!).
- **`9O0Z s=0` `1hZUL63` vs `1hZUL63Pre`:** Online **`1hZUL63 = 0.714`** (`Top-3 0.733`, `OF3 0.732`, `PB75 100%`) crushed frozen `1hZUL63Pre = 0.537` (`OF3 0.189`, `PB75 80%`) by **`+0.177`**! **5-target paired mean: online `1hZUL63 = 0.637` (`PB75 100%` on 5/5 targets) vs frozen `1hZUL63Pre = 0.573` (`+0.064`, online wins `2IOK +0.106`, `9O0Z +0.177`, `21ER s=2 +0.079`!)**.
- **`2P15 s=0` final pose (`results_m2lab_m2_ul63_ab_2p15_s0_a100`):** `1hZKRR = 0.678` (`CentA 0.44 A`, `PB75 100%`, `MMFF 17.8`), `1hZUL63Pre = 0.630` (`CentA 0.60 A`, `PB75 100%`, `MMFF 19.3`), `1hZUL63 = 0.616` (`CentA 0.39 A`, `PB75 100%`, `MMFF 18.2`).
- **`36EN s=0` frozen `1hZUL63Pre` vs online `1hZUL63` live 3D test (`results_dse_36en_s0_ul63pre` vs `results_dse_36en_s0_ul63`):** Frozen `1hZUL63Pre` scored **`4M = 0.435`** (`Top-3 = 0.451`, `BZ 0.550`, `PX 0.387`, `Chai 0.562`, `OF3 0.242`, `Div = 0.801`, `QED = 0.63`, `SA = 2.88`) vs online `1hZUL63` `4M = 0.408` (`BZ 0.701`, `PX 0.076`, `Chai 0.773`, `OF3 0.082`, `Div = 0.543`), confirming that freezing `preOnly` eliminates the online single-scaffold Goodhart collapse (`PX 5x`, `OF3 3x`, `Div +0.258`).
- **`9O0Z s=0` unified screener live 3D test (`results_dse_9o0z_s0_ul63`, `1hZUL63`):** **ALL-TIME `9O0Z` RECORD `4M Glob = 0.714` (`Top-3 = 0.733`, `4M Pkt = 0.665`, `BZ 0.785/ipTM 0.977`, `PX 0.545`, `Chai 0.795`, `OF3 0.732`, `BCov3.5 = 0.256`, `Succ = 1.00`, `PB75 = 100%`, `MMFF = 27.4`, `Div = 0.608`)** — beats `9O0Z` co-crystal (`0.617`, `+0.097`), `GS-1hZ` (`0.625`, `+0.089`), and old `GS-1hZScr` (`0.677`, `+0.037`) with zero `W_u2g` and zero `L21`/`L42` hooks!
- **`36EN s=0` unified screener live 3D test (`results_dse_36en_s0_ul63`, online-updated `1hZUL63`):** `4M Glob = 0.408` (`BZ 0.701/ipTM 0.975`, `Chai 0.773`, `PX 0.076`, `OF3 0.082`, `CentA 15.74 A`, `PB75 100%`, `MMFF 20.4`, `Div = 0.543`). **Mechanistic diagnosis:** online updating (`pre + folded`) drove `scr_oof_rho` from `0.590 -> 0.678` by overfitting Boltz-2's trajectory onto a single dichlorophenol-thiazole scaffold (`5/5` Top-5 identical scaffold), which Boltz-2 (`0.701`) and Chai-1 (`0.773`) rewarded while Protenix (`0.076`) and OF3 (`0.082`) rejected off-pocket. Direct paired live 3D ablation of frozen `preOnly` (`1hZUL63Pre`, zero online feedback loop) vs online (`1hZUL63`) now running across `36EN`, `3ZME`, `2P15`, `4ZZN`, `21ER` (pocket), and `2IOK` (pocket).
- **`4ZZN s=1` locked `GS-1hZ` & `GS-1hZScr` (`results_m2lab_m2_4zzn_s1_1hzfix_all3_a100`, COMPLETES 100% BATCH 1: `16/16 GS-1hZ` & `14/14 GS-1hZScr`!):**
  - `GS-1hZScr`: `4M Glob = 0.739` (`4M Pkt = 0.642`, `BZ 0.761/ipTM 0.984`, `PX 0.856`, `Chai 0.760`, `OF3 0.577`, `BCov3.5 = 0.224`, `Dist = 4.53 A`, `Succ = 1.00`, `CentA = 0.56 A`, `PB75 = 100%`, `MMFF = 32.5`, `Div = 0.630`, `GNINA -7.81 / 0.980`).
  - `GS-1hZ`: `4M Glob = 0.622` (`4M Pkt = 0.560`, `BZ 0.762/ipTM 0.985`, `PX 0.818`, `Chai 0.345`, `OF3 0.563`, `BCov3.5 = 0.296`, `Dist = 4.52 A`, `Succ = 1.00`, `CentA = 0.41 A`, `PB75 = 100%`, `MMFF = 20.8`, `Div = 0.633`, `GNINA -9.16 / 0.971`). Notably, `GS-1hZ` matched/beat `GS-1hZScr` on Boltz-2, OF3, `CentA`, `MMFF`, `BCov3.5`, and GNINA Vina — the entire gap was on Chai-1 (`0.345 vs 0.760`).
  - `1hZ msSat`: `4M Glob = 0.738` (`BZ 0.760`, `PX 0.817`, `Chai 0.776`, `OF3 0.599`, `CentA 0.48 A`, `PB75 100%`, `MMFF 26.2`, `GNINA -7.89 / 0.915`).
- **8-Target Co-Crystal Ground Truth (`results/crystal_ref_8t_5oracle_parity.json`, shared to `/work3/s224177/thesis_baselines_20261231/`):** All-8 mean `4M Glob = 0.720` (`4M Pkt = 0.662`, `BZ 0.738/ipTM 0.975`, `PX 0.726`, `Chai 0.842`, `OF3 0.574`, `BCov3.5 = 0.318`, `Dist = 4.15 A`, `Succ = 1.00`, `CentA = 3.16 A`, `PB75 = 88%`, `MMFF = 18.1`); DBMol-4 mean `4M Glob = 0.705` (`CentA 0.85 A`, `PB75 75%`, `MMFF 12.1`). Even the true `36EN` co-crystal diverges off-pocket between Boltz-2 and Protenix (`CentA 15.07 A`, `PX 0.412`).
- **`2IOK s=2` locked `GS-1hZ` (`results_m2lab_m2_2iok_s2_locked_v100`, COMPLETES 3-SEED `2IOK`!):** `4M Glob = 0.465` (`Top-3 = 0.472`, `4M Pkt = 0.453`, `BZ 0.559/ipTM 0.948`, `PX 0.511`, `Chai 0.371`, `OF3 0.417`, `BCov3.5 = 0.364`, `Dist = 4.16 A`, `Succ = 1.00`, `CentA = 1.73 A`, `PB75 = 100%`, `MMFF = 38.7`, `Div = 0.548`, `QED = 0.59`, `SA = 2.71`). **3-seed `2IOK` (`GS-1hZ`) mean: `0.566`** (`s0 0.562, s1 0.672, s2 0.465`).
- **`2P15 s=2` locked `GS-1hZ` & `GS-1hZScr` (`results_m2lab_m2_2p15_s2_locked_a100`, COMPLETES 3-SEED `2P15`!):** `GS-1hZScr` = `4M Glob = 0.655` (`Top-3 = 0.670`, `BZ 0.672/ipTM 0.977`, `PX 0.731`, `Chai 0.764`, `OF3 0.454`, `CentA = 0.44 A`, `PB75 = 100%`, `MMFF = 22.2`, `Div = 0.675`, `QED = 0.81`) vs `GS-1hZ` = `0.575` (`Top-3 = 0.554`, `BZ 0.748/ipTM 0.981`, `PX 0.678`, `Chai 0.381`, `OF3 0.492`, `CentA = 0.50 A`, `PB75 = 100%`, `MMFF = 27.3`, `Div = 0.515`). **3-seed `2P15` mean: `GS-1hZScr 0.720` (`s0 0.788, s1 0.716, s2 0.655`) vs `GS-1hZ 0.600` (`s0 0.616, s1 0.610, s2 0.575`, `+0.120`, `3/3` seeds)!**
- **`9O0Z s=0` `N_T = 50` & `N_T = 200` live downstream anchor scaling (`results_mypc_9o0z_s0_n50`, `results_mypc_9o0z_s0_n200`):** `N_T=50`: `4M Glob = 0.600` (`Top-3 = 0.667`, `CentA = 2.06 A`, `PB75 = 100%`, `MMFF = 35.9`, `QED = 0.68`); `N_T=200`: `4M Glob = 0.503` (`Top-3 = 0.492`, `BZ 0.552`, `PX 0.441`, `Chai 0.686`, `OF3 0.333`, `CentA = 3.41 A`, `PB75 = 80%`, `MMFF = 37.5`).

### 20. Held-Out Unseen `interface`-Only Objective (Cliff-Fixed Raw-`Z` + Earlier Pre-SplitMRCCA Runs)
Folder: `results/m2_21er_s0_intf_1hzfix_v100/` (HPC `gpuv100`, **CLIFF-FIXED frozen `1,498`-anchor bank reused zero-shot on unseen `interface` objective**!)

| Arm (`21ER s=0`, `--objective interface`, `R=17`) | BZ3s (AP / AV) | PX | Chai | OF3 | 4M Mean | CentA | bzPxPJ | PB75 | MMFF | Min Vina / CNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M2_1hZScr_RawDual_1s_small_preOnly` (`R=17`, **CLIFF-FIXED 1-Hop grad + Pairformer `40->10` screen**, `atR8 = 0.593`, `pxOcc 87.4%`, `Top-3 = 0.742`, `BCov3.5 = 0.367`, `Succ = 1.00`, `QED = 0.77` -> **beats `Base_GP_Full` `0.598` by `+0.139`, zero bridge refits!**) | **0.879** (**0.505** / **0.11**) | **0.759** | **0.810** (`pkt 0.780`) | **0.499** | **0.737** | 0.88 A | 0.978 | **100%** | 16.1 | -8.72 / 0.923 |
| `M2_1hZ_RawDual_1s_small_preOnly` (`R=17`, **CLIFF-FIXED pure trunk-free 1-Hop `1s`**, `atR8 = 0.700`, `pxOcc 92.3%`, `Top-3 = 0.661`, `BCov3.5 = 0.411`, `Succ = 1.00`, `QED = 0.75` -> **sub-half-Å `0.42 A` pose lock, `100%` PB75, beats `Base_GP_Full` `0.598`!**) | 0.853 (0.377 / 0.38) | 0.713 | 0.521 (`pkt 0.460`) | 0.429 | **0.629** | **0.42 A** | **0.989** | **100%** | **15.3** | **-9.29** / **0.940** |

- **Earlier pre-SplitMRCCA unseen-objective runs:**
  - **`21ER` held-out `interface`-only (`998` anchors, `R=8, s=0`):** `M2_2hRev_MRCCA_1s` achieved `4M = 0.798` (`BZ 0.894 / PX 0.798 / Chai 0.903 / OF3 0.595`, `CentA 0.83 A`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.598` (`+0.200`). Folder: `results/results_m2_21er_intf_pre1000/`.
  - **`21ER` held-out `affinity` (`1,498` anchors, `R=8, s=0`):** Frozen `M2_2hRev_MRCCA_1s_preOnly` achieved `4M = 0.788` (`BZ 0.813 / PX 0.827 / Chai 0.826 / OF3 0.685`, `CentA 0.76 A`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.706` (`+0.082`). Folder: `results/results_m2lab_m2h2_aff1500_21er/`.
  - **`9THT` `balanced` (`0` pre-anchors, `R=8, s=0`):** `M2_2hRev_MRCCA_1s` achieved `4M = 0.450` (`BZ 0.382 / PX 0.496 / Chai 0.662 / OF3 0.258`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.376`. Folder: `results/results_m2b1c_9tht_s0/`.

## Active Wave (2026-12-29 20:50 CET)
- **7-Protein (`10,500`-anchor) + 3-Decoder (`COATI`, `CDDD`, `LOL-BO`) 5-Fold OOF CPU Diagnostics Complete:** Stored in `results/probe_oscar3_7p/` and `results/probe_3decoders/`; live end-to-end 3D verification now running across all 3 clusters.
- **HPC `gpuv100` (4/5 active + 3 queued, all with chained GNINA):** `31165655` (`21ER s=0 CDDD` `1hZ 1s` finished at `Top5 ip=0.856, ap=0.842, J=-0.753`, now R3/17 of `raw2hZ`), `31165657` (`21ER s=0 LOL-BO` Arm 2 `raw2hZ` R14/17), `31166233` (`9THT s=0` COATI `1hZ 1s + 1hZ msSat + raw2hZ 1s`, R4/17), `31164320` (`4ZZN s=0`, 7th protein, R12/17); queued `31166235` (`36EN` `in_pocket_soft20`), `31166237` (`36EN` matched-`N` `rand620` control), `31166239` (`3ZME` `1hZ + raw2hZ`).
- **HPC `gpua100`:** `31162813` (`trunks_9tht_10k`, 81% done), `31166603` (`trunks_36en_10k` queued).
- **`mypc` RTX 4080:** Auditing `dse_9o0z_s0_msmp_1hmr` (`9O0Z` `msMP + 1hMR`, Chai-1 stage), `dse_9tht_s0_bpml3_msmp`, and `dse_36en_s1_raw2h_msmp`, chained into `9THT s=0` unseen-objective `affinity` raw-`Z` (`1hZ 1s`, `raw2hZ 1s`, `raw2hZ msBS`) + 5-oracle audit.
- **DSE Cluster (6/6 active):** `DSK-LYN-001` (`9THT s=0` `1hZScr 1s` R9/17 + intrinsic `raw2hZ msBS`), `DSE-LYN83` (`9O0Z s=0` `1hZ 1s + raw2hZ 1s`), `DSE-LYN84` (`9THT s=1` `1hZ 1s + raw2hZ msBS`), `DSE-LYN86` (`36EN s=0` full-1,498 `1hZ 1s + raw2hZ 1s` matched control for HPC filter test), plus finishing `DSE-LYN85` (`9THT` `1hMR`, R15/17) and `DSE-LYN87` (`21ER` `1hMR`).
