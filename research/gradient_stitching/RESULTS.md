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

### 3. Earlier Audited Unseen-Objective & Cross-Target Runs (Pre-SplitMRCCA Fix)
- **`21ER` held-out `interface`-only (`998` anchors, `R=8, s=0`):** `M2_2hRev_MRCCA_1s` achieved `4M = 0.798` (`BZ 0.894 / PX 0.798 / Chai 0.903 / OF3 0.595`, `CentA 0.83 A`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.598` (`+0.200`). Folder: `results/results_m2_21er_intf_pre1000/`.
- **`21ER` held-out `affinity` (`1,498` anchors, `R=8, s=0`):** Frozen `M2_2hRev_MRCCA_1s_preOnly` achieved `4M = 0.788` (`BZ 0.813 / PX 0.827 / Chai 0.826 / OF3 0.685`, `CentA 0.76 A`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.706` (`+0.082`). Folder: `results/results_m2lab_m2h2_aff1500_21er/`.
- **`9THT` `balanced` (`0` pre-anchors, `R=8, s=0`):** `M2_2hRev_MRCCA_1s` achieved `4M = 0.450` (`BZ 0.382 / PX 0.496 / Chai 0.662 / OF3 0.258`, `PB75 100%`) vs paired `Base_GP_Full` `4M = 0.376`. Folder: `results/results_m2b1c_9tht_s0/`.

## In-Flight Confirmation Suite
- `21ER` `R=17` (`1,498` anchors): HPC `31158542` (`MRCCA 1s/ms`) and `mypc` (`SplitMRCCA ms` vs `RawDual ms` vs `Base_GP_Full`).
- `21ER` multi-seed (`s=1`, `s=2`): HPC `31159017`, `31159019` (`Base_GP_Full` vs `SplitMRCCA ms` vs `RawDual ms`).
- Cross-protein `1,000`-anchor banks & M2 runs (`9O0Z` anchors complete; `9THT` & `36EN` anchors finishing on DSE -> `Base_GP_Full` vs `SplitMRCCA ms` vs `RawDual ms`, followed by `mypc` 5-oracle unseen-3D audits).
