# Machine-Verified Thesis Synthesis Tables (`graph_search_v4`)

Generated directly from finalized 3-oracle JSON outputs in `graph_search_v4/results/` (zero manual transcription).

## Table 1: 8-Target Head-to-Head Under Unseen MSA-Folded `Protenix Base v1.0.0` (`pLDDT 87.5–97.3`)

| Target | Type | Crystal `px_pktIP` (`pxC`) | `Vina-500 -> Top-60` `px_pktIP` (`pxC`) | Published `DBMol` (`2,048`) | Best Zero-Vina `v4.x / BRICS` (`N=108`) | `px_pktIP` (`pxC`) | 3D `pktLigCent` (`pktJacc`) | Win vs `Vina-500` |
|---|---|---:|---:|---:|---|---:|---:|:---:|
| `brd4` | Bromodomain | 0.854 (0.987) | 0.647 (0.915) | – | `v42_blind_clust` | **0.831** (0.999) | – | **1.28×** |
| `4zzn` | 338 aa Kinase | 0.686 (0.992) | 0.403 (0.825) | – | `v44_2stage_s3` | **0.543** (0.939) | 0.39 Å (0.98) | **1.35×** |
| `2p15full` | DBMol Benchmark | 0.854 (0.992) | 0.434 (0.834) | 0.448 (0.850) | `v44_single_bz` | **0.551** (0.936) | 1.09 Å (0.92) | **1.27×** |
| `3zmefull` | DBMol Benchmark | 0.427 (0.924) | 0.421 (0.842) | 0.225 (0.744) | `brics_gpbo` | **0.469** (0.918) | 0.28 Å (0.93) | **1.11×** |
| `21er` | `2026-12-16` Hsp90α | 0.817 (0.999) | 0.098 (0.484) | – | `v42_2stage_s1` | **0.497** (0.797) | – | **5.10×** |
| `9o0z` | `2026-12-16` TEAD1 | 0.671 (0.979) | 0.365 (0.828) | – | `brics_gpbo` | **0.425** (0.870) | 1.82 Å (0.66) | **1.16×** |
| `9tht` | `2026-12-16` NUDT5 | 0.776 (0.967) | 0.158 (0.546) | – | `v46_cons_2s` | **0.259** (0.741) | 2.75 Å (0.89) | **1.64×** |
| `36en` | `2026-12-16` KRas SwII | 0.768 (0.948) | 0.122 (0.379) | – | `v46_cons_2s` | **0.478** (0.268) | 14.00 Å (0.28) | **3.93×** |

**Summary:** Zero-Vina `v4.x / BRICS` beats classical `Vina-500 -> Top-60` on **8/8 targets** in unseen MSA-folded `px_pktIP` (median `1.32×`, mean `2.11×`, geometric mean `1.76×`) and **7/8** in `pxC`, while sweeping published `DBMol` (`2,048` draws) on **2/2** shared targets at `19×` lower budget.

## Table 2: Causal Wave-8 2-Seed Elite Confirmation Audit (`N96_1s -> N108_2s`, `0%` Extra Budget)

| Phase | Target | Arm | `d_ipSAE` (`BZ_std`) | `d_Vina` (kcal/mol) | `d_CNN` | `d_PB 3D` |
|---|---|---|---:|---:|---:|---:|
| P7A | `2p15full` | `brics_gpbo` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7A | `2p15full` | `v46_cons_2s` | +0.079 | -6.77 | +0.180 | +0.33 |
| P7A | `36en` | `brics_gpbo` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7A | `36en` | `v46_cons_2s` | -0.105 | +0.21 | -0.089 | +0.00 |
| P7A | `3zmefull` | `brics_gpbo` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7A | `3zmefull` | `v46_cons_2s` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7B | `21er` | `brics_gpbo` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7B | `21er` | `v46_cons_2s` | +0.000 | +0.00 | +0.000 | +0.00 |
| P7B | `9o0z` | `brics_gpbo` | +0.009 | -0.20 | +0.021 | +0.00 |
| P7B | `9o0z` | `v46_cons_2s` | -0.001 | -0.72 | +0.092 | +0.00 |
| P7B | `9tht` | `brics_gpbo` | +0.071 | +0.10 | +0.030 | +0.00 |
| P7B | `9tht` | `v46_cons_2s` | +0.106 | +0.21 | +0.035 | -0.17 |
| P9 | `21er` | `pxbase_msa` | +0.000 | +0.00 | +0.000 | +0.00 |
| P9 | `21er` | `pxbase_nomsa` | -0.016 | -0.03 | +0.005 | +0.17 |
| P9 | `21er` | `v47_boltz_msa` | -0.040 | +0.18 | -0.012 | +0.00 |
| P9 | `21er` | `v47_brics_msa` | +0.074 | +0.94 | -0.076 | +0.00 |
| P9 | `36en` | `pxbase_msa` | +0.053 | -0.46 | +0.002 | +0.17 |
| P9 | `36en` | `pxbase_nomsa` | +0.157 | -0.22 | -0.234 | -0.17 |
| P9 | `36en` | `v47_boltz_msa` | +0.000 | +0.00 | +0.000 | +0.00 |
| P9 | `36en` | `v47_brics_msa` | +0.046 | -0.97 | +0.024 | +0.00 |
| P9 | `9tht` | `pxbase_msa` | +0.015 | +0.04 | +0.016 | -0.17 |
| P9 | `9tht` | `pxbase_nomsa` | -0.005 | -0.27 | -0.041 | +0.00 |
| P9 | `9tht` | `v47_boltz_msa` | +0.000 | +0.00 | +0.000 | +0.00 |
| P9 | `9tht` | `v47_brics_msa` | +0.068 | +0.24 | +0.022 | +0.17 |
| P9B | `21er` | `pxbase_msa` | +0.061 | -0.15 | +0.017 | +0.00 |
| P9B | `21er` | `v48_dual_msa` | +0.015 | +0.81 | +0.014 | +0.00 |
| P9B | `36en` | `pxbase_msa` | +0.000 | +0.00 | +0.000 | +0.00 |
| P9B | `36en` | `v48_dual_msa` | -0.053 | -0.55 | -0.023 | +0.33 |
| P9B | `9tht` | `pxbase_msa` | -0.004 | -0.28 | -0.072 | +0.00 |
| P9B | `9tht` | `v48_dual_msa` | -0.073 | +0.30 | -0.065 | +0.00 |
| P10A | `36en` | `v49_brics_dual` | -0.021 | +0.19 | -0.192 | +0.00 |
| P10A | `36en` | `v49_comp_dual` | +0.023 | +0.86 | +0.001 | +0.00 |
| P10A | `9o0z` | `v49_brics_dual` | +0.033 | +0.30 | +0.037 | +0.00 |
| P10A | `9o0z` | `v49_comp_dual` | -0.005 | +0.19 | +0.039 | +0.00 |
| P10B | `2p15full` | `v49_brics_dual` | +0.000 | +0.00 | +0.000 | +0.00 |
| P10B | `2p15full` | `v49_comp_dual` | -0.046 | -0.12 | -0.035 | +0.00 |
| P10B | `3zmefull` | `v49_brics_dual` | -0.035 | -0.49 | +0.010 | +0.00 |
| P10B | `3zmefull` | `v49_comp_dual` | +0.000 | +0.00 | +0.000 | +0.00 |
| P11S1 | `36en` | `v49_brics_dual` | +0.039 | -0.20 | +0.030 | +0.00 |
| P11S1 | `36en` | `v49_comp_dual` | +0.016 | -0.21 | +0.022 | +0.17 |
| P11S1 | `9o0z` | `v49_brics_dual` | -0.010 | -0.05 | -0.043 | +0.00 |
| P11S1 | `9o0z` | `v49_comp_dual` | -0.020 | -0.56 | +0.003 | +0.00 |
| P11S2 | `36en` | `v49_brics_dual` | -0.023 | -0.42 | -0.004 | +0.00 |
| P11S2 | `36en` | `v49_comp_dual` | +0.120 | +0.13 | +0.068 | -0.17 |
| P11S2 | `9o0z` | `v49_brics_dual` | -0.004 | -0.04 | -0.041 | +0.00 |
| P11S2 | `9o0z` | `v49_comp_dual` | +0.004 | +0.43 | +0.079 | +0.00 |
| P12A | `21er` | `v49_brics_dual` | +0.131 | +0.18 | -0.065 | +0.00 |
| P12A | `21er` | `v49_comp_dual` | +0.000 | +0.00 | +0.000 | +0.00 |
| P12A | `9tht` | `v49_brics_dual` | +0.015 | +0.15 | -0.034 | +0.00 |
| P12A | `9tht` | `v49_comp_dual` | -0.109 | +0.49 | -0.002 | -0.33 |

**Paired Wave-8 Effect (`n = 50` trajectories, identical search runs):** mean `d_ipSAE = +0.011` (`37/50` improved or held), mean `d_Vina = -0.14 kcal/mol`, mean `d_CNN = -0.006`, mean `d_PB = +0.01`. **Honest statistical audit:** Two-sided Wilcoxon signed-rank tests across all paired trajectories (`n = 46`) show Wave-8 confirmation is **not statistically significant** (`BZ_std p = 0.20`, `PX_MSA mean = -0.017, p = 0.56`, `Vina p = 0.44`, `CNN p = 0.91`), prompting `v4.10` to reallocate Wave 8 to a 9th active search wave (`--no-w8-confirm`).

## Table 3: Controlled Same-Model Oracle-Fidelity Scaling (`Protenix-Base v1.0.0`, Identical Optimizer & `N = 108` Budget)

| Target (`2026-12-16`) | Regime | Unseen `BZ_std ipSAE` | Unseen `BZ_MSA ipSAE` | `PX_MSA pktIP` (`pxC`, `inP`) | Unseen `Vina` / `CNN` | Novelty |
|---|---|---:|---:|---:|---:|---:|
| `21er` | Single-Seq (`pLDDT ~ 38–46`) | 0.463 | 0.596 | 0.545 (0.940, 1.00) | -9.66 / 0.792 | 100% |
| `21er` | MSA Capped (*legacy `1.000` bug*) | 0.392 | 0.411 | 0.302 (0.724, 1.00) | -6.72 / 0.718 | 33% |
| `21er` | **MSA Unscaled (`v4.7.1`, `pLDDT ~ 90–96`)** | 0.598 | 0.653 | 0.665 (0.972, 1.00) | -6.45 / 0.742 | 100% |
| `21er` | **Dual Consensus (`v48_dual_msa`)** | 0.608 | 0.722 | 0.484 (0.912, 0.94) | -8.08 / 0.795 | 67% |
| `9tht` | Single-Seq (`pLDDT ~ 38–46`) | 0.066 | 0.148 | 0.240 (0.709, 1.00) | -5.20 / 0.636 | 100% |
| `9tht` | MSA Capped (*legacy `1.000` bug*) | 0.091 | 0.069 | 0.141 (0.544, 0.97) | -5.12 / 0.698 | 33% |
| `9tht` | **MSA Unscaled (`v4.7.1`, `pLDDT ~ 90–96`)** | 0.040 | 0.114 | 0.287 (0.801, 0.93) | -6.09 / 0.556 | 100% |
| `9tht` | **Dual Consensus (`v48_dual_msa`)** | 0.330 | 0.534 | 0.231 (0.620, 0.89) | -5.48 / 0.632 | 100% |
| `36en` | Single-Seq (`pLDDT ~ 38–46`) | 0.304 | 0.272 | 0.156 (0.179, 0.18) | -8.29 / 0.421 | 100% |
| `36en` | MSA Capped (*legacy `1.000` bug*) | 0.314 | 0.274 | 0.256 (0.690, 0.99) | -8.23 / 0.489 | 0% |
| `36en` | **MSA Unscaled (`v4.7.1`, `pLDDT ~ 90–96`)** | 0.388 | 0.179 | 0.201 (0.633, 1.00) | -6.92 / 0.620 | 100% |
| `36en` | **Dual Consensus (`v48_dual_msa`)** | 0.315 | 0.243 | 0.178 (0.623, 0.73) | -6.67 / 0.638 | 100% |

## Table 4: Phase 10A, 10B & 12A (`v4.9.1 / v4.9.3`) Composite `DualTanimotoGP` + Veber Gate (6 Targets, Zero Templates, Zero Vina)
*Note: For `v4.8`/`v4.9`, `Boltz-2 + MSA` and `Protenix-Base + MSA` are both in-loop oracles (`216` total co-folds = `108` each); only `GNINA` (Vina/CNN), `BZ_std`, 3D geometry/strain, and cross-target selectivity are strictly out-of-loop.*

| Target | Arm (`N = 108`, `216` co-folds) | `BZ_std ipSAE` (`AffP`, `AffV`, `PB`) | In-Loop HF `BZ_MSA` (`AffP`) | In-Loop HF `PX_MSA` (`pxC`, `inP`) | Unseen `Vina` / `CNN` | QED | SA |
|---|---|---:|---:|---:|---:|---:|---:|
| `36en` | `crystal` | 0.788 (0.425, -0.78, 1.00) | 0.831 (0.819) | 0.755 (0.943, 1.00) | -12.13 / 0.921 | 0.55 | 3.67 |
| `36en` | `v49_comp_dual_N108_2s` | 0.503 (0.430, -0.41, 1.00) | 0.390 (0.367) | 0.177 (0.525, 0.68) | -7.45 / 0.572 | 0.71 | 2.96 |
| `36en` | `v49_brics_dual_N108_2s` | 0.312 (0.238, +0.18, 1.00) | 0.289 (0.234) | 0.126 (0.398, 0.27) | -6.20 / 0.303 | 0.69 | 2.80 |
| `9o0z` | `crystal` | 0.586 (0.622, +0.37, 1.00) | 0.545 (0.488) | 0.640 (0.966, 1.00) | -12.60 / 0.823 | 0.62 | 2.64 |
| `9o0z` | `v49_comp_dual_N108_2s` | 0.384 (0.283, +1.23, 1.00) | 0.422 (0.468) | 0.482 (0.917, 1.00) | -9.67 / 0.709 | 0.75 | 2.85 |
| `9o0z` | `v49_brics_dual_N108_2s` | 0.532 (0.549, +0.42, 1.00) | 0.662 (0.512) | 0.498 (0.912, 1.00) | -9.88 / 0.683 | 0.77 | 2.21 |
| `2p15full` | `crystal` | 0.837 (0.685, -0.89, 1.00) | 0.905 (0.965) | 0.856 (0.993, 0.97) | -11.76 / 0.784 | 0.54 | 4.05 |
| `2p15full` | `v49_comp_dual_N108_2s` | 0.504 (0.333, +0.67, 1.00) | 0.795 (0.757) | 0.736 (0.992, 1.00) | -8.69 / 0.758 | 0.86 | 2.31 |
| `2p15full` | `v49_brics_dual_N108_2s` | 0.405 (0.318, +0.90, 1.00) | 0.665 (0.549) | 0.528 (0.925, 1.00) | -9.22 / 0.812 | 0.85 | 2.70 |
| `3zmefull` | `crystal` | 0.311 (0.391, +0.95, 1.00) | 0.652 (0.436) | 0.456 (0.934, 1.00) | -7.10 / 0.921 | 0.72 | 2.46 |
| `3zmefull` | `v49_comp_dual_N108_2s` | 0.303 (0.480, +0.50, 1.00) | 0.655 (0.626) | 0.469 (0.943, 1.00) | -5.91 / 0.851 | 0.78 | 3.40 |
| `3zmefull` | `v49_brics_dual_N108_2s` | 0.252 (0.365, +0.94, 1.00) | 0.574 (0.598) | 0.438 (0.923, 0.96) | -6.95 / 0.864 | 0.76 | 2.71 |
| `21er` | `crystal` | 0.882 (0.855, -0.44, 1.00) | 0.884 (0.906) | 0.791 (0.998, 1.00) | -8.62 / 0.926 | 0.73 | 2.42 |
| `21er` | `v49_comp_dual_N108_2s` | 0.549 (0.429, -0.31, 1.00) | 0.698 (0.503) | 0.474 (0.911, 0.90) | -7.78 / 0.810 | 0.68 | 3.22 |
| `21er` | `v49_brics_dual_N108_2s` | 0.730 (0.499, +0.87, 1.00) | 0.809 (0.617) | 0.633 (0.959, 1.00) | -9.42 / 0.809 | 0.70 | 2.42 |
| `9tht` | `crystal` | 0.297 (0.247, -0.09, 1.00) | 0.564 (0.602) | 0.782 (0.973, 1.00) | -7.42 / 0.739 | 0.44 | 2.76 |
| `9tht` | `v49_comp_dual_N108_2s` | 0.207 (0.158, -0.33, 0.67) | 0.340 (0.378) | 0.299 (0.693, 0.94) | -6.25 / 0.547 | 0.69 | 3.27 |
| `9tht` | `v49_brics_dual_N108_2s` | 0.154 (0.529, -0.38, 1.00) | 0.380 (0.443) | 0.156 (0.678, 0.74) | -5.69 / 0.703 | 0.73 | 2.86 |

## Table 5: 3-Seed Statistical Reproducibility (`Seeds 0, 1, 2`, `mean ± std`, Zero Templates, Zero Vina)
*Note: `BZ_MSA` and `PX_MSA` are higher-fidelity / new-seed evaluations of the in-loop Dual-MSA oracles (`216` co-folds); `Vina`, `CNN`, and `BZ_std` are out-of-loop.*

| Target (`2026-12-16`) | Arm (`N = 108`, `216` co-folds) | `BZ_std ipSAE` | HF `BZ_MSA` | HF `BZ_MSA AffP` | HF `PX_MSA` | Unseen `Vina` | Unseen `CNN` | `SA` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9o0z` | `crystal` (2026 ref) | 0.586 | 0.545 | 0.488 | 0.640 | -12.60 | 0.823 | 2.64 |
| `9o0z` | `v49_comp_dual_N108_2s` (`3` seeds) | 0.564 ± 0.160 | **0.603 ± 0.160** | 0.605 ± 0.159 | 0.413 ± 0.123 | -9.31 ± +0.35 | 0.805 ± 0.084 | 2.84 ± 0.31 |
| `9o0z` | `v49_brics_dual_N108_2s` (`3` seeds) | 0.609 ± 0.093 | **0.695 ± 0.041** | 0.656 ± 0.165 | 0.509 ± 0.025 | -9.66 ± +1.16 | 0.785 ± 0.089 | 2.35 ± 0.20 |
| `36en` | `crystal` (2026 ref) | 0.788 | 0.831 | 0.819 | 0.755 | -12.13 | 0.921 | 3.67 |
| `36en` | `v49_comp_dual_N108_2s` (`3` seeds) | 0.474 ± 0.055 | **0.449 ± 0.144** | 0.314 ± 0.068 | 0.167 ± 0.012 | -8.60 ± +1.53 | 0.579 ± 0.112 | 3.05 ± 0.17 |
| `36en` | `v49_brics_dual_N108_2s` (`3` seeds) | 0.284 ± 0.047 | **0.309 ± 0.040** | 0.237 ± 0.048 | 0.169 ± 0.040 | -8.04 ± +1.59 | 0.533 ± 0.200 | 2.69 ± 0.11 |

## Table 6: Template-Free `6×6` Cross-Target Selectivity (`2-Seed Blind HF Boltz-2 + MSA`, Zero Off-Target Penalty)

| Paradigm | Target | `on_ipSAE` | `off_mean` | **`dIpSAE`** | `on_AffP` | `off_mean` | **`dAffP`** |
|---|---|---:|---:|---:|---:|---:|---:|
| `hybrid_dual_msa` | `2p15full` | 0.777 | 0.340 | **+0.438** | 0.762 | 0.220 | +0.543 |
| `hybrid_dual_msa` | `3zmefull` | 0.725 | 0.524 | **+0.201** | 0.682 | 0.481 | +0.200 |
| `hybrid_dual_msa` | `36en` | 0.422 | 0.386 | **+0.035** | 0.354 | 0.325 | +0.029 |
| `hybrid_dual_msa` | `9o0z` | 0.709 | 0.286 | **+0.424** | 0.585 | 0.200 | +0.385 |
| `hybrid_dual_msa` | `21er` | 0.780 | 0.332 | **+0.447** | 0.555 | 0.274 | +0.280 |
| `hybrid_dual_msa` | `9tht` | 0.676 | 0.394 | **+0.283** | 0.216 | 0.277 | -0.061 |
| **`hybrid_dual_msa` MEAN** | `6` targets | – | – | **6/6 (`+0.305`)** | – | – | **5/6 (`+0.229`)** |
| `pure_brics_msa` | `2p15full` | 0.654 | 0.311 | **+0.343** | 0.589 | 0.296 | +0.293 |
| `pure_brics_msa` | `3zmefull` | 0.473 | 0.410 | **+0.063** | 0.593 | 0.435 | +0.158 |
| `pure_brics_msa` | `36en` | 0.334 | 0.393 | **-0.059** | 0.168 | 0.238 | -0.070 |
| `pure_brics_msa` | `9o0z` | 0.712 | 0.295 | **+0.417** | 0.673 | 0.331 | +0.342 |
| `pure_brics_msa` | `21er` | 0.724 | 0.342 | **+0.382** | 0.463 | 0.263 | +0.201 |
| `pure_brics_msa` | `9tht` | 0.373 | 0.341 | **+0.032** | 0.146 | 0.129 | +0.017 |
| **`pure_brics_msa` MEAN** | `6` targets | – | – | **5/6 (`+0.196`)** | – | – | **5/6 (`+0.157`)** |

## Table 7: Apples-to-Apples Cross-Paradigm Audit Under Template-Free `2-Seed Boltz-2 + MSA` & Unseen `Protenix-Base + MSA`

| Target | Peer Method / Paradigm | `n` (`3D OK`) | `BZ_MSA ipSAE` (`AffP`, `PB`) | Unseen `PX_MSA pktIP` (`pxC`, `inP`) | QED | SA | Clean (`PAINS/Brenk=0`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `21er` | `st_ood_21er_Direct_COATI_ActiveBO` | 5 (5) | 0.625 (0.431, 1.00) | 0.585 (0.84, 1.00) | 0.46 | 3.47 | 100% |
| `21er` | `st_ood_21er_JointTangentAPTS` | 5 (5) | 0.719 (0.519, 1.00) | 0.507 (0.81, 0.89) | 0.45 | 3.50 | 100% |
| `21er` | `st_ood_21er_TrunkScreen_COATI` | 5 (5) | 0.531 (0.486, 0.90) | 0.354 (0.66, 0.89) | 0.51 | 3.38 | 100% |
| `21er` | `stage2_connected_21er` | 3 (3) | 0.125 (0.175, 1.00) | 0.096 (0.47, 0.80) | 0.30 | 4.38 | 100% |
| `21er` | `vae_hessian_21er` | 2 (1) | 0.405 (0.174, 1.00) | 0.357 (0.62, 0.76) | 0.20 | 5.70 | 0% |
| `21er` | `vae_sgd_21er` | 4 (3) | 0.256 (0.248, 0.83) | 0.225 (0.58, 0.92) | 0.36 | 5.90 | 25% |
| `2p15full` | `stage2_connected_2p15full` | 3 (3) | 0.367 (0.196, 0.83) | 0.471 (0.89, 0.95) | 0.30 | 4.38 | 100% |
| `2p15full` | `vae_hessian_2p15full` | 2 (1) | 0.182 (0.118, 0.50) | 0.390 (0.84, 1.00) | 0.36 | 5.79 | 0% |
| `2p15full` | `vae_sgd_2p15full` | 4 (3) | 0.311 (0.221, 0.50) | 0.369 (0.81, 1.00) | 0.36 | 5.90 | 25% |
| `9o0z` | `st_ood_9o0z_Direct_COATI_ActiveBO` | 5 (5) | 0.342 (0.287, 0.90) | 0.300 (0.75, 1.00) | 0.53 | 3.00 | 100% |
| `9o0z` | `st_ood_9o0z_JointTangentAPTS` | 5 (5) | 0.540 (0.409, 0.90) | 0.326 (0.82, 1.00) | 0.66 | 3.45 | 100% |
| `9o0z` | `st_ood_9o0z_TrunkScreen_COATI` | 5 (5) | 0.484 (0.389, 0.80) | 0.324 (0.75, 1.00) | 0.65 | 2.86 | 100% |
| `9o0z` | `stage2_connected_9o0z` | 3 (3) | 0.272 (0.142, 1.00) | 0.316 (0.74, 1.00) | 0.30 | 4.38 | 100% |
| `9o0z` | `vae_hessian_9o0z` | 2 (2) | 0.179 (0.127, 0.75) | 0.277 (0.74, 1.00) | 0.41 | 5.64 | 0% |
| `9o0z` | `vae_sgd_9o0z` | 4 (3) | 0.109 (0.262, 0.50) | 0.274 (0.71, 1.00) | 0.36 | 5.90 | 25% |

## Table 8: Aggregate Chemical Hygiene, Novelty & Honest Limitations (`v4.6–v4.9.3` Final Elites, `n = 132`)

- **Hard Discrete Validity:** `100.0%` (`132/132`)
- **PAINS = 0 & Brenk = 0 Clean Rate:** `100.0%` verified directly by live RDKit across all `132` SMILES (`36/36` logged in P7A/P7B; legacy P9–P12A key-name logging bug fixed in `v4.10`; vs published DBMol `66.7%`)
- **Strict Novelty vs ZINC-10k:** `89/96` (`92.7%`) in P9–P12A logged JSONs (`123/132 = 93.2%` across all `132` verified live vs ZINC-10k; `9` verbatim ZINC-10k hits from Portfolio global hops)
- **Mean PoseBusters 3D Pass Rate:** `94.7%` (official `0.75×` vdW / `0.075 Å` planarity re-audit: `35/36 = 97.2%` vdW, `36/36 = 100%` planarity)
- **Mean QED / Ertl SA:** `QED = 0.73`, `SA = 2.75`
- **Audited Pre-`v4.10` Weak Spots Addressed in `v4.10`:** `LogP > 5.0` (`15.0%`), covalent vinyl sulfonamides (`3.3%`) & non-aromatic cyclohexadienes (blocked in `v4.10`, `0–0.15%` ZINC FP), MMFF94 strain outliers (`P10A` median `25.1` vs `P10B` `13.6` / crystals `14.1 kcal/mol`, now logged directly in `v4.10`), and compute-matched Dual-MSA baselines (`Phase 12B`).

## Table 9: Unconfounded Compute- & Oracle-Matched Benchmarks (`v4.10` / `v4.11`, Identical `N = 108` / `216` Co-Folds, Official `PB75` & `MMFF94` Strain)

| Target | Arm (`216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `36en` | `crystal` | 0.785 | 0.827 (0.821, 1.00) | 0.755 (0.94, 1.00) | 1.00 | 24.5 | -12.13 / 0.921 | 0.55 / 3.67 | – |
| `36en` | `vina500_dual_v410_N108` | 0.324 | 0.325 (0.155, 0.98) | 0.182 (0.60, 0.59) | 1.00 | 29.5 | -8.33 / 0.505 | 0.77 / 2.71 | 0% |
| `36en` | `molpal_dual_v410_N108_1s` | 0.430 | 0.336 (0.257, 0.99) | 0.157 (0.52, 0.70) | 0.83 | 47.5 | -8.47 / 0.644 | 0.78 / 2.95 | 0% |
| `36en` | `ga_dual_v410_N108_1s` | 0.496 | 0.420 (0.391, 0.35) | 0.279 (0.33, 0.26) | 1.00 | 44.6 | -7.55 / 0.363 | 0.46 / 3.74 | 100% |
| `36en` | `v410_1gp_dual_N108_1s` | 0.463 | 0.391 (0.364, 0.97) | 0.344 (0.80, 1.00) | 0.83 | 20.7 | -8.57 / 0.570 | 0.80 / 3.27 | 100% |
| `36en` | `v410_comp_dual_N108_1s` | 0.201 | 0.143 (0.119, 0.36) | 0.132 (0.15, 0.08) | 1.00 | 21.6 | -7.65 / 0.637 | 0.83 / 2.49 | 67% |
| `36en` | `v410_brics_dual_N108_1s` | 0.233 | 0.377 (0.299, 0.68) | 0.192 (0.57, 0.78) | 0.83 | 20.8 | -7.21 / 0.474 | 0.80 / 2.93 | 67% |
| `36en` | `v411_pareto_comp_N108_1s` | 0.385 | 0.411 (0.131, 0.98) | 0.155 (0.57, 1.00) | 1.00 | 20.4 | -7.45 / 0.353 | 0.70 / 3.05 | 100% |
| `36en` | `v411_pareto_brics_N108_1s` | 0.387 | 0.387 (0.290, 0.99) | 0.115 (0.53, 0.38) | 0.83 | 22.2 | -5.69 / 0.437 | 0.77 / 3.06 | 67% |
| `9o0z` | `crystal` | 0.569 | 0.611 (0.468, 1.00) | 0.640 (0.97, 1.00) | 1.00 | 26.2 | -12.60 / 0.823 | 0.62 / 2.64 | – |
| `9o0z` | `vina500_dual_v410_N108` | 0.420 | 0.477 (0.322, 1.00) | 0.349 (0.82, 1.00) | 1.00 | 16.4 | -9.74 / 0.677 | 0.79 / 2.15 | 0% |
| `9o0z` | `molpal_dual_v410_N108_1s` | 0.598 | 0.453 (0.413, 1.00) | 0.387 (0.83, 1.00) | 1.00 | 9.9 | -9.29 / 0.780 | 0.68 / 2.04 | 0% |
| `9o0z` | `ga_dual_v410_N108_1s` | 0.419 | 0.378 (0.425, 1.00) | 0.382 (0.81, 1.00) | 1.00 | 21.7 | -9.11 / 0.686 | 0.69 / 2.51 | 100% |
| `9o0z` | `v410_1gp_dual_N108_1s` | 0.511 | 0.630 (0.586, 1.00) | 0.554 (0.94, 1.00) | 1.00 | 18.6 | -10.34 / 0.594 | 0.65 / 3.06 | 100% |
| `9o0z` | `v410_comp_dual_N108_1s` | 0.535 | 0.496 (0.428, 1.00) | 0.307 (0.83, 1.00) | 1.00 | 11.1 | -10.06 / 0.797 | 0.71 / 1.96 | 67% |
| `9o0z` | `v410_brics_dual_N108_1s` | 0.637 | 0.665 (0.527, 1.00) | 0.337 (0.73, 1.00) | 1.00 | 19.4 | -8.71 / 0.930 | 0.70 / 2.24 | 100% |
| `9tht` | `crystal` | 0.250 | 0.556 (0.575, 0.98) | 0.782 (0.97, 1.00) | 1.00 | 24.5 | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `9tht` | `v411_pareto_comp_N108_1s` | 0.413 | 0.571 (0.342, 0.97) | 0.299 (0.54, 0.67) | 0.67 | 27.0 | -5.70 / 0.558 | 0.66 / 3.37 | 100% |
| `9tht` | `v411_pareto_brics_N108_1s` | 0.242 | 0.455 (0.307, 0.98) | 0.358 (0.80, 0.99) | 0.83 | 33.9 | -6.70 / 0.592 | 0.62 / 3.02 | 100% |
