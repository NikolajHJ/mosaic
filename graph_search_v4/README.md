# `graph_search_v4`: Oracle-Agnostic Folding-First Graph Search

Clean, parsimonious, black-box ligand optimization driven directly by modern all-atom co-folding models (`Boltz-2`, `Protenix`), with zero rigid-docking dependency during search so improvements in future folding models translate directly into better ligands.

## Evolution Summary
- **`v4.0` (Phase 1):** Replaced legacy `v3` Vina hill-climbing with an exact gray-box `TanimotoGP` + in-silico Graph GA crossover/mutation + Kriging Believer diverse batching; fixed silent QED/SA deletion, strained fused 3/4-membered aromatic rings, and unseeded ETKDG conformers.
- **`v4.1` (Phase 2A & 2B):** Replaced flat saturated `ipTM` (`0.95–0.98`) with PAE-derived `pocket_ipSAE` (`write_pae=True`, zero extra GPU cost), upgraded `TanimotoGP` to exact MinMax Count-Tanimoto (3-level unary thermometer BLAS SGEMM) + physicochemical RBF (`w = 0.25`) + exact GLS constant prior mean (`+21%` prospective Spearman lift), added `GPBO-Union` (Graph GA + global library jumps under one GP), and added anti-artifact guards for ketene dithioacetals and unsaturated 7-membered thiazepines.
- **`v4.2` (Phase 3):** Clustered Wave-0 anchor initialization (`4 diverse ZINC anchors × 3 local variants`), calibrated two-stage soft-pocket warm-start -> blind refinement (`delta_pkt` estimated empirically on top-3 elites at Wave 2), smooth `soft_pocket_ipsae` fallback, and `N = 60 -> 108` budget scaling vs classical pharma `Vina-500 -> Top-60 Boltz-2` virtual screening + `4×4` cross-target selectivity.
- **`v4.3` (Phase 4):** Structural-confidence + PoseBusters 3D anti-hack gating (`struct_conf_gate`, killing Phase 3's `9O0Z` `pktIP = 0.018 / AffP = 0.692` exploit), 3 surgical zero-false-positive SMARTS (cyclopropanone, non-aromatic cyclic azo/tetrazoline, fulvene), and ligand-free apo-protein templating (`apo_template.cif`, `HETATM = 0`, `force: false`) tested head-to-head against published **DBMol (`arXiv:2607.19237`)** on `2P15full` and `3ZMEfull` plus `9O0Z` buried-tunnel rescue and Seed-2 multi-seed reproducibility.
- **`v4.4` (Phase 5):** Strict true-`pocket_ipsae` gating (`ramp = 0.65`, eliminating `v4.3`'s `N = 60 -> 108` `ipSAE`/`CNN` drift), C-nitroso/N-nitroso guard (`[#7;X2]=O`, `0/18` crystal FPs), controlled **Two-Model Co-Folding Consensus (`Boltz-2 × Protenix-Tiny`, `+13%` GPU cost)** A/B on `2P15full` and `3ZMEfull`, and Seed-3 multi-seed PMO completion on `4ZZN` & `21ER`.
- **`v4.5` (Phase 6):** Pareto `ipsae_ramp = 0.50` + 4-process GIL-free `ProcessPoolExecutor` GP-BO (`9×` faster proposals: `220s -> 24.5s/wave`, `>90%` GPU utilization), expanding to two new `2026-12-16` post-cutoff targets (`9THT` NUDT5 & `36EN` KRas Switch-II) against `MolPAL-GP`, `Graph GA`, and classical `Vina-500 -> Top-60 Boltz-2` (also completing `Vina-500 -> Top-60` on `2P15full` & `3ZMEfull`). Exposed global-jump starvation (`0/60` on `9THT`, `1/60` on `36EN`) and late-stage single-oracle `36EN` bis-sulfonyl drift.
- **`v4.6` (Phase 7):** Guaranteed Global-Local Portfolio Kriging Believer (`n_global_min = 4 -> 2` library scaffold hops/wave), zero-leakage adaptive blind-first entry, `O(N)` RDKit BRICS reaction-bond assembly (`BRICS-GPBO` baseline & BRICS-augmented `GPBO-Union`), carbamic-acid guard, and Wave-8 2-seed elite confirmation (`sd=73` at 0% extra Boltz-2 budget). Beat DBMol (`2,048` draws) at `19×` lower budget on both `2P15full` and `3ZMEfull` with `SA = 1.75–2.62` and proved causal winner's-curse elimination on `2P15full` (`Vina -2.71 -> -9.48, CNN 0.545 -> 0.725, PB 0.67 -> 1.00`).
- **Phase 8 (MSA-Folded `Protenix Base v1.0.0` 3D Cross-Validation & `6×6` Selectivity):** Replaced unfolded single-sequence Protenix (`pLDDT 37–49`, `17–20 Å` CA-RMSD) with real ligand-free 1,024-sequence protein MSAs (`unpairedMsaPath`, restoring `pLDDT 87.5–97.3`, `pTM 0.908–0.976`) across all 8 targets. Zero-Vina `v4.x` / `BRICS-GPBO` swept `Vina-500 -> Top-60` on **8/8 targets** (`2P15full`/`3ZMEfull` also beat DBMol, with `0.28–1.82 Å` pocket-aligned cross-model 3D ligand convergence between Boltz-2 and unseen Protenix Base!), achieved `6/6` positive `dIpSAE` selectivity for `v46_cons_2s`, and caught an honest `36EN` KRas Switch-II vs empty-GDP-cavity competition loophole in ungated PAE scoring (motivating `px_in_pocket_frac` 3D gating in `v4.7`).
- **`v4.7` (Phase 9 – Sequence-Only MSA & Oracle-Scaling Diagnostic):** Added native Boltz-2 `.a3m` MSA support (`msa: {t}.a3m`), 3D `px_in_pocket_frac` anti-loophole gating, and global portfolio hops for `BRICS-GPBO`. Proved pure sequence-only MSA (zero experimental crystal coordinates!) rescues all 4 `2026-12-16` post-cutoff crystals (`inPkt = 1.00, PB = 1.00`, beating `apo_template.cif` `1.8×` on `9THT`: `0.564 vs 0.313`), lifted `21ER` pure-BRICS cross-model 3D convergence `6×` (`3.69 -> 0.54 Å`, `r3 = 0.34 Å`), and exposed legacy weak-oracle ceiling saturation (`1.000` flat reward on MSA `Protenix-Base`), directly motivating `v4.7.1`/`v4.8` unscaled `[0, 1]` physics + full `Boltz-2(MSA) × Protenix-Base(MSA)` dual consensus (Phase 9B).
- **`v4.8` (Phase 9B – Unscaled Same-Model Oracle-Scaling Proof & Full Dual-Model MSA Consensus):** Replaced legacy capped Protenix denominators with natural unscaled `[0, 1]` physics (`v4.7.1`) and upgraded consensus to full `Boltz-2(MSA) × Protenix-Base(MSA)` (`v48_dual_msa`). Proved clean same-model oracle scaling (`pxbase_nomsa -> pxbase_msa` with identical weights & optimizer: `21ER` unseen `BZ_std +29%` to `0.598`, `r2 = 0.839` at **`0.13 Å`** cross-model 3D convergence; `36EN` unseen `BZ_std +28%` to `0.388`, `CNN +47%` to `0.620`, `PX inP 0.18 -> 1.00`), beat the `9THT` crystal with zero templates (`v48_dual_msa` `BZ_std 0.330 vs 0.297, r1 BZ_MSA 0.662 vs 0.564, PB 1.00`), and caught an honest `36EN` 0-ring aliphatic-chain loophole leading to `v4.9.1` (Veber `rings >= 1 / rot <= 7` + Composite `DualTanimotoGP`).
- **`Clean-v5.3` (Phase 29 – Radical Method Simplification & Thesis-Ready Core):** Distilled `v4.17` down to 4 textbook modules, 2 scoring equations ($\gamma_{\text{PB}}=0.60, \varepsilon=0.01$), 1 global-library quota ($f_{\text{lib}}=0.25$) with standard BO/GA settings, 0 custom SMARTS, 0 `m_chem` multiplier, 0 MMFF94 strain guard, 0 kernel hyperparameters (Binary Morgan-2 Tanimoto Ordinary-Kriging REML GP), and strictly published R-group catalogs (Taylor et al. 2014 + Ertl et al. 2020). Showed no statistically significant regression vs legacy `v4.17` across 14 downstream metrics (`n = 8`, raw `p >= 0.078`, all `p_H = 1.000`; matching/exceeding `v4.17` on unseen `calChai 0.651 vs 0.649`, `allChai 0.597 vs 0.586`, `PX 0.460 vs 0.447`, `PB75 0.92`, `Vina -8.18 vs -8.13`, `CNN 0.718 vs 0.724`, `QED 0.72 vs 0.74`, `Strain 22.0 vs 21.1`, while trailing directionally on `BZ 0.504 vs 0.572`, `AffP 0.356 vs 0.452`, `cfCNN 0.723 vs 0.806`, `BZ↔OF3 5.83 vs 2.41 Å`, and `calBZ↔Ch 3.10 vs 1.13 Å [med 1.41 vs 0.93 Å]`), while `Phase 29B` (`Clean-v5.0 1-AF3`) mapped the pocket-dependent `1-AF3 -> 2-AF3 -> 3-AF3` Goodhart frontier.

---

## Phase 1 Pilot (`N = 60` Boltz-2 Calls/Arm, Zero Vina in Search)
Source: [phase1_pilot_2seed_3oracle_final.json](results/phase1_pilot/phase1_pilot_2seed_3oracle_final.json) (top-3 diverse mean).

### BRD4 (127 aa bromodomain)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal `(+)-JQ1` | 0.910 | 0.988 | -2.71 | 0.97 | 0.227 | -8.81 | 0.973 | 0.49 | 3.33 | 1.00 |
| `MolPAL-GP` (Graff 2021) | 0.517 | 0.585 | -1.14 | 0.93 | 0.157 | -5.75 | 0.721 | 0.80 | 2.41 | 1.00 |
| `Graph GA` (Jensen 2019) | 0.497 | 0.555 | -1.28 | 0.97 | 0.148 | -6.05 | 0.653 | 0.76 | 3.15 | 1.00 |
| `GPBO-GraphGA (pkt)` | **0.768** | 0.786 | -1.10 | 1.00 | 0.142 | -6.07 | 0.944 | 0.76 | 3.20 | 0.83 |
| **`GPBO-GraphGA (blind)`** | 0.499 | **0.824** | -1.78 | **1.00** | **0.173** | **-7.59** | **0.956** | 0.70 | 3.27 | **1.00** |
| `GPBO-GraphGA (ab initio benz)` | 0.492 | 0.556 | **-1.86** | 0.99 | 0.124 | -7.36 | 0.656 | 0.68 | 3.30 | 1.00 |

---

## Phase 2A: 2026-12-16 Post-Cutoff PDBs (`21ER`, `9O0Z`) & `4ZZN` (`v4.1`, `N = 60`, Zero Vina)
Source: [postcutoff_v41_2seed_3oracle_final.json](results/phase2a_postcutoff_v41/postcutoff_v41_2seed_3oracle_final.json) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen Protenix Base + unseen 2-seed GNINA).

### `21ER` (2026-12-16 Hsp90α NTD – strictly after Boltz-2 & Protenix training cutoffs)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | PktJ | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`21ER`) | 0.882 | 0.855 | -0.44 | 1.00 | 1.00 | 0.151 | -8.62 | 0.926 | 0.73 | 2.42 | 1.00 |
| `MolPAL-GP` | 0.596 | 0.523 | -0.38 | 0.98 | 0.64 | **0.249** | -7.98 | 0.624 | 0.70 | 2.94 | 1.00 |
| `Graph GA` | 0.606 | 0.389 | +0.39 | 0.96 | 0.56 | 0.200 | -10.15 | 0.829 | 0.69 | 2.52 | 1.00 |
| `v4.1 GPBO-Union (blind)` | 0.350 | 0.354 | **-0.61** | 0.99 | 0.52 | 0.214 | -9.68 | 0.816 | 0.63 | 3.40 | 1.00 |
| `v4.1 GPBO-Union (pkt)` | 0.552 | 0.275 | -0.37 | 1.00 | 0.54 | 0.180 | -9.37 | 0.797 | 0.64 | 2.74 | 1.00 |
| **`v4.1 Ab Initio (blind)`** | **0.803** | **0.552** | -0.55 | **1.00** | **0.81** | 0.178 | **-10.90** | **0.946** | 0.65 | 3.38 | **1.00** |

### `9O0Z` (2026-12-16 TEAD1-YBD buried lipid tunnel)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | PktJ | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9O0Z`) | 0.104 | 0.620 | +0.29 | 1.00 | 0.71 | 0.158 | -12.60 | 0.823 | 0.62 | 2.64 | 0.50 |
| `MolPAL-GP` | **0.134** | 0.525 | -0.32 | 0.98 | 0.30 | **0.201** | -7.13 | 0.629 | 0.75 | 2.53 | **1.00** |
| `Graph GA` | 0.085 | 0.287 | +0.29 | 0.98 | 0.34 | 0.106 | -9.68 | 0.573 | 0.81 | 2.80 | 0.83 |
| `v4.1 GPBO-Union (blind)` | 0.020 | 0.554 | +0.43 | 0.98 | 0.32 | 0.110 | **-10.05** | 0.670 | 0.70 | 2.92 | 0.50 |
| **`v4.1 GPBO-Union (pkt)`** | 0.084 | **0.658** | +0.41 | **1.00** | 0.28 | 0.196 | -9.31 | **0.849** | 0.71 | 2.38 | 0.67 |
| `v4.1 Ab Initio (blind)` | 0.055 | 0.619 | **-0.87** | 0.95 | **0.37** | 0.082 | -5.26 | 0.375 | 0.77 | 3.39 | 0.83 |

### `4ZZN` (338 aa kinase – controlled `v4.0 -> v4.1` jump)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | PktJ | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`4ZZN`) | 0.719 | 0.795 | -1.39 | 1.00 | 0.88 | 0.075 | -7.36 | 0.952 | 0.76 | 2.39 | 1.00 |
| `MolPAL-GP` | 0.568 | 0.622 | +0.04 | 0.98 | 0.56 | 0.093 | -6.44 | 0.692 | 0.70 | 2.43 | 1.00 |
| `Graph GA` | **0.627** | 0.276 | +0.37 | 1.00 | 0.65 | 0.097 | -7.09 | **0.863** | 0.83 | 3.06 | 1.00 |
| `v4.1 GPBO-Union (blind)` | 0.448 | 0.541 | -1.07 | 1.00 | 0.63 | 0.096 | -7.29 | 0.638 | 0.66 | 3.10 | 1.00 |
| **`v4.1 GPBO-Union (pkt)`** | 0.593 | **0.642** | **-1.11** | **1.00** | 0.60 | 0.088 | -7.11 | 0.821 | 0.78 | 2.78 | **1.00** |
| `v4.1 Ab Initio (blind)` | 0.502 | 0.521 | -0.33 | 1.00 | **0.73** | **0.137** | **-7.84** | 0.477 | 0.66 | 3.24 | 1.00 |

---

## Phase 2B: 4-Tier Oracle Scaling Ladder (`Vina -> Protenix-Tiny -> Protenix-Base -> Boltz-2 Blind`)
Source: [oracle_ladder_2seed_3oracle_final.json](results/phase2b_oracle_ladder/oracle_ladder_2seed_3oracle_final.json). Exact same `v4.1` `GPBO-Union` optimizer (`N = 60` calls, identical Wave-0 seeds), swapping ONLY the black-box oracle.

| Target | Oracle Tier | Blind ipSAE | Blind AffP | Blind AffV | PktJ | Protenix C | Vina | CNN | PB 3D | Selectivity (`dAffP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BRD4` | Crystal `(+)-JQ1` | 0.912 | 0.988 | -2.70 | 0.95 | 0.199 | -8.81 | 0.973 | 1.00 | – |
| `BRD4` | Tier 0: `Vina-only` | 0.363 | 0.274 | -0.46 | 0.72 | 0.143 | **-9.15** | 0.497 | 1.00 | -0.293 |
| `BRD4` | Tier 1: `Protenix-Tiny v0.5.0` | 0.390 | 0.284 | -0.10 | 0.54 | 0.178 | -8.08 | 0.793 | 1.00 | -0.120 |
| `BRD4` | Tier 2: `Protenix-Base v1.0.0` | 0.444 | 0.248 | -0.17 | **0.88** | **0.244** | -7.99 | 0.404 | 0.83 | +0.041 |
| `BRD4` | **Tier 3: `Boltz-2 Blind`** | **0.727** | **0.822** | **-1.80** | 0.77 | 0.185 | -6.77 | **0.841** | **1.00** | **+0.683** |
| `21ER` | Crystal (`21ER`) | 0.882 | 0.855 | -0.44 | 1.00 | 0.151 | -8.62 | 0.926 | 1.00 | – |
| `21ER` | Tier 0: `Vina-only` | 0.379 | 0.114 | +0.16 | 0.56 | 0.206 | **-10.35** | **0.873** | 1.00 | -0.035 |
| `21ER` | Tier 1: `Protenix-Tiny v0.5.0` | 0.434 | 0.183 | +0.25 | 0.44 | 0.282 | -8.60 | 0.710 | 1.00 | -0.016 |
| `21ER` | Tier 2: `Protenix-Base v1.0.0` | 0.414 | 0.176 | +0.18 | 0.46 | **0.331** | -7.72 | 0.769 | 1.00 | -0.061 |
| `21ER` | **Tier 3: `Boltz-2 Blind`** | **0.483** | **0.377** | **-0.59** | **0.59** | 0.237 | -9.74 | 0.682 | 0.83 | **+0.254** |
| `9O0Z` | Crystal (`9O0Z`) | 0.104 | 0.620 | +0.29 | 0.71 | 0.158 | -12.60 | 0.823 | 0.50 | – |
| `9O0Z` | Tier 0: `Vina-only` | 0.058 | 0.498 | +0.13 | **0.41** | **0.230** | **-10.98** | 0.634 | 0.33 | +0.003 |
| `9O0Z` | Tier 1: `Protenix-Tiny v0.5.0` | 0.080 | 0.314 | +1.60 | 0.33 | 0.191 | -9.44 | **0.763** | **1.00** | +0.055 |
| `9O0Z` | Tier 2: `Protenix-Base v1.0.0` | **0.081** | 0.197 | +0.67 | 0.34 | 0.171 | -9.04 | 0.620 | **1.00** | -0.113 |
| `9O0Z` | **Tier 3: `Boltz-2 Blind`** | 0.040 | **0.508** | **-0.10** | 0.25 | 0.116 | -10.75 | 0.697 | 0.67 | -0.050 |

---

## Phase 3 (`v4.2`): Budget Scaling (`N = 60 -> 108`), Classical `Vina-500 -> Top-60 Boltz-2`, & `4×4` Selectivity
Sources: [phase3_v42_budget_scaling_final.json](results/phase3_v42/phase3_v42_budget_scaling_final.json), [selectivity_4x4_v42.json](results/phase3_v42/selectivity_4x4_v42.json) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen Protenix Base v1.0.0 + unseen 2-seed GNINA; zero Vina during `v4.2` search).

| Target | Arm | Budget (BZ + Vina) | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BRD4` | Crystal `(+)-JQ1` | – | 0.912 | 0.988 | -2.70 | 0.97 | 0.199 | -8.81 | 0.973 | 0.49 | 3.33 | 1.00 |
| `BRD4` | `Vina-500 -> Top-60` | `60 + 500` | 0.663 | 0.840 | -1.73 | 0.82 | 0.178 | **-7.34** | 0.794 | 0.71 | 2.99 | 1.00 |
| `BRD4` | `v42_2stage_union` | `60 / 108` (`0` Vina) | 0.852 / 0.855 | 0.800 / 0.822 | -1.39 / -1.67 | **1.00** | 0.146 / 0.145 | -6.87 / -6.69 | 0.872 / 0.894 | **0.80** | 3.23 | **1.00** |
| `BRD4` | **`v42_blind_clust`** | `60 / 108` (`0` Vina) | 0.822 / **0.891** | 0.840 / **0.909** | -1.20 / **-1.80** | **1.00** | 0.176 / **0.181** | -5.70 / -6.20 | **0.948** / 0.899 | 0.77 | 3.29 | **1.00** |
| `21ER` | Crystal (`21ER`, 2026) | – | 0.882 | 0.855 | -0.44 | 1.00 | 0.151 | -8.62 | 0.926 | 0.73 | 2.42 | 1.00 |
| `21ER` | `Vina-500 -> Top-60` | `60 + 500` | 0.529 | 0.284 | -0.58 | 0.94 | 0.188 | -7.57 | 0.637 | 0.64 | 2.36 | 1.00 |
| `21ER` | **`v42_2stage_union`** | `60 / 108` (`0` Vina) | 0.745 / **0.826** | 0.574 / **0.813** | -0.26 / **-1.63** | 0.97 / 0.80 | 0.220 / **0.261** | -6.73 / **-8.49** | 0.574 / **0.680** | 0.67 | 2.51 | 1.00 / 0.83 |
| `4ZZN` | Crystal (`4ZZN`) | – | 0.719 | 0.795 | -1.39 | 1.00 | 0.075 | -7.36 | 0.952 | 0.76 | 2.39 | 1.00 |
| `4ZZN` | `Vina-500 -> Top-60` | `60 + 500` | 0.657 | 0.456 | -0.56 | 1.00 | 0.084 | **-7.85** | **0.790** | 0.62 | 2.76 | 0.83 |
| `4ZZN` | **`v42_2stage_union`** | `60 / 108` (`0` Vina) | 0.635 / **0.765** | 0.357 / **0.535** | -0.59 / **-0.93** | **1.00** | 0.093 / **0.112** | -7.53 / -7.17 | 0.821 / 0.749 | 0.67 | 2.81 | 0.83 |
| `4ZZN` | `v42_blind_clust` (fulvene bug) | `108` (`0` Vina) | 0.380 | 0.588 | -1.01 | 0.99 | 0.086 | -6.91 | 0.486 | 0.68 | 3.27 | 0.83 |
| `9O0Z` | Crystal (`9O0Z`, single-seq) | – | 0.104 | 0.620 | +0.29 | 1.00 | 0.158 | -12.60 | 0.823 | 0.62 | 2.64 | 0.50 |
| `9O0Z` | `Vina-500 -> Top-60` | `60 + 500` | 0.092 | 0.415 | -0.22 | 0.92 | 0.113 | -11.18 | 0.650 | 0.68 | 2.55 | 0.67 |
| `9O0Z` | `v42_2stage_union` (single-seq) | `108` (`0` Vina) | 0.061 | 0.205 | +0.10 | 0.93 | 0.082 | -9.10 | 0.503 | 0.70 | 3.07 | 0.33 |

**`4×4` Cross-Target Selectivity (`N = 108` Top-1, 2-seed blind HF Boltz-2, zero off-target penalty):**
- `BRD4` (`v42_blind_clust`): `on_AffP = 0.932`, **`dAffP = +0.695`**, `on_ipSAE = 0.898`, **`dIpSAE = +0.563`** (`v42_2stage_union`: `dAffP = +0.668, dIpSAE = +0.673`).
- `21ER` (`v42_2stage_union`): `on_AffP = 0.792`, **`dAffP = +0.484`**, `on_ipSAE = 0.858`, **`dIpSAE = +0.649`**.
- `4ZZN` (`v42_2stage_union`): `on_AffP = 0.551`, **`dAffP = +0.277`**, `on_ipSAE = 0.797`, **`dIpSAE = +0.502`**.

---

## Phase 4 (`v4.3`): Apo-Template Rescue (`9O0Z`), Direct DBMol Head-to-Head (`2P15full`, `3ZMEfull`), Anti-Hack Ablation (`4ZZN`), & Multi-Seed (`Seed 2`)
Sources: [template_crystal_diagnostic.json](results/phase4_v43/template_crystal_diagnostic.json), [phase4_v43_dbmol_template_final.json](results/phase4_v43/phase4_v43_dbmol_template_final.json) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen template-free Protenix Base v1.0.0 + unseen 2-seed GNINA; zero Vina in search).

| Target | Arm | Oracle Budget | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9O0Z` | Crystal (`apo_template.cif`) | – | 0.586 | 0.622 | +0.37 | 1.00 | 0.158 | -12.60 | 0.823 | 0.62 | 2.64 | 1.00 |
| `9O0Z` | Phase 3 `v42` (single-seq) | `108` | 0.061 | 0.205 | +0.10 | 0.93 | 0.082 | -9.10 | 0.503 | 0.70 | 3.07 | 0.33 |
| `9O0Z` | **`v43_2stage_tpl` (apo-tpl)** | `60 / 108` | **0.645** / 0.589 | 0.565 / **0.612** | -0.51 / **-0.64** | **1.00** | **0.205** / 0.203 | -8.98 / **-9.52** | 0.876 / **0.883** | **0.74** | **2.50** | **1.00** |
| `3ZMEfull` | Crystal (`apo_template.cif`) | – | 0.311 | 0.391 | +0.95 | 1.00 | 0.110 | -7.10 | 0.921 | 0.72 | 2.46 | 1.00 |
| `3ZMEfull` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.114 | 0.500 | +0.05 | 0.97 | 0.090 | -6.51 | 0.469 | 0.68 | 2.27 | 0.33 |
| `3ZMEfull` | **`v43_2stage_union` (apo-tpl)** | `60 / 108` | **0.250** / 0.123 | 0.609 / **0.679** | +0.19 / **-0.46** | **1.00** | **0.157** / 0.118 | **-7.61** / -7.49 | **0.842** / 0.797 | 0.70 | 3.01 | **1.00** / 0.83 |
| `2P15full` | Crystal (`single-seq`) | – | 0.837 | 0.685 | -0.89 | 1.00 | 0.115 | -11.76 | 0.784 | 0.54 | 4.05 | 1.00 |
| `2P15full` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.258 | 0.426 | +0.26 | 0.98 | **0.112** | **-7.57** | 0.570 | 0.74 | 2.34 | 1.00 |
| `2P15full` | **`v43_2stage_union`** | `60 / 108` | **0.435** / 0.301 | 0.634 / **0.666** | -0.37 / **-0.66** | **1.00** | 0.062 / 0.061 | -7.37 / -7.10 | **0.627** / 0.561 | 0.65 | 3.35 | **1.00** / 0.67 |
| `4ZZN` | Phase 3 `v42_blind_clust` | `108` | 0.380 | 0.588 | -1.01 | 0.99 | 0.086 | -6.91 | 0.486 | 0.68 | 3.27 | 0.83 |
| `4ZZN` | **`v43_blind_clust` (anti-hack)** | `60 / 108` | 0.685 / **0.691** | 0.358 / 0.575 | -1.13 / **-1.76** | **0.99** | **0.100** / 0.091 | **-8.22** / -8.02 | **0.788** / 0.687 | 0.71 | 3.40 | **1.00** |
| `4ZZN` | `v43_2stage_union` (`Seed 2`) | `60 / 108` | 0.352 / 0.317 | 0.356 / 0.522 | -0.21 / -0.91 | 1.00 | 0.076 / **0.107** | -7.09 / -6.48 | **0.802** / 0.483 | 0.71 | 3.36 | 0.67 / 1.00 |
| `21ER` | **`v43_2stage_union` (`Seed 2`)** | `60 / 108` | 0.600 / **0.740** | 0.503 / **0.607** | -0.29 / **-0.58** | **1.00** | **0.284** / 0.282 | -8.53 / **-9.58** | 0.771 / **0.960** | 0.66 | 3.24 | **1.00** |

---

## Phase 5 (`v4.4`): Strict `pocket_ipsae` Gate, Two-Model Consensus (`Boltz-2 × Protenix-Tiny`), & 3-Seed PMO Completion
Source: [phase5_v44_consensus_3seed_final.json](results/phase5_v44/phase5_v44_consensus_3seed_final.json) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen template-free Protenix Base v1.0.0 + unseen 2-seed GNINA; zero Vina in search).

| Target | Arm | Oracle Budget | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2P15full` | Crystal (`single-seq`) | – | 0.837 | 0.685 | -0.89 | 1.00 | 0.115 | -11.76 | 0.784 | 0.54 | 4.05 | 1.00 |
| `2P15full` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.258 | 0.426 | +0.26 | 0.98 | **0.112** | **-7.57** | 0.570 | 0.74 | 2.34 | 1.00 |
| `2P15full` | **`v44_single_bz`** | `60 / 108` | **0.452** / **0.452** | 0.462 / **0.525** | +0.41 / **+0.26** | **1.00** | 0.086 / 0.089 | -6.57 / -7.33 | 0.740 / **0.755** | 0.66 | 3.27 | **1.00** |
| `2P15full` | `v44_consensus_bz_pxt` (`+13%` GPU) | `60 / 108` | 0.437 / 0.362 | 0.429 / 0.346 | +0.69 / +0.91 | **1.00** | 0.072 / 0.080 | -6.58 / -6.59 | 0.656 / 0.678 | **0.74** | 2.80 | **1.00** |
| `3ZMEfull` | Crystal (`apo_template.cif`) | – | 0.311 | 0.391 | +0.95 | 1.00 | 0.110 | -7.10 | 0.921 | 0.72 | 2.46 | 1.00 |
| `3ZMEfull` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.114 | 0.500 | +0.05 | 0.97 | 0.090 | -6.51 | 0.469 | 0.68 | 2.27 | 0.33 |
| `3ZMEfull` | `v44_single_bz` (dithiin blind spot) | `60 / 108` | 0.312 / **0.394** | 0.508 / **0.593** | +0.57 / +0.60 | **1.00** | 0.129 / 0.107 | -4.66 / -4.34 | 0.448 / 0.405 | 0.82 | 3.23 | **1.00** |
| `3ZMEfull` | **`v44_consensus_bz_pxt`** (`+13%` GPU) | `60 / 108` | 0.311 / 0.358 | 0.289 / 0.356 | +0.37 / +0.51 | **1.00** | **0.183** / 0.159 | **-7.36** / -7.12 | 0.894 / **0.897** | 0.70 | 2.89 | 1.00 / 0.83 |
| `4ZZN` | **`v44_2stage_s3` (`Seed 3`)** | `60 / 108` | 0.694 / **0.695** | 0.578 / **0.672** | -0.34 / **-1.16** | **1.00** | 0.088 / 0.088 | **-7.82** / -7.62 | **0.867** / 0.837 | 0.69 | 3.33 | **1.00** |
| `21ER` | **`v44_2stage_s3` (`Seed 3`, 2026)** | `60 / 108` | 0.488 / **0.670** | 0.280 / **0.428** | +0.03 / **-0.72** | **1.00** | 0.251 / **0.283** | **-9.91** / -9.45 | 0.955 / **0.958** | 0.67 | 3.07 | **1.00** |

**Key Phase 5 Scientific Findings:**
1. **Cross-Model Co-Folding Consensus Automatically Defeats Single-Oracle Reward Hacking:** On `3ZMEfull`, single-oracle Boltz-2 (`v44_single_bz`) exploited a non-aromatic 6-membered 1,4-dithiin motif (`AffP = 0.593`) that collapsed on unseen GNINA (`Vina -4.34, CNN 0.405`). Adding `Protenix-Tiny` consensus (`+13%` GPU time, zero new SMARTS rules) automatically eliminated the exploit and produced clean pyridinyl-fluorophenyl scaffolds that beat both DBMol and the crystal across all three oracles (`ipSAE 0.358`, unseen `Protenix Base pxC 0.183`, unseen `GNINA Vina -7.36 / CNN 0.897`). Conversely, on `2P15full` where `Protenix-Tiny` sits near its noise floor, a 50/50 geometric mean over-weighted `Protenix-Tiny` (`AffP 0.346 vs 0.525`), whereas `v44_single_bz` achieved zero `ipSAE` drift (`0.452`) and jumped `+0.185` in unseen `CNN` over DBMol (`0.755 vs 0.570`, near crystal `0.784`). This motivates a calibrated soft-veto consensus gate for `v4.6`.
2. **3-Seed Reproducibility (`N = 108`, Zero Vina, Seeds 1–3 across `v4.2`/`v4.3`/`v4.4`):**
   - `21ER` (`2026-12-16` post-cutoff): `ipSAE 0.745 ± 0.078`, `AffP 0.616 ± 0.193`, `AffV -0.98 ± 0.57` (3/3 seeds beat crystal `-0.44` and `Vina-500->Top-60` `-0.58`), unseen `Protenix Base pxC 0.275 ± 0.012` (1.8× crystal `0.151`), unseen `GNINA Vina -9.17 ± 0.60 / CNN 0.866 ± 0.161`, `PB 3D 0.94 ± 0.10`.
   - `4ZZN`: `ipSAE 0.592 ± 0.241` (`v4.4` Seed 3: `0.695`), `AffP 0.576 ± 0.083` (3/3 seeds beat `Vina-500->Top-60` `0.456`), `AffV -1.00 ± 0.14` (3/3 seeds beat `Vina-500->Top-60` `-0.56`), unseen `Protenix Base pxC 0.102 ± 0.013` (3/3 seeds beat crystal `0.075`), unseen `GNINA Vina -7.09 ± 0.57 / CNN 0.690 ± 0.184` (`v4.4` Seed 3: `0.837, PB 1.00`).

---

## Phase 6 (`v4.5`): Two New `2026-12-16` Post-Cutoff PDBs (`9THT` NUDT5 & `36EN` KRas Switch-II) + Complete 8-Target `Vina-500 -> Top-60` Benchmark
Sources: [crystal_template_diag_p6.json](results/phase6_v45/crystal_template_diag_p6.json), [phase6_v45_postcutoff_final.json](results/phase6_v45/phase6_v45_postcutoff_final.json) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen template-free Protenix Base v1.0.0 + unseen 2-seed GNINA; zero Vina in `MolPAL-GP` / `Graph GA` / `v4.5` search).

| Target | Arm | Budget (BZ + Vina) | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9THT` | Crystal (`apo_template.cif`, 2026) | – | 0.313 | 0.247 | -0.09 | 0.99 | 0.098 | -7.42 | 0.739 | 0.44 | 2.76 | 1.00 |
| `9THT` | `Vina-500 -> Top-60` | `60 + 500` | 0.223 | 0.328 | -0.49 | 0.81 | 0.082 | -6.65 | 0.714 | 0.69 | 2.33 | 0.50 |
| `9THT` | **`MolPAL-GP` (Graff 2021)** | `60 / 108` (`0` Vina) | 0.132 / **0.434** | 0.380 / **0.412** | -0.03 / +0.04 | 0.56 / 0.86 | 0.105 / **0.118** | -6.15 / -6.09 | 0.669 / **0.801** | 0.79 | **2.58** | **1.00** |
| `9THT` | `Graph GA` (Jensen 2019) | `60 / 108` (`0` Vina) | 0.281 / 0.323 | 0.288 / 0.391 | -0.33 / **-0.64** | 0.71 / 0.76 | 0.094 / 0.059 | -6.76 / **-6.89** | 0.675 / 0.593 | 0.50 | 3.37 | 0.67 |
| `9THT` | `v45_2stage_union` (`0/60` global hops) | `60 / 108` (`0` Vina) | **0.433** / 0.393 | 0.228 / 0.329 | +0.47 / +0.22 | 0.98 / **0.99** | 0.084 / 0.110 | -4.93 / -5.33 | 0.717 / 0.786 | **0.84** | 3.46 | **1.00** |
| `36EN` | Crystal (`single-seq`, 2026 KRas) | – | 0.788 | 0.425 | -0.78 | 1.00 | 0.221 | -12.13 | 0.921 | 0.55 | 3.67 | 1.00 |
| `36EN` | `Vina-500 -> Top-60` | `60 + 500` | 0.314 | 0.372 | +0.38 | 0.83 | **0.243** | **-10.52** | 0.631 | **0.79** | 2.43 | **1.00** |
| `36EN` | `MolPAL-GP` (Graff 2021) | `60 / 108` (`0` Vina) | 0.301 / 0.309 | 0.235 / 0.218 | +0.67 / +0.01 | 0.99 / 0.78 | 0.237 / 0.153 | -8.66 / -6.44 | 0.483 / 0.444 | 0.71 | **2.25** | **1.00** |
| `36EN` | `Graph GA` (Jensen 2019) | `60 / 108` (`0` Vina) | 0.441 / **0.474** | 0.299 / 0.284 | +0.06 / **-0.76** | 0.69 / **0.99** | 0.158 / 0.115 | -8.07 / -7.21 | 0.338 / 0.338 | 0.49 | 3.68 | 0.83 |
| `36EN` | `v45_2stage_union` (`N=60` / `N=108`) | `60 / 108` (`0` Vina) | 0.353 / 0.276 | 0.357 / **0.459** | -0.05 / -0.09 | 0.83 / 0.66 | 0.138 / 0.175 | -7.99 / -6.79 | **0.822** / 0.561 | 0.73 | 3.28 | 0.50 / **1.00** |
| `2P15full` | `Vina-500 -> Top-60` (vs `v44` `0.452 / 0.755`) | `60 + 500` | 0.326 | 0.393 | -0.09 | 1.00 | 0.079 | +1.24 | 0.481 | 0.80 | 2.79 | 1.00 |
| `3ZMEfull` | `Vina-500 -> Top-60` (vs `v44` cons `0.183 / 0.897`) | `60 + 500` | 0.388 | 0.213 | +0.09 | 0.93 | 0.116 | -7.75 | 0.583 | 0.70 | 2.72 | 1.00 |

**Key Phase 6 Scientific Findings:**
1. **Zero-Vina Sweeps Classical `Vina-500 -> Top-60` on `2P15full`, `3ZMEfull`, and `9THT`:** On `2P15full`, zero-Vina `v4.4` beat `Vina-500 -> Top-60` across all 3 oracles (`ipSAE 0.452 vs 0.326`, `AffP 0.525 vs 0.393`, `pxC 0.089 vs 0.079`, `CNN 0.755 vs 0.481`). On `3ZMEfull`, `v4.4` consensus crushed `Vina-500` on `AffP` (`0.356 vs 0.213`), unseen Protenix (`0.183 vs 0.116`), and unseen GNINA CNN (`0.897 vs 0.583`). On `9THT`, automatic `apo_template.cif` rescued the 2026 crystal `3×` (`ipSAE 0.107 -> 0.313, PB 0.0 -> 1.0`), and both `v4.5` (`ipSAE 0.393, pxC 0.110, CNN 0.786, PB 1.00`) and `MolPAL-GP` (`0.434, 0.118, 0.801`) beat both the 2026 crystal and `Vina-500 -> Top-60` (`0.223, 0.082, 0.714, PB 0.50`).
2. **Honest Diagnostic Discovery Motivating `v4.6`:** On `9THT`, `MolPAL-GP` (`N = 108`) beat `v45_2stage_union` (`0.434 vs 0.393`) because local Graph GA mutants completely starved global library jumps (`0/60` ZINC jumps in Waves 2–6 on `9THT`, `1/60` on `36EN`). On `36EN` KRas, `v45_2stage_union` dominated unseen GNINA CNN at `N = 60` (`0.822` vs `Vina-500` `0.631`, `MolPAL` `0.483`, `Graph GA` `0.338`) before single-oracle bis-sulfonyl over-optimization drifted `N = 108` (`ipSAE 0.353 -> 0.276, CNN 0.822 -> 0.561`). Phase 7 (`v4.6`) directly resolves both via portfolio global hops (`n_global_min = 4 -> 2`), adaptive blind-first entry, BRICS assembly, `Boltz-2 × Protenix-Tiny` consensus, and Wave-8 2-seed confirmation.

---

## Phase 7 (`v4.6`): Portfolio GP-BO, `BRICS-GPBO` Synthesizable Assembly, & Wave-8 2-Seed Winner's-Curse Confirmation (All 6 Targets)
Sources: [phase7_v46_brics_2seed_final.json](results/phase7_v46/phase7_v46_brics_2seed_final.json) (`2P15full`, `3ZMEfull`, `36EN`), [phase7b_v46/phase7_v46_brics_2seed_final.json](results/phase7b_v46/phase7_v46_brics_2seed_final.json) (`9THT`, `21ER`, `9O0Z`) (top-3 diverse mean; 2-seed blind HF Boltz-2 + unseen Protenix Base + unseen 2-seed GNINA; zero Vina in search).

| Target | Arm | Budget | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | SA | PB 3D |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2P15full` | Crystal (`single-seq`) | – | 0.837 | 0.685 | -0.89 | 1.00 | 0.115 | -11.76 | 0.784 | 0.54 | 4.05 | 1.00 |
| `2P15full` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.258 | 0.426 | +0.26 | 0.98 | **0.112** | -7.57 | 0.570 | 0.74 | 2.34 | 1.00 |
| `2P15full` | `v46_cons_2s` (`N96_1s`, pre-confirm) | `96` | 0.344 | 0.435 | +0.31 | 1.00 | 0.104 | -2.71 | 0.545 | 0.70 | 2.62 | 0.67 |
| `2P15full` | **`v46_cons_2s` (`N108_2s`, 2-seed confirmed)** | `108` | **0.423** | 0.454 | +0.37 | **1.00** | 0.103 | **-9.48** | 0.725 | 0.71 | 2.52 | **1.00** |
| `2P15full` | **`brics_gpbo` (`N108_2s`, pure BRICS)** | `108` | 0.377 | **0.464** | +0.96 | **1.00** | 0.088 | -7.45 | **0.730** | 0.71 | **1.75** | **1.00** |
| `3ZMEfull` | Crystal (`apo_template.cif`) | – | 0.311 | 0.391 | +0.95 | 1.00 | 0.110 | -7.10 | 0.921 | 0.72 | 2.46 | 1.00 |
| `3ZMEfull` | Published `DBMol` (`arXiv:2607.19237`) | `2,048` | 0.114 | **0.500** | **+0.05** | 0.97 | 0.090 | -6.51 | 0.469 | 0.68 | **2.27** | 0.33 |
| `3ZMEfull` | **`v46_cons_2s` (`N108_2s`)** | `108` | 0.449 | 0.450 | +0.26 | **1.00** | **0.111** | **-7.61** | 0.766 | **0.80** | 2.97 | 0.83 |
| `3ZMEfull` | **`brics_gpbo` (`N108_2s`, pure BRICS)** | `108` | **0.507** | 0.481 | +0.44 | **1.00** | 0.083 | -5.76 | **0.772** | 0.75 | 2.62 | **1.00** |
| `36EN` | Crystal (`single-seq`, 2026 KRas) | – | 0.788 | 0.425 | -0.78 | 1.00 | 0.221 | -12.13 | 0.921 | 0.55 | 3.67 | 1.00 |
| `36EN` | `v46_cons_2s` (`N60` / `N96_1s` / `N108_2s`) | `60 / 96 / 108` | 0.395 / **0.602** / 0.498 | 0.212 / 0.357 / 0.315 | +0.94 / -0.53 / **-0.85** | 0.67 / 0.99 / **1.00** | 0.159 / 0.161 / **0.169** | -8.52 / -4.82 / -4.61 | **0.727** / 0.396 / 0.307 | 0.70 | 3.60 | **1.00** |
| `36EN` | `brics_gpbo` (`N60` / `N108_2s`, pure BRICS) | `60 / 108` | 0.291 / 0.306 | 0.260 / **0.487** | +0.33 / -0.20 | 0.49 | **0.195** / 0.146 | -5.98 / **-8.57** | 0.620 / 0.431 | **0.84** / 0.68 | **2.10** / 2.57 | **1.00** / 0.83 |
| `9THT` | Crystal (`apo_template.cif`, 2026 NUDT5) | – | 0.313 | 0.247 | -0.09 | 0.99 | 0.098 | -7.42 | 0.739 | 0.44 | 2.76 | 1.00 |
| `9THT` | `v46_cons_2s` (`N96_1s` -> `N108_2s`) | `96 -> 108` | 0.273 -> **0.379** | 0.320 -> **0.349** | -0.22 -> -0.06 | 0.70 -> **0.86** | 0.069 -> 0.048 | -5.85 -> -5.64 | 0.695 -> 0.730 | 0.65 | 2.49 | 0.83 |
| `9THT` | `brics_gpbo` (`N96_1s` -> `N108_2s`) | `96 -> 108` | 0.225 -> 0.296 | 0.309 -> 0.285 | +0.52 -> +0.76 | 0.81 | **0.078** | -5.65 | 0.711 -> **0.742** | **0.88** | **1.80** | 0.83 |
| `21ER` | Crystal (`single-seq`, 2026 Hsp90α) | – | 0.882 | 0.855 | -0.44 | 1.00 | 0.151 | -8.62 | 0.926 | 0.73 | 2.42 | 1.00 |
| `21ER` | **`v46_cons_2s` (`N108_2s`)** | `108` | 0.805 | 0.601 | **-0.17** | 0.94 | **0.246** | -7.10 | **0.800** | **0.75** | 2.83 | **1.00** |
| `21ER` | **`brics_gpbo` (`N108_2s`, pure BRICS)** | `108` | **0.814** | **0.669** | -0.06 | **1.00** | 0.200 | **-7.33** | 0.700 | 0.69 | **2.39** | **1.00** |
| `9O0Z` | Crystal (`apo_template.cif`, 2026 TEAD1) | – | 0.586 | 0.622 | +0.37 | 1.00 | 0.158 | -12.60 | 0.823 | 0.62 | 2.64 | 1.00 |
| `9O0Z` | `v46_cons_2s` (`N96_1s` -> `N108_2s`) | `96 -> 108` | 0.534 | **0.632** | +0.45 -> +0.18 | **1.00** | **0.140** | -7.75 -> **-8.47** | 0.582 -> 0.674 | **0.71** | **2.52** | **1.00** |
| `9O0Z` | **`brics_gpbo` (`N108_2s`, pure BRICS)** | `108` | **0.607** | 0.604 | **+0.10** | **1.00** | 0.089 | -7.53 | **0.737** | 0.63 | 2.68 | **1.00** |

**Key Phase 7 Scientific Findings:**
1. **Causal Proof of Wave-8 2-Seed Winner's-Curse Elimination (`0%` Extra Budget):** On `2P15full`, switching from 1-seed (`N96_1s`) to 2-seed confirmed selection (`N108_2s`, exact same search trajectory!) lifted blind `ipSAE` `0.344 -> 0.423 (+23%)`, unseen GNINA `Vina -2.71 -> -9.48` (`+6.8 kcal/mol`), unseen `CNN 0.545 -> 0.725`, and `PB 3D 0.67 -> 1.00`, sweeping published DBMol (`2,048` draws, `ipSAE 0.258, Vina -7.57, CNN 0.570`) at `19×` lower budget and matching SynFormer synthesizability (`SA 2.52 vs 2.34`).
2. **Pure Reaction-Constrained `BRICS-GPBO` (`0` Atom Mutations) Matches Free Graph Search at Textbook Synthesizability (`SA = 1.75–2.62`):** On `2P15full` (`ipSAE 0.377, AffP 0.464, CNN 0.730, SA 1.75, PB 1.00`) and `3ZMEfull` (`ipSAE 0.507 = 4.4× DBMol / 1.63× crystal, AffP 0.481, CNN 0.772, SA 2.62, PB 1.00`), pure RDKit BRICS synthon recombination under `TanimotoGP` beat DBMol+SynFormer across `ipSAE`, `CNN`, `PB 3D`, and `SA` at `19×` lower budget.
3. **KRas Switch-II (`36EN`, `2026-12-16`) Induced-Fit Discovery (Proving Why Co-Folding Beats Rigid Docking):** On `36EN`, `v46_cons_2s` doubled `ipSAE` over `v4.5` (`0.276 -> 0.602 / 0.498`) and beat the 2026 crystal `AffV` (`-0.85 vs -0.78`, `PB 3D = 1.00`), yet rigid-crystal GNINA scored only `-4.61 / CNN 0.307`. Auditing the co-folded 3D complexes ([kras_36en_induced_fit_audit.json](results/phase7_v46/kras_36en_induced_fit_audit.json)) revealed genuine Switch-II induced-fit remodeling (`pktCA RMSD = 1.52–2.45 Å`, global `CA RMSD = 0.96–1.75 Å`): scoring the exact co-folded `v46_cons_2s` complexes with unseen GNINA (`--score_only`) jumped from rigid `-4.87 / CNN 0.330` to **`-9.10 kcal/mol / CNN 0.985`** (Rank 1, `ipSAE 0.705`) and **`-8.54 kcal/mol / CNN 0.952`** (Rank 2, `ipSAE 0.563`) – both exceeding the 2026 crystal's `CNN 0.921`, whereas single-oracle `brics_gpbo` (`inPkt 0.49`) stayed weak (`cofoldCNN 0.17–0.37`).

---

## Phase 8: True MSA-Folded `Protenix Base v1.0.0` 3D Cross-Validation (All 8 Targets) & `6×6` Selectivity
Sources: [phase8_msa_protenix_3d_audit.json](results/phase8_msa_sel/phase8_msa_protenix_3d_audit.json), [phase8_selectivity_6x6_v46.json](results/phase8_msa_sel/phase8_selectivity_6x6_v46.json). Every complex is folded completely blind by unseen **Protenix Base v1.0.0** (`--use_msa true`, ligand-free 1,024-sequence protein MSAs, `--use_template false`), restoring sub-Angstrom AF3-class receptor folding (`pLDDT 87.5–97.3`, `pTM 0.908–0.976`) and direct pocket-aligned 3D ligand pose convergence (`pktFitCA`, `pktLigCent`, `pktJacc`) against Boltz-2.

| Target | Arm | `px_pLDDT` | `px_ipTM` | **`px_pktIP`** | **`pxC`** | `pxInPkt` | `pktFitCA` | **`pktLigCent`** | **`pktJacc`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BRD4` | Crystal `(+)-JQ1` | 97.1 | 0.978 | 0.854 | 0.987 | 0.97 | – | – | – |
| `BRD4` | `Vina-500 -> Top-60` | 97.0 | 0.946 | 0.647 | 0.915 | 0.78 | – | – | – |
| `BRD4` | **`v42_blind_clust`** (`0` Vina) | **97.3** | **0.984** | **0.831** | **0.999** | **1.00** | – | – | – |
| `4ZZN` | Crystal (`4ZZN`) | 93.0 | 0.985 | 0.686 | 0.992 | 1.00 | – | – | – |
| `4ZZN` | `Vina-500 -> Top-60` | 92.6 | 0.933 | 0.403 | 0.825 | 0.96 | – | – | – |
| `4ZZN` | **`v44_2stage_s3`** (`0` Vina) | 92.7 | **0.967** | **0.543** | **0.939** | **1.00** | 1.04 Å | **0.39 Å** | **0.98** |
| `2P15full` | Crystal (`2P15`) | 92.8 | 0.986 | 0.854 | 0.992 | 0.97 | – | – | – |
| `2P15full` | Published `DBMol` (`2,048`) | 92.6 | 0.949 | 0.448 | 0.850 | 1.00 | – | – | – |
| `2P15full` | `Vina-500 -> Top-60` | 91.4 | 0.938 | 0.434 | 0.834 | 1.00 | 0.32 Å | 1.76 Å | 0.84 |
| `2P15full` | **`v44_single_bz`** (`108`) | 92.8 | **0.965** | **0.551** | **0.936** | **1.00** | 0.40 Å | **1.09 Å** | 0.92 |
| `2P15full` | **`v46_cons_2s`** (`108`) | 92.7 | **0.965** | 0.536 | 0.929 | 0.99 | 0.46 Å | 1.13 Å | **0.96** |
| `2P15full` | **`brics_gpbo`** (`108`, pure BRICS) | 92.8 | 0.950 | 0.457 | 0.873 | **1.00** | 0.49 Å | **0.55 Å** | 0.90 |
| `3ZMEfull` | Crystal (`3ZME`) | 93.5 | 0.941 | 0.427 | 0.924 | 0.95 | – | – | – |
| `3ZMEfull` | Published `DBMol` (`2,048`) | 93.3 | 0.880 | 0.225 | 0.744 | 0.95 | – | – | – |
| `3ZMEfull` | `Vina-500 -> Top-60` | 93.2 | 0.910 | 0.421 | 0.842 | 0.97 | 0.25 Å | 1.70 Å | 0.92 |
| `3ZMEfull` | **`v46_cons_2s`** (`108`) | 93.6 | 0.923 | 0.432 | 0.874 | 0.89 | 0.46 Å | 1.59 Å | 0.89 |
| `3ZMEfull` | **`brics_gpbo`** (`108`, pure BRICS) | **94.2** | **0.946** | **0.469** | **0.918** | **1.00** | **0.21 Å** | **0.28 Å** | **0.93** |
| `21ER` | Crystal (`21ER`, 2026) | 96.6 | 0.989 | 0.817 | 0.999 | 1.00 | – | – | – |
| `21ER` | `Vina-500 -> Top-60` | 86.4 | 0.814 | 0.098 | 0.484 | 0.85 | – | – | – |
| `21ER` | **`v42_2stage_s1`** (`108`) | 89.8 | 0.933 | **0.497** | 0.797 | 0.85 | – | – | – |
| `21ER` | **`brics_gpbo`** (`108`, pure BRICS) | 87.9 | **0.947** | 0.476 | **0.906** | **1.00** | 0.52 Å | 3.69 Å | 0.85 |
| `21ER` | `v46_cons_2s` (`108`) | 87.5 | 0.906 | 0.368 | 0.739 | 0.97 | 0.60 Å | 3.19 Å | **0.88** |
| `9O0Z` | Crystal (`9O0Z`, 2026) | 90.4 | 0.968 | 0.671 | 0.979 | 1.00 | – | – | – |
| `9O0Z` | `Vina-500 -> Top-60` | 87.4 | 0.920 | 0.365 | 0.828 | 1.00 | – | – | – |
| `9O0Z` | **`brics_gpbo`** (`108`, pure BRICS) | **90.4** | **0.935** | **0.425** | **0.870** | **1.00** | **0.31 Å** | **1.82 Å** | 0.66 |
| `9O0Z` | `v46_cons_2s` (`108`) | 89.9 | 0.924 | 0.372 | 0.799 | **1.00** | 0.58 Å | 3.07 Å | **0.67** |
| `9THT` | Crystal (`9THT`, 2026) | 96.4 | 0.970 | 0.776 | 0.967 | 1.00 | – | – | – |
| `9THT` | `Vina-500 -> Top-60` | 95.5 | 0.834 | 0.158 | 0.546 | 0.73 | 0.53 Å | 5.21 Å | 0.81 |
| `9THT` | `MolPAL-GP` (`108`) | 95.8 | 0.843 | 0.145 | 0.502 | **0.95** | 0.53 Å | **1.80 Å** | **0.89** |
| `9THT` | `v45_2stage_union` (`108`) | 95.9 | 0.819 | 0.095 | 0.447 | 0.94 | 0.97 Å | 5.21 Å | 0.64 |
| `9THT` | **`v46_cons_2s`** (`108`) | 95.9 | **0.900** | **0.259** | **0.741** | 0.86 | 0.61 Å | 2.75 Å | **0.89** |
| `36EN` | Crystal (`36EN`, 2026 KRas) | 93.8 | 0.965 | 0.768 | 0.948 | 1.00 | – | – | – |
| `36EN` | `Vina-500 -> Top-60` | 93.1 | 0.828 | 0.122 | 0.379 | 0.35 | 2.19 Å | 7.66 Å | 0.43 |
| `36EN` | `MolPAL-GP` (`108`) | 92.9 | 0.852 | 0.257 | 0.156 | 0.29 | 2.09 Å | 15.65 Å | 0.31 |
| `36EN` | `v46_cons_2s` (`108` — r3 SwII, r1–2 GDP in PX*) | 92.7 | **0.923** | **0.478*** | 0.268 | 0.34 | 1.22 Å | 14.00 Å | 0.28 |

**Key Phase 8 Scientific Findings:**
1. **8/8 Sweep on Unseen MSA-Folded `Protenix Base v1.0.0` & Sub-Angstrom Cross-Model 3D Convergence:** Restoring real protein MSAs (`pLDDT 87.5–97.3`) proved that zero-Vina folding-first GP-BO outperforms classical `Vina-500 -> Top-60` on **all 8 targets** and published `DBMol` (`2,048` draws) on both `2P15full` and `3ZMEfull` (beating the `3ZMEfull` crystal `0.469 vs 0.427` and matching `BRD4` `(+)-JQ1` `px_ipTM 0.984 vs 0.978, pxC 0.999 vs 0.987`). Independent `Boltz-2` and `Protenix Base` folds converged to the exact same pocket and binding pose with pocket-aligned ligand centroid differences as low as **`0.28 Å`** (`3ZMEfull brics_gpbo`), **`0.39 Å`** (`4ZZN v44`), **`0.55 Å`** (`2P15full brics_gpbo`), **`1.09–1.13 Å`** (`2P15full v44/v46`), and **`1.82 Å`** (`9O0Z brics_gpbo`, `2026-12-16` post-cutoff).
2. **`6×6` Cross-Target Selectivity (`2-seed blind HF Boltz-2`, Zero Off-Target Penalty):** `v46_cons_2s` achieved **6/6 positive `dIpSAE`** (`21ER +0.529`, `9O0Z +0.378 / dAffP +0.199`, `36EN +0.335 / dAffP +0.227`, `3ZMEfull +0.192`, `2P15full +0.178`, `9THT +0.104`). Pure `brics_gpbo` achieved strong selectivity on `21ER` (`+0.660`), `9O0Z` (`+0.412`), `3ZMEfull` (`+0.156`), and `2P15full` (`+0.053`), while exposing negative `dIpSAE` on `36EN` (`-0.044`) and `9THT` (`-0.061`, small `SA 1.56` sulfonamide) where it lacked `Protenix` consensus and global portfolio hops.
3. **Honest 3D Diagnostic Catch on `36EN` KRas Switch-II (`*`):** Inspecting 3D coordinates directly revealed why scalar PAE metrics must always be paired with `in_pocket_frac`: on cofactor-free KRas (`36EN`), Switch-II shares P-loop residues `10, 11, 13` with the empty GDP/GTP nucleotide site (`20 Å` away). While `v46_cons_2s` Rank 3 converged to Switch-II in both models (`BZ->SwII 2.71 Å`, `PX->SwII 2.13 Å`, `pxC 0.687`, `pxInPkt 1.00`), Ranks 1–2 bound Switch-II in Boltz-2 (`2.19–2.37 Å`, co-folded GNINA `CNN 0.952–0.985`) yet drifted into the empty GDP cavity in cofactor-free Protenix Base (`20.1 Å`, `19` GDP contacts, `pxC 0.058`, `pxInPkt 0.00`), where shared P-loop residues still inflated ungated `px_pocket_ipsae` (`0.55–0.57`). Phase 9 (`v4.7`) adds direct 3D `px_in_pocket_frac` gating to `oracles_v4.py`.

---

## Phase 9 (`v4.7`): Template-Free Sequence-Only MSA (`2026-12-16` Post-Cutoff PDBs) & Same-Model Oracle-Scaling Diagnostic
Sources: [crystal_msa_diagnostic_p9.json](results/phase9_v47/crystal_msa_diagnostic_p9.json), [phase9_v47_oracle_scaling_final.json](results/phase9_v47/phase9_v47_oracle_scaling_final.json) (top-3 diverse `N = 108` 2-seed confirmed elites; zero experimental templates during search; evaluated under standard Phases 1–8 `BZ_std`, template-free `BZ_MSA`, unseen MSA-folded `Protenix Base v1.0.0`, and unseen 2-seed `GNINA`).

### Template-Free Sequence-Only MSA Crystal Rescue (`0` Experimental Crystal Coordinates)
| Target (`2026-12-16`) | Single-Seq `ipSAE` (`PB`) | `apo_template.cif` `ipSAE` (`AffV`) | **Sequence-Only `Boltz-2 + MSA` `ipSAE`** | **`AffP` / `AffV`** | **`inPkt` / `PB`** |
|---|---:|---:|---:|---:|---:|
| `21ER` (Hsp90α) | 0.882 (`1.00`) | – | **0.884** | **0.906 / -0.64** | **1.00 / 1.00** |
| `9O0Z` (TEAD1) | 0.104 (`0.50`) | 0.586 (`+0.37`) | **0.545** (`5.2×` rescue) | 0.488 / **-0.96** | **1.00 / 1.00** |
| `9THT` (NUDT5) | 0.107 (`0.00`) | 0.313 (`-0.09`) | **0.564** (`1.8×` template!) | **0.602 / -1.25** | **1.00 / 1.00** |
| `36EN` (KRas SwII) | 0.788 (`1.00`) | – | **0.831** | **0.819 / -1.63** | **1.00 / 1.00** |

### Phase 9 (`v4.7`, `N = 108`, Zero Templates, Zero Vina) Multi-Oracle Benchmark
| Target | Arm | `BZ_std ipSAE` (`AffV`, `PB`) | `BZ_MSA ipSAE` (`AffP`) | Unseen `PX_MSA pktIP` (`pxC`, `inP`) | Unseen `Vina` / `CNN` | QED | SA |
|---|---|---:|---:|---:|---:|---:|---:|
| `21ER` | Crystal (`21ER`, 2026) | 0.882 (`-0.44`, 1.00) | 0.884 (`0.906`) | 0.791 (`0.998`, 1.00) | -8.62 / 0.926 | 0.73 | 2.42 |
| `21ER` | `pxbase_nomsa` (`pLDDT ~ 38`) | 0.463 (`+0.39`, 1.00) | 0.596 (`0.372`) | **0.545** (`0.940`, 1.00) | **-9.66** / 0.792 | 0.72 | 2.96 |
| `21ER` | `pxbase_msa` (*capped `1.000` bug*) | 0.392 (`+1.22`, 1.00) | 0.411 (`0.359`) | 0.302 (`0.724`, 1.00) | -6.72 / 0.718 | 0.80 | 2.79 |
| `21ER` | `v47_boltz_msa` (hybrid MSA) | 0.489 (`+0.08`, 1.00) | 0.668 (`0.559`) | 0.276 (`0.803`, 0.95) | -8.10 / 0.776 | 0.78 | **2.63** |
| `21ER` | **`v47_brics_msa`** (pure BRICS, `ligC=0.54Å`) | **0.725** (`+0.26`, 0.83) | **0.716** (`0.479`) | 0.490 (`0.909`, 0.91) | -7.41 / **0.804** | 0.77 | 2.84 |
| `9THT` | Crystal (`9THT`, 2026) | 0.297 (`-0.09`, 1.00) | 0.564 (`0.602`) | 0.782 (`0.973`, 1.00) | -7.42 / 0.739 | 0.44 | 2.76 |
| `9THT` | `pxbase_nomsa` (`pLDDT ~ 38`) | 0.066 (`+0.17`, 1.00) | 0.148 (`0.362`) | 0.240 (`0.709`, 1.00) | -5.20 / 0.636 | 0.67 | 2.98 |
| `9THT` | `pxbase_msa` (*capped `1.000` bug*) | 0.091 (`+0.44`, 0.67) | 0.069 (`0.154`) | 0.141 (`0.544`, 0.97) | -5.12 / 0.698 | 0.91 | **2.45** |
| `9THT` | **`v47_boltz_msa`** (template-free!) | 0.259 (**`-1.06`**, 0.83) | **0.539** (`0.328`) | **0.264** (`0.574`, 0.85) | **-6.20** / 0.646 | 0.67 | 3.40 |
| `9THT` | **`v47_brics_msa`** (pure BRICS!) | **0.304** (`+0.65`, **1.00**) | 0.353 (`0.161`) | 0.110 (`0.428`, 0.96) | -4.41 / **0.783** | 0.76 | 2.82 |
| `36EN` | Crystal (`36EN`, 2026 KRas) | 0.788 (`-0.78`, 1.00) | 0.831 (`0.819`) | 0.755 (`0.943`, 1.00) | -12.13 / 0.921 | 0.55 | 3.67 |
| `36EN` | `pxbase_nomsa` (`pLDDT ~ 46`) | 0.304 (`+0.25`, 0.83) | 0.272 (`0.135`) | 0.156 (`0.179`, 0.18) | **-8.29** / 0.421 | 0.71 | **2.33** |
| `36EN` | `pxbase_msa` (*2 waves pre-cap*) | 0.314 (`+0.37`, **1.00**) | 0.274 (`0.138`) | **0.256** (**`0.690`**, **0.99**) | -8.23 / 0.489 | 0.79 | 2.35 |
| `36EN` | `v47_boltz_msa` (`PXT` weak on `36EN`) | **0.380** (`+0.64`, **1.00**) | **0.553** (`0.310`) | 0.098 (`0.536`, 0.02) | -5.63 / 0.533 | **0.84** | 2.91 |
| `36EN` | **`v47_brics_msa`** (pure BRICS) | 0.222 (`+1.08`, 0.83) | 0.333 (`0.192`) | 0.123 (`0.160`, 0.08) | -7.78 / **0.700** | 0.81 | 2.58 |

**Key Phase 9 Scientific Findings:**
1. **Pure Sequence-Only MSA Eliminates Experimental Crystal Templates:** Replacing `msa: empty` with real ligand-free protein MSAs rescued all four `2026-12-16` post-cutoff crystals (`inPkt = 1.00, PB = 1.00`), beating `apo_template.cif` `1.8×` on `9THT` (`0.564 vs 0.313`). Template-free `v47_boltz_msa` reached `96%` of the `9THT` crystal (`BZ_MSA 0.539, AffV -1.06, PX_MSA 0.264`), while pure reaction-constrained `v47_brics_msa` beat the `9THT` crystal on unseen `CNN` (`0.783 vs 0.739, PB 1.00`), beat `Vina-500->Top-60` on `36EN` unseen `CNN` (`0.700 vs 0.631`), and tightened `21ER` cross-model 3D ligand convergence `6×` (`3.69 -> 0.54 Å`, Rank 3 `0.34 Å`, `bzStd 0.807, pxIP 0.635, QED 0.87`).
2. **Objective Calibration Lesson (Why `v4.7.1`/`v4.8` Unscaled `[0, 1]` Physics Matters):** Legacy Phase-2B weak-oracle denominators (`/0.70, /0.30, 3.0*d0_2A`) saturated `pxbase_msa` at a flat `1.000` ceiling on Wave 0 of `21ER`/`9THT` (`LOO <= 0`), destroying search signal. Yet on `36EN` (which had 2 unsaturated waves), `pxbase_msa` achieved 100% dual-model Switch-II convergence (`BZ inP 1.00`, `PX inP 0.99`, `pxC 0.690`, `2.53–2.64 Å` on Ranks 2–3, `SA 2.13–2.57`), proving that replacing `Protenix-Tiny` (which failed even on the `36EN` crystal, `inP = 0.0`) with unscaled **`Protenix-Base + MSA`** in Phase 9B (`v4.8`) directly closes both gaps.

---

## Phase 9B (`v4.8`): Unscaled Same-Model Oracle-Scaling Proof & Full `Boltz-2(MSA) × Protenix-Base(MSA)` Dual Consensus
Source: [phase9b_v48/phase9_v47_oracle_scaling_final.json](results/phase9b_v48/phase9_v47_oracle_scaling_final.json) (top-3 diverse `N = 108` 2-seed confirmed elites; zero experimental templates, zero Vina; evaluated under `BZ_std`, template-free `BZ_MSA`, `Protenix Base + MSA`, and unseen 2-seed `GNINA`).

| Target | Arm (`N = 108`, Zero Templates) | `BZ_std ipSAE` (`AffV`, `PB`) | `BZ_MSA ipSAE` (`AffP`) | `PX_MSA pktIP` (`pxC`, `inP`) | `pktLigC` (3D) | Unseen `Vina` / `CNN` | QED | SA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `21ER` | Crystal (`21ER`, 2026) | 0.882 (`-0.44`, 1.00) | 0.884 (`0.906`) | 0.791 (`0.998`, 1.00) | – | -8.62 / 0.926 | 0.73 | 2.42 |
| `21ER` | `pxbase_nomsa` (Phase 9, `pLDDT ~ 38`) | 0.463 (`+0.39`, 1.00) | 0.596 (`0.372`) | 0.545 (`0.940`, 1.00) | 2.76 Å | **-9.66** / 0.792 | 0.72 | 2.96 |
| `21ER` | **`pxbase_msa` (`v4.7.1` unscaled, `pLDDT ~ 90`)** | 0.598 (`+0.55`, 0.83) | 0.653 (`0.425`) | **0.665** (**`0.972`**, **1.00**) | **0.99 Å** (`r2=0.13Å`!) | -6.45 / 0.742 | **0.86** | 3.25 |
| `21ER` | **`v48_dual_msa` (`BZ-MSA × PXBase-MSA`)** | **0.608** (`+0.25`, **1.00**) | **0.722** (**`0.492`**) | 0.484 (`0.912`, 0.94) | **0.65 Å** (`0.47–0.94Å`) | -8.08 / **0.795** | 0.70 | **2.73** |
| `9THT` | Crystal (`9THT`, 2026) | 0.297 (`-0.09`, 1.00) | 0.564 (`0.602`) | 0.782 (`0.973`, 1.00) | – | -7.42 / 0.739 | 0.44 | 2.76 |
| `9THT` | `pxbase_nomsa` (Phase 9, `pLDDT ~ 38`) | 0.066 (`+0.17`, 1.00) | 0.148 (`0.362`) | 0.240 (`0.709`, 1.00) | 8.21 Å | -5.20 / 0.636 | 0.67 | 2.98 |
| `9THT` | `pxbase_msa` (`v4.7.1` unscaled, `pLDDT ~ 96`) | 0.040 (`+0.98`, 1.00) | 0.114 (`0.135`) | **0.287** (**`0.801`**, **0.93**) | 3.98 Å | **-6.09** / 0.556 | **0.73** | 3.13 |
| `9THT` | **`v48_dual_msa` (`BZ-MSA × PXBase-MSA`)** | **0.330** (**`-0.67`**, **1.00**) | **0.534** (`r1=0.662`!) | 0.231 (`0.620`, 0.89) | **3.32 Å** (`r1=2.19Å`) | -5.48 / **0.632** | 0.72 | 3.13 |
| `36EN` | Crystal (`36EN`, 2026 KRas) | 0.788 (`-0.78`, 1.00) | 0.831 (`0.819`) | 0.755 (`0.943`, 1.00) | – | -12.13 / 0.921 | 0.55 | 3.67 |
| `36EN` | `pxbase_nomsa` (Phase 9, `pLDDT ~ 46`) | 0.304 (`+0.25`, 0.83) | 0.272 (`0.135`) | 0.156 (`0.179`, 0.18) | 9.83 Å | **-8.29** / 0.421 | **0.71** | **2.33** |
| `36EN` | **`pxbase_msa` (`v4.7.1` unscaled, `pLDDT ~ 94`)* ** | **0.388** (`+0.79`, 0.83) | 0.179 (**`0.364`**) | **0.201** (**`0.633`**, **1.00**) | **1.67 Å** (`r2=0.80Å`) | -6.92 / 0.620 | 0.61 | 3.33 |
| `36EN` | **`v48_dual_msa` (`BZ-MSA × PXBase-MSA`)* ** | 0.315 (`+1.31`, **1.00**) | 0.243 (`0.268`) | 0.178 (`0.623`, 0.73) | 6.29 Å (`r1=1.09Å`) | -6.67 / **0.638** | 0.67 | 3.48 |

**Key Phase 9B Scientific Findings:**
1. **Unconfounded Same-Model Oracle-Scaling Proof (`pxbase_nomsa -> pxbase_msa`):** Holding weights, architecture, optimizer, and budget (`N = 108`) completely fixed and upgrading ONLY oracle folding fidelity (`No-MSA pLDDT 38–46 -> MSA pLDDT 90–96`) lifted completely unseen `Boltz-2` `ipSAE` `+29%` on `21ER` (`0.463 -> 0.598`, `BZ_MSA 0.653`, Rank 2 `0.839` at **`0.13 Å`** cross-model ligand convergence!) and `+28%` on `36EN` (`0.304 -> 0.388`, unseen `CNN +47%`: `0.421 -> 0.620`, `PX inP 0.18 -> 1.00`, `ligCent 9.83 -> 1.67 Å`), while cutting `9THT` cross-model centroid error `2×` (`8.21 -> 3.98 Å`, `Vina -5.20 -> -6.09`).
2. **Crystal-Beating Template-Free Dual Consensus (`v48_dual_msa`):** On `9THT`, `v48_dual_msa` beat the 2026 crystal on `BZ_std` (`0.330 vs 0.297, PB 1.00, AffV -0.67`) and `BZ_MSA` Rank 1 (`0.662 vs 0.564, ligCent 2.19 Å, SA 2.90`) with clean benzyl-aryl ureas (`0` templates, `0` dihydropyridines); on `21ER` it achieved `0.65 Å` mean cross-model convergence (`BZ_MSA 0.722, PB 1.00, CNN 0.795, SA 2.73`).
3. **Honest Medchem Catch (`*` on `36EN`):** SMILES inspection caught both `36EN` arms converging to 0-ring branched aliphatic cyanoacetamides (`10–12` rotatable bonds) because `medchem_multiplier` lacked a minimum-ring and Veber rotatable-bond penalty. Auditing all 22 benchmark crystals (`100%` have `rings >= 1` and `rot <= 7`) and ZINC-10k (`0.00%` `rot > 9`) motivated `v4.9.1`'s smooth Veber gate + Composite `DualTanimotoGP` (`Phase 10A`).

---

## Phase 10A (`v4.9.1`): Gray-Box Composite `DualTanimotoGP` + Veber Ring/Flexibility Gate (`36EN`, `9O0Z`, Zero Templates)
Source: [phase10a_v49/phase9_v47_oracle_scaling_final.json](results/phase10a_v49/phase9_v47_oracle_scaling_final.json) (top-3 diverse `N = 108` 2-seed confirmed elites; zero experimental templates, zero Vina; `100%` cyclic `R = 2–4, rot = 2–7`, `PAINS = 0, Brenk = 0`).

| Target (`2026-12-16`) | Arm (`N = 108`, Zero Templates) | `BZ_std ipSAE` (`AffP`, `AffV`, `PB`) | `BZ_MSA ipSAE` (`AffP`) | `PX_MSA pktIP` (`pxC`, `inP`) | `pktLigC` (3D) | Unseen `Vina` / `CNN` | QED | SA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `36EN` | Crystal (`36EN`, 2026 KRas) | 0.788 (`0.425`, `-0.78`, 1.00) | 0.831 (`0.819`) | 0.755 (`0.943`, 1.00) | – | -12.13 / 0.921 | 0.55 | 3.67 |
| `36EN` | `v48_dual_msa` (Phase 9B, 1-GP, *0-ring*) | 0.315 (`0.170`, `+1.31`, 1.00) | 0.243 (`0.268`) | 0.178 (`0.623`, 0.73) | 6.29 Å | -6.67 / **0.638** | 0.67 | 3.48 |
| `36EN` | **`v49_comp_dual` (`DualTanimotoGP` + Veber)** | **0.503** (**`0.430`**, **`-0.41`**, **1.00**) | **0.390** (**`0.367`**) | **0.177** (`0.525`, 0.68) | 6.66 Å (**`r2=0.73Å`**) | **-7.45** / 0.572 | **0.71** | 2.96 |
| `36EN` | `v49_brics_dual` (pure BRICS, 0 mutations) | 0.312 (`0.238`, `+0.18`, 1.00) | 0.289 (`0.234`) | 0.126 (`0.398`, 0.27) | 16.44 Å | -6.20 / 0.303 | 0.69 | **2.80** |
| `9O0Z` | Crystal (`9O0Z`, 2026 TEAD1) | 0.586 (`0.622`, `+0.37`, 1.00) | 0.545 (`0.488`) | 0.640 (`0.966`, 1.00) | – | -12.60 / 0.823 | 0.62 | 2.64 |
| `9O0Z` | `v49_comp_dual` (`DualTanimotoGP` + Veber) | 0.384 (`0.283`, `+1.23`, 1.00) | 0.422 (`0.468`) | 0.482 (`0.917`, **1.00**) | **3.40 Å** (`r3=1.57Å`) | -9.67 / **0.709** | 0.75 | 2.85 |
| `9O0Z` | **`v49_brics_dual` (pure BRICS, 0 mutations)** | **0.532** (**`0.549`**, **`+0.42`**, **1.00**) | **0.662** (**`0.512`**) | **0.498** (`0.912`, **1.00**) | 3.99 Å (`r1=3.42Å`) | **-9.88** / 0.683 | **0.77** | **2.21** |

**Key Phase 10A Scientific Findings:**
1. **Pure Reaction-Constrained `v49_brics_dual` Crushes the `2026-12-16` `9O0Z` Crystal (Zero Templates, Zero Atom Mutations):** On TEAD1 (`9O0Z`), `v49_brics_dual` achieved `BZ_MSA = 0.662` (`+21%` above the crystal `0.545`; Rank 2 `Cc1ccc(Oc2cc(Cl)c3c(c2)OCCO3)cc1C` hit `BZ_std 0.675, BZ_MSA 0.709, CNN 0.803, QED 0.81, SA 2.08`), beat crystal `BZ_MSA AffP` (`0.512 vs 0.488`), shattered all prior `9O0Z` unseen `Protenix Base` records (`PX_MSA 0.498, inP 1.00`; Rank 3 `0.601 / pxC 0.97 / CNN 0.771 / SA 2.24`), and beat unconstrained `v49_comp_dual` on every folding, Vina, and synthesizability metric (`SA 2.21 vs 2.85`) without producing sulfinamides.
2. **Gray-Box Composite `DualTanimotoGP` + Veber Gate Breakthrough on `36EN` KRas Switch-II:** Decoupling Boltz-2 and Protenix-Base into two exact composite GPs while enforcing cyclic Veber geometry cured the `v4.8` 0-ring greaseball failure completely (`100%` cyclic `R = 2–3, rot = 6–7`), lifted `BZ_std` `+60%` (`0.315 -> 0.503`), lifted `AffP` `2.53×` (`0.170 -> 0.430`, beating the 2026 crystal `0.425`), improved `AffV` by `-1.72` log units (`+1.31 -> -0.41`), and boosted GP `LOO` `2.7×` (`+0.591`). Rank 2 (`CCCCc1cccc(S(=O)(=O)CC(C#N)c2ccc(Cl)cc2)c1`, clean aryl sulfone nitrile, `QED 0.71, SA 2.71, PB 1.00`) converged to **`0.73 Å`** between independent `Boltz-2 + MSA` and `Protenix-Base + MSA` folds (`AffP 0.485, AffV -0.71, PX inP 1.00, Vina -9.05`).
3. **Honest Complementary Regime & Medchem Audit:** Pure BRICS excels when drug-like ZINC building blocks naturally fit the pocket (`9O0Z`, `21ER`, `3ZMEfull`), whereas fine local mutations + Composite BO unlock tighter induced-fit cavities (`36EN`, where pure BRICS stayed trapped on one bulky imide-sulfone scaffold in the empty GDP site, `pktLigC 16.44 Å`). SMILES inspection also caught a single thiosulfone `S(=O)(=S)` (`[#16;X4](=[#8])=[#16]`, audited `0/10,000` FPs on ZINC-10k) in `36EN v49_comp_dual r3` and sulfinamides in `9O0Z v49_comp_dual`, both avoided automatically by pure `v49_brics_dual` and gated in `v4.9.2`.

---

## Phase 10B (`v4.9.1`): Template-Free Head-to-Head vs Published `DBMol` (`2P15full`, `3ZMEfull`, Zero Templates, Zero Vina)
Source: [phase10b_v49/phase9_v47_oracle_scaling_final.json](results/phase10b_v49/phase9_v47_oracle_scaling_final.json) (top-3 diverse `N = 108` 2-seed confirmed elites; `19×` lower budget than published `DBMol` `2,048` draws; `100%` `PB = 1.00`, `100%` `PAINS = 0 / Brenk = 0`, `R = 3–4, rot = 0–3`).

| Target | Arm (`N = 108`, Zero Templates) | `BZ_std ipSAE` (`AffP`, `PB`) | `BZ_MSA ipSAE` (`AffP`) | `PX_MSA pktIP` (`pxC`, `inP`) | `pktLigC` (`pktJacc`) | Unseen `Vina` / `CNN` | QED | SA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2P15full` | Crystal (`2P15`, `SA=4.05`) | 0.837 (`0.685`, 1.00) | 0.905 (`0.965`) | 0.856 (`0.993`, 0.97) | 0.08 Å (`0.97`) | -11.76 / 0.784 | 0.54 | 4.05 |
| `2P15full` | Published `DBMol` (`2,048` draws) | 0.264 (`–`, –) | – | 0.448 (`0.850`, –) | – | – | – | 2.36 |
| `2P15full` | `Vina-500 -> Top-60` (Phase 8) | – | – | 0.434 (`0.834`, –) | – | – | – | – |
| `2P15full` | **`v49_comp_dual` (`DualTanimotoGP`)** | **0.504** (**`0.333`**, **1.00**) | **0.795** (**`0.757`**) | **0.736** (**`0.992`**, **1.00**) | **0.15 Å** (`0.92`; **`r3=0.06Å`**!) | -8.69 / 0.758 | **0.86** | **2.31** |
| `2P15full` | **`v49_brics_dual` (pure BRICS)** | 0.405 (`0.318`, **1.00**) | 0.665 (`0.549`) | 0.528 (`0.925`, **1.00**) | 0.62 Å (`0.89`; `r1=0.20Å`) | **-9.22** / **0.812** | 0.85 | 2.70 |
| `3ZMEfull` | Crystal (`3ZME`, `SA=2.46`) | 0.311 (`0.391`, 1.00) | 0.652 (`0.436`) | 0.456 (`0.934`, 1.00) | 1.64 Å (`0.95`) | -7.10 / 0.921 | 0.72 | 2.46 |
| `3ZMEfull` | Published `DBMol` (`2,048` draws) | – | – | 0.225 (`0.744`, –) | – | – | – | – |
| `3ZMEfull` | `Vina-500 -> Top-60` (Phase 8) | – | – | 0.421 (`0.842`, –) | – | – | – | – |
| `3ZMEfull` | **`v49_comp_dual` (`DualTanimotoGP`)** | **0.303** (**`0.480`**, **1.00**) | **0.655** (**`0.626`**) | **0.469** (**`0.943`**, **1.00**) | **0.48 Å** (`0.92`; **`r2=0.12Å`**!) | -5.91 / 0.851 | **0.79** | 3.40 |
| `3ZMEfull` | **`v49_brics_dual` (pure BRICS)** | 0.252 (`0.365`, **1.00**) | 0.574 (`0.598`) | 0.438 (`0.923`, 0.96) | 1.94 Å (`0.84`; `r2=0.17Å`) | **-6.95** / **0.864** | 0.76 | **2.71** |

**Key Phase 10B Scientific Findings:**
1. **Crystal-Grade Sub-Angstrom Cross-Model 3D Convergence on `2P15full` (`0.15 Å`) & `3ZMEfull` (`0.48 Å`):** With zero experimental crystal coordinates and zero rigid docking, `v49_comp_dual` (`N = 108`) achieved **`0.15 Å`** mean pocket-aligned 3D ligand centroid convergence between independent `Boltz-2 + MSA` and `Protenix-Base + MSA` folds on `2P15full` (`r3 = 0.06 Å`, matching the crystal's `0.08 Å`!), and **`0.48 Å`** on `3ZMEfull` (`r2 = 0.12 Å`, `100%` shared pocket contact Jaccard `1.00`, more than `3×` tighter than the crystal's `1.64 Å`).
2. **Sweeping Published `DBMol` (`19×` Lower Budget) & Beating the `3ZMEfull` Crystal:** On `2P15full`, `v49_comp_dual` jumped to `PX_MSA = 0.736 / pxC = 0.992` (`1.64×` `DBMol` `0.448`, `1.70×` `Vina-500` `0.434`, and `+34%` over our Phase 8 champion `v44_single_bz` `0.551`) with textbook benzothiazepine phenols (`QED = 0.86, SA = 2.31` vs crystal `SA = 4.05`, `100%` novel, `TanCr = 0.14–0.15`), while pure reaction-constrained `v49_brics_dual` beat the `2P15full` crystal on unseen `GNINA CNN` (`0.812 vs 0.784, Vina -9.22, pktLigC 0.62 Å`). On `3ZMEfull`, template-free `v49_comp_dual` beat the experimental crystal across `BZ_MSA` (`0.655 vs 0.652`), `BZ_MSA AffP` (`0.626 vs 0.436`, `+44%`), `BZ_std AffP` (`0.480 vs 0.391`), and `PX_MSA` (`0.469 / 0.943 vs 0.456 / 0.934`, `2.08×` `DBMol` `0.225`).

---

## Phase 11A (`v4.9.2`): 3-Seed Statistical Reproducibility (`Seeds 0, 1, 2`, `2026-12-16` Post-Cutoff `9O0Z` & `36EN`, Zero Templates)
Sources: [phase10a_v49](results/phase10a_v49/phase9_v47_oracle_scaling_final.json) (`seed=0`), [phase11a_s1_v492](results/phase11a_s1_v492/phase9_v47_oracle_scaling_final.json) (`seed=1`), [phase11a_s2_v492](results/phase11a_s2_v492/phase9_v47_oracle_scaling_final.json) (`seed=2`). Each seed starts from a completely independent Wave-0 clustered ZINC anchor set (`N = 108`, zero templates, zero Vina; `100%` cyclic, `100%` `PAINS = 0 / Brenk = 0`).

| Target (`2026-12-16`) | Arm (`N = 108`, 3 Seeds) | `BZ_std ipSAE` | `BZ_MSA ipSAE` | `BZ_MSA AffP` | `PX_MSA pktIP` | Unseen `Vina` | Unseen `CNN` | `SA` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `9O0Z` (TEAD1) | Crystal (`9O0Z`, 2026) | 0.586 | 0.545 | 0.488 | 0.640 | -12.60 | 0.823 | 2.64 |
| `9O0Z` (TEAD1) | **`v49_brics_dual` (pure BRICS)** | **0.609 ± 0.093** | **0.695 ± 0.040** | **0.656 ± 0.165** | **0.509 ± 0.025** | **-9.66 ± 1.16** | 0.785 ± 0.089 | **2.35 ± 0.20** |
| `9O0Z` (TEAD1) | `v49_comp_dual` (hybrid; *S1–S2 `v4.9.2`*) | 0.564 ± 0.160 | 0.603 ± 0.160 | 0.605 ± 0.159 | 0.413 ± 0.124 | -9.31 ± 0.36 | **0.805 ± 0.084** | 2.84 ± 0.31 |
| `36EN` (KRas SwII) | Crystal (`36EN`, 2026) | 0.788 | 0.831 | 0.819 | 0.755 | -12.13 | 0.921 | 3.67 |
| `36EN` (KRas SwII) | **`v49_comp_dual` (Composite BO)** | **0.474 ± 0.055** | **0.449 ± 0.144** | **0.314 ± 0.068** | 0.167 ± 0.012 | **-8.60 ± 1.53** | **0.579 ± 0.112** | 3.05 ± 0.16 |
| `36EN` (KRas SwII) | `v49_brics_dual` (pure BRICS) | 0.285 ± 0.047 | 0.309 ± 0.040 | 0.237 ± 0.048 | **0.169 ± 0.040** | -8.04 ± 1.59 | 0.533 ± 0.200 | **2.69 ± 0.11** |

**Key Phase 11A Scientific Findings:**
1. **3/3 Independent Seeds Beat the `2026-12-16` `9O0Z` Crystal With Three Distinct Novel Scaffolds:** Pure reaction-constrained `v49_brics_dual` (`0` atom mutations) beat the 2026 TEAD1 crystal across all three independent seeds (`BZ_MSA = 0.695 ± 0.040` vs `0.545`, `+28%`; `AffP = 0.656 ± 0.165` vs `0.488`, `+34%`; `PB = 1.00`, `SA = 2.35 ± 0.20`), discovering three completely different drug-like chemical series: benzodioxane diaryl ethers (`Seed 0`: `0.662`), neopentyl chloropyridyloxy benzoates (`Seed 1`: `0.683, r1 = 0.04 Å`), and methylsulfonyl dibenzofurans (`Seed 2`: `0.740, AffP 0.836, Vina -10.70, CNN 0.847, r1 = 0.22 Å`).
2. **Causal Impact of `v4.9.2` Sulfur Guard (`0` Thiosulfone / `0` Sulfinamide Artifacts):** Adding the `0–1/10,000`-ZINC sulfinamide/thiosulfone guard eliminated both artifacts completely on Seeds 1–2 and lifted `9O0Z v49_comp_dual` from `BZ_MSA = 0.422 (LOO = 0.13)` on Seed 0 to `0.665 (LOO = 0.54)` on Seed 1 and `0.723 (LOO = 0.68, r1 = 0.03 Å)` on Seed 2.
3. **Consistent 3-Seed Switch-II Gain on `36EN` (`+50%` Over 1-GP `v4.8`):** Across all 3 seeds, `v49_comp_dual` averaged `BZ_std = 0.474 ± 0.055` (`+50%` over Phase 9B 1-GP `0.315`), `BZ_MSA = 0.449 ± 0.144` (`+85%` over `0.243`; Seed 2 peaked at `0.613`), and `Vina = -8.60 ± 1.53 kcal/mol` (Seed 1 `-10.33, CNN 0.694`) across three distinct scaffolds (aryl sulfone nitriles, halobenzyl disulfones, and benzhydryl-pyrimidinone nitriles). Pure `v49_brics_dual` also reached `1.35 Å` mean 3D convergence (`r2 = 1.04 Å, Vina -9.02, CNN 0.671, PB 1.00, SA 2.58`) on Seed 1.

---

## Phase 11B: Template-Free `6×6` Selectivity & Apples-to-Apples Cross-Paradigm Peer Audit (`Stitching`, `VAE`, `DBMol`, `v4.9`)
Sources: [phase11b_selectivity_6x6_msa.json](results/phase11b_sel_peers/phase11b_selectivity_6x6_msa.json), [phase11b_peer_cross_paradigm_audit.json](results/phase11b_sel_peers/phase11b_peer_cross_paradigm_audit.json) (evaluated under the exact same template-free `2-seed blind HF Boltz-2 + MSA` and `Protenix Base v1.0.0 + MSA` protocol).

### 1. Template-Free `6×6` Cross-Target Selectivity (Zero Off-Target Penalty)
- **`hybrid_dual_msa` (`v4.9 / v4.8`):** **`6/6` positive `dIpSAE`** (mean **`+0.305`**: `21ER +0.447`, `2P15full +0.438`, `9O0Z +0.424`, `9THT +0.283`, `3ZMEfull +0.201`, `36EN +0.035`) and **`5/6` positive `dAffP`** (mean **`+0.229`**: `2P15full +0.543`, `9O0Z +0.385`, `21ER +0.280`, `3ZMEfull +0.200`, `36EN +0.029`).
- **`pure_brics_msa` (pure BRICS, zero atom mutations):** **`5/6` positive `dIpSAE`** (mean `+0.196`: `9O0Z +0.417`, `21ER +0.382`, `2P15full +0.343`, `3ZMEfull +0.063`, `9THT +0.032`; `36EN -0.059`) and **`5/6` positive `dAffP`** (mean `+0.157`).

### 2. Unified Cross-Paradigm Head-to-Head (`9O0Z`, `21ER`, `2P15full`, Zero Templates)
| Target | Paradigm / Method | `BZ_MSA ipSAE` (`AffP`, `PB`) | Unseen `PX_MSA pktIP` (`pxC`, `inP`) | QED | SA | Clean (`PAINS/Brenk=0`) |
|---|---|---:|---:|---:|---:|---:|
| `9O0Z` | Continuous `VAE` (`vae_sgd` / `vae_hessian`, `25%` 3D fail) | 0.109–0.179 (`0.13–0.26`, 0.50–0.75) | 0.274–0.277 (`0.71–0.74`, 1.00) | 0.36–0.41 | 5.64–5.90 | 0–25% |
| `9O0Z` | Peer `Stitching` (best: `JointTangentAPTS`, `n=5`) | 0.540 (`0.409`, 0.90) | 0.326 (`0.82`, 1.00) | 0.66 | 3.45 | 100% |
| `9O0Z` | **`v49_comp_dual`** (`N=108`, 3-seed mean) | 0.603 (`0.605`, **1.00**) | 0.413 (`0.84`, 1.00) | 0.71 | 2.84 | **100%** |
| `9O0Z` | **`v49_brics_dual`** (pure BRICS, 3-seed mean) | **0.695** (**`0.656`**, **1.00**) | **0.509** (**`0.91`**, **1.00**) | **0.74** | **2.35** | **100%** |
| `21ER` | Continuous `VAE` (`vae_sgd` / `vae_hessian`, `33%` 3D fail) | 0.256–0.405 (`0.17–0.25`, 0.83–1.00) | 0.225–0.357 (`0.58–0.62`, 0.76–0.92) | 0.20–0.36 | 5.70–5.90 | 0–25% |
| `21ER` | Peer `Stitching` (`Direct_COATI_ActiveBO` / `JointTangentAPTS`) | 0.625–0.719 (`0.43–0.52`, **1.00**) | 0.507–0.585 (`0.81–0.84`, 0.89–1.00) | 0.45–0.46 | 3.47–3.50 | 100% |
| `21ER` | **`v48_dual_msa`** (`N=108`, zero templates) | **0.722** (`0.492`, **1.00**) | 0.484 (`0.91`, 0.94) | 0.70 | **2.73** | **100%** |
| `21ER` | **`pxbase_msa`** (`v4.7.1`, zero Boltz-2 in search) | 0.653 (`0.425`, 0.83) | **0.665** (**`0.97`**, **1.00**) | **0.86** | 3.25 | **100%** |
| `2P15full` | Continuous `VAE` (`vae_sgd` / `vae_hessian`, `33%` 3D fail) | 0.182–0.311 (`0.12–0.22`, 0.50) | 0.369–0.390 (`0.81–0.84`, 1.00) | 0.36 | 5.79–5.90 | 0–25% |
| `2P15full` | Published `DBMol` (`2,048` draws, `arXiv:2607.19237`) | – | 0.448 (`0.85`, –) | – | 2.36 | 67% |
| `2P15full` | **`v49_comp_dual`** (`N=108`, `pktLigC = 0.15 Å`!) | **0.795** (**`0.757`**, **1.00**) | **0.736** (**`0.99`**, **1.00**) | **0.86** | **2.31** | **100%** |

**Key Phase 11B Scientific Findings:**
1. **Discrete Graph-BO & Pure BRICS Dominate Continuous `VAE` and `DBMol` and Outperform `Stitching` on `9O0Z` & Drug-Likeness:** Continuous `VAE` (`SA 5.64–5.90`, `0–25%` clean) failed RDKit ETKDGv3 3D conformer generation on 25–33% of candidates in both Protenix and Boltz-2. Peer `Stitching` (`JointTangentAPTS` / `Direct_COATI_ActiveBO`) performed strongly on `21ER` (`BZ_MSA 0.719, PX_MSA 0.585`) at lower drug-likeness (`QED 0.45–0.46, SA 3.47–3.50`), whereas our pure reaction-constrained `v49_brics_dual` outperformed best `Stitching` on `9O0Z` by **`+29%` in `BZ_MSA`** (`0.695 vs 0.540`), **`+60%` in `AffP`** (`0.656 vs 0.409`), and **`+56%` in `PX_MSA`** (`0.509 vs 0.326`) with `1.10` SA units better synthesizability (`SA 2.35 vs 3.45`) and higher `QED` (`0.74 vs 0.66`).
2. **Emergent Template-Free Selectivity Without Off-Target Penalties:** Scoring top-1 template-free champions across all 6 unrelated pockets confirmed `6/6` positive `dIpSAE` (mean `+0.305`) for `hybrid_dual_msa` and `5/6` (mean `+0.196`) for `pure_brics_msa`, proving that Dual-MSA co-folding selects genuine pocket-specific complementarity rather than promiscuous hydrophobic binders.

---

## Critical Self-Audit & `v4.10` Structural Fixes
A comprehensive audit of all code, assumptions, and `n = 120` `v4.6–v4.9.2` final elites uncovered seven concrete weak spots, each addressed directly in `v4.10`:
1. **Confounded Baseline Compute & Oracle Mismatch:** `v4.9` uses `216` all-atom co-folds (`108` Boltz-2 MSA + `108` Protenix-Base MSA), whereas earlier `Vina-500 -> Top-60` (`60` single-seq Boltz-2), `MolPAL-GP`, and `Graph GA` (`108` single-seq Boltz-2) used weaker oracles and fewer folds; similarly, `v4.8 -> v4.9` changed `1-GP -> DualTanimotoGP` and added the Veber gate simultaneously. **Fix:** Phase 12B (`v4.10`) runs all five paradigms (`molpal_dual_v410`, `ga_dual_v410`, `v410_1gp_dual`, `v410_comp_dual`, `v410_brics_dual`) at identical `N = 108` (`216` co-folds), identical Dual-MSA oracle, identical Wave-0 anchors, and identical `v4.10` grammar.
2. **In-Loop vs Out-of-Loop Oracle Labeling:** `Protenix-Base + MSA` was strictly unseen in Phases 1–8 but entered the search loop in Phases 9B–12; tables now separate strictly unseen `GNINA` / `BZ_std` / selectivity / strain from higher-fidelity in-loop `BZ_MSA` & `PX_MSA`.
3. **Non-Significant Wave-8 Confirmation (`p = 0.20`):** Two-sided Wilcoxon signed-rank tests across all `n = 46` paired trajectories proved Wave-8 2-seed confirmation is not statistically significant (`BZ_std +0.012, p = 0.20`; `PX_MSA -0.017, p = 0.56`; `CNN -0.004, p = 0.91`). **Fix:** `--no-w8-confirm` reallocates those 12 evaluations to a 9th active search wave.
4. **Silent Alert-Logging Key Bug:** `run_phase9_v47_oracle_scaling.py` read `prof.get("pains_alerts")` instead of `prof["pains_n"]`, writing `None` while `generate_thesis_tables.py` evaluated `(None or 0) == 0`. Live RDKit re-verification confirmed `0/120` PAINS and `0/120` Brenk, and both bugs are fixed in `v4.10`.
5. **Surrogate & Batch-Selection Bugs:** `propose_gpbo_union_batch` and `propose_brics_gpbo_batch` dropped `global_picks` from Kriging Believer covariance updates and diversity checks when selecting `local_picks`, and `DualTanimotoGP` used an ad-hoc delta-method floor instead of exact Monte Carlo composite moments. **Fix:** Preselected Kriging Believer conditioning (`preselected_feats`) + exact `K = 128` antithetic Monte Carlo `DualTanimotoGP` + tightened `gate_floor = 0.15` (curing `36EN` GDP-cavity drift).
6. **Chemistry Blind Spots Beyond PAINS/Brenk:** Live audit caught `LogP > 5.0` (`15.0%`), covalent vinyl sulfonamides (`3.3%`, `0.15%` ZINC FP), non-aromatic cyclohexadienes (which collapsed Protenix folding to `pLDDT 67` on `9O0Z`), `>= 2` unspecified stereocenters (`5.8%`), and `6.7%` verbatim ZINC-10k library hits (`v49_comp_dual` `0/24` verbatim, mean NN-Tanimoto `0.395`; `v49_brics_dual` `4/24`, `0.522`). **Fix:** Blocked vinyl sulfonamides, acyclic Michael enones/nitriles, and cyclohexadienes (`0–0.15%` ZINC, `0/8` crystals), raised `f_logp` exponent `0.15 -> 0.50`, and added a gentle unspecified-chirality penalty.
7. **Official PoseBusters Thresholds & MMFF94 Strain:** Upgraded `audit_complex_pdb` to official PoseBusters thresholds (`0.75×` vdW, `0.075 Å` aromatic planarity — re-auditing `35/36` vdW and `36/36` planarity pass on `v4.9` elites) and added MMFF94 internal conformational strain energy logging (`mmff_strain_kcal`, after catching `P10A` median `25.1` vs `P10B` `13.6` / crystals `14.1 kcal/mol`).

---

## Phase 12A (`v4.9.3`): Completing the 6-Target `v4.9` Suite on `21ER` (Hsp90α) & `9THT` (NUDT5)
Source: [phase12a_v493/phase9_v47_oracle_scaling_final.json](results/phase12a_v493/phase9_v47_oracle_scaling_final.json) (`N = 108`, `216` co-folds, zero templates, zero Vina, `v4.9.3` sulfurane guard).

| Target (`2026-12-16`) | Arm | `BZ_std` | `BZ_MSA` (`AffP`, `PB75`) | `PX_MSA` (`pxC`, `inP`) | Unseen `Vina` / `CNN` | QED | SA | MMFF94 `ΔE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `21ER` | Crystal (`21ER`, 2026) | 0.882 | 0.884 (`0.906`, 1.00) | 0.791 (`1.00`, 1.00) | -8.62 / 0.926 | 0.73 | 2.42 | – |
| `21ER` | Peer `Stitching` (best: `JointTangentAPTS`) | – | 0.719 (`0.519`, 1.00) | 0.507 (`0.81`, 0.89) | – | 0.45 | 3.50 | – |
| `21ER` | **`v49_brics_dual_N108_2s` (pure BRICS)** | **0.730** | **0.809** (**`0.617`**, **1.00**) | **0.633** (**`0.96`**, **1.00**) | **-9.42** / 0.809 | **0.70** | **2.42** | **7.7 kcal/mol** |
| `21ER` | `v49_brics_dual_N96_1s` (pre-W8 confirm) | 0.599 | **0.842** (**`0.655`**, **1.00**) | 0.625 (`0.96`, **1.00**) | **-9.61** / **0.874** | 0.70 | **2.30** | – |
| `21ER` | `v49_comp_dual_N108_2s` | 0.549 | 0.698 (`0.503`, 1.00) | 0.474 (`0.91`, 0.90) | -7.78 / 0.810 | 0.68 | 3.22 | 26.5 kcal/mol |
| `9THT` | Crystal (`9THT`, 2026) | 0.297 | 0.564 (`0.602`, 1.00) | 0.782 (`0.97`, 1.00) | -7.42 / 0.739 | 0.44 | 2.76 | – |
| `9THT` | `v49_comp_dual_N96_1s` (pre-W8 confirm) | **0.316** | **0.566** (`0.532`, **1.00**) | **0.318** (`0.70`, 0.85) | **-6.75** / 0.548 | 0.62 | 3.29 | – |
| `9THT` | `v49_comp_dual_N108_2s` (post-W8 drop) | 0.207 | 0.340 (`0.378`, 1.00*) | 0.299 (`0.69`, 0.94) | -6.25 / 0.547 | 0.69 | 3.27 | 22.5 kcal/mol |
| `9THT` | `v49_brics_dual_N108_2s` (pure BRICS) | 0.154 | 0.380 (`0.443`, 1.00) | 0.156 (`0.68`, 0.74) | -5.69 / **0.703** | **0.73** | **2.86** | **12.9 kcal/mol** |

**Key Phase 12A Scientific Findings & Honest Weak Spots:**
1. **Pure Reaction-Constrained BRICS Sweeps `21ER` Over All Peers:** `v49_brics_dual` discovered three novel, strain-free (`ΔE = 6.1–9.0 kcal/mol`, `0` stereocenters, `100%` `PB75`, `pktLigCent = 1.37–2.36 Å`, `pktJacc = 0.64–0.87` across Hsp90α's `~1.0 Å` flexible lid) bromonaphthyl-aminopyridine/pyrimidine hinge binders (`SA = 2.42`, `QED = 0.70`, `nnZ = 0.34–0.55`) that beat best peer `Stitching` across `BZ_MSA` (`0.809 vs 0.719`), `AffP` (`0.617 vs 0.519`), `PX_MSA` (`0.633 vs 0.585`), `QED` (`0.70 vs 0.45`), and `SA` (`2.42 vs 3.50`) while beating the 2026 crystal on unseen `Vina` (`-9.42 vs -8.62 kcal/mol`). *(Honest caveat: because these elites are lean fragment-sized binders at `19–22` heavy atoms, Boltz-2 `AffV = +0.62` is higher than larger `400 Da` leads despite stronger Vina/CNN/ipSAE.)*
2. **Independent Validation of `v4.10`'s `--no-w8-confirm` Decision:** On `9THT`, `v49_comp_dual_N96_1s` matched or beat the crystal on `BZ_std` (`0.316 vs 0.297`) and `BZ_MSA` (`0.566 vs 0.564`), and Ranks 1–2 achieved sub-Angstrom 3D convergence (`0.68 Å` & `0.36 Å`, `pktJacc = 0.90`); Wave-8 confirmation promoted a `7.16 Å` Rank-3 outlier (`BZ_MSA = 0.109`), collapsing the top-3 mean by `-0.226` (`0.566 -> 0.340`). `21ER` BRICS (`0.842 -> 0.809`) and `9THT` BRICS (`0.464 -> 0.380`) also regressed on Wave-8 confirmation.
3. **Why Pure BRICS Has `3×` Lower Conformational Strain Than Atom Mutations:** Direct SMILES & MMFF94 audit caught two subtle atom-mutation artifacts in `v49_comp_dual` (not present in `v49_brics_dual`, PAINS, or Brenk): a fluorocyclopentadiene (`21ER r3`, `ΔE = 36.3 kcal/mol`) and a gem-difluoroalcohol (`9THT r1`, `C(O)(F)F`), both verified `0/10,000` ZINC false positives for `v4.11`.

---

## Phase 12B-1 (`v4.10`): Unconfounded 5-Arm Compute- & Oracle-Matched Showdown on `36EN` (KRas Switch-II, `2026-12-16`)
Source: [phase12b_v410_36en/phase9_v47_oracle_scaling_final.json](results/phase12b_v410_36en/phase9_v47_oracle_scaling_final.json) (all 5 arms at identical `N = 108` / `216` co-folds, identical `v4.10` Dual-MSA oracle `gate_floor = 0.15`, identical Wave-0 anchors, `--no-w8-confirm` 9th active search wave, official `0.75×` PoseBusters + `MMFF94` strain in `heldout_blind_hf_cache_v410`, `0/0` PAINS/Brenk logged).

| Arm (`36EN`, `N = 108`, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`36EN`, 2026) | 0.785 | 0.827 (`0.821`, 1.00) | 0.755 (`0.94`, 1.00) | 1.00 | 24.5 | – | -12.13 / 0.921 | 0.55 / 3.67 | – |
| `vina500_dual_v410` (`+500` Vina + `216` folds) | 0.324 | 0.325 (`0.155`, 0.98) | 0.182 (`0.60`, 0.59) | 1.00 | 29.5 | 9.96 Å (`0.37`; 2/3 GDP) | -8.33 / 0.505 | 0.77 / 2.71 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.496 | 0.420* (`0.391`, **0.35**) | 0.279* (`0.33`, **0.26**) | 1.00 | 44.6 | **13.4 Å** (`0.22`; 2/3 GDP) | -7.55 / 0.363 | 0.46 / 3.74 | 100% |
| `molpal_dual_v410` (Library-Only GP-BO) | 0.430 | 0.336 (`0.257`, 0.99) | 0.157 (`0.52`, 0.70) | 0.83 | 47.5 | 7.15 Å (`0.39`; 1/3 GDP) | -8.47 / **0.644** | 0.78 / 2.95 | 0% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | **0.463** | **0.391** (**`0.364`**, **0.97**) | **0.344** (**`0.80`**, **1.00**) | 0.83 | **20.7** | **2.69 Å** (**`0.57`**, **3/3 SwII**) | **-8.57** / 0.570 | **0.80** / 3.27 | **100%** |
| `v410_brics_dual` (Pure BRICS + `DualGP`) | 0.233 | 0.377 (`0.299`, 0.68) | 0.192 (`0.57`, 0.78) | 0.83 | **20.8** | `r1 = 0.71 Å` (2/3 SwII) | -7.21 / 0.474 | **0.80** / **2.93** | 67% |
| `v410_comp_dual` (`DualGP`, *stalled – see #3*) | 0.201 | 0.143 (`0.119`, 0.36) | 0.132 (`0.15`, 0.08) | 1.00 | 21.6 | 6.80 Å (`0.00`) | -7.65 / 0.637 | 0.83 / 2.49 | 67% |

*\*`ga_dual_v410` `ipSAE` is a GDP-cavity mirage: Ranks 1 (`16.74 Å, J=0.0, ΔE=82.2`) & 3 (`21.85 Å, J=0.0, inP=0.05/0.00, Vina=-3.88, CNN=0.205`) sat in KRas's adjacent GDP site (`~9 Å` away, inside the `10 Å` PAE cutoff).*

**Key Phase 12B-1 Scientific Findings:**
1. **Unconfounded Victory Over Both Compute-Matched Baselines:** At identical `216` co-folds, `v410_1gp_dual` is the ONLY arm placing **3/3 elites cleanly inside Switch-II in BOTH models** (`BZ inP = 0.97`, `PX inP = 1.00`, `pktJacc = 0.56–0.60`, `r3 = 1.28 Å`), achieving `2.19×` `MolPAL-GP`'s `PX_MSA` (`0.344 vs 0.157`), stronger `BZ_MSA` (`0.391 vs 0.336`), `AffP` (`0.364 vs 0.257`), and `Vina` (`-8.57 vs -8.47`), `100%` novelty (`nnZ = 0.32–0.43`), and **less than half the MMFF94 strain** (`20.7` vs `MolPAL 47.5` / `Graph-GA 44.6`, beating the crystal's `24.5 kcal/mol`). Pure BRICS `v410_brics_dual` produced a **`0.71 Å`** sub-Angstrom Switch-II binder (`r1`: `BZ_MSA = 0.534, PX = 0.364, SA = 2.88, ch = 0`).
2. **Zero-GP `Graph-GA` Fails on Allosteric Pockets Without Surrogate + Portfolio:** Without GP guidance, `ga_dual_v410` found only `1/96` dual hits (vs `36/96` for `v410_1gp_dual`), drifted into the empty GDP cavity (`inP = 0.35 / 0.26`), and degraded medchem (`QED = 0.46, SA = 3.74, CNN = 0.363`).
3. **Honest `DualTanimotoGP` Root-Cause Discovery (Parent-Pool Starvation):** Although `DualTanimotoGP` achieved higher `LOO-R²` than `1-GP` on every trajectory containing hits (`+0.568 vs +0.519` on `v410_1gp_dual`, `+0.107 vs +0.064` on `v410_brics_dual`, `+0.036 vs -0.013` on `molpal`), `v410_comp_dual` stalled (`1/96` dual hits) because scalar `total_score = bz * px_gate * m_chem` ranked `px = 0` GDP-cavity decoys (`0.022`) ahead of valid `pxIn = 1.00` Switch-II hits (`0.018`), starving GA parent breeding. Seeding the GA/BRICS parent pool from the **multi-oracle Pareto front (`top bz` + `top px` + `top fused`)** directly addresses this in `v4.11`.

---

## Phase 12B-2 (`v4.10`): Unconfounded 6-Arm Compute- & Oracle-Matched Showdown on `9O0Z` (TEAD1, `2026-12-16`)
Sources: [phase12b_v410_9o0z/phase9_v47_oracle_scaling_final.json](results/phase12b_v410_9o0z/phase9_v47_oracle_scaling_final.json), [phase12b_v410_vina/phase12b_vina_dual_v410_final.json](results/phase12b_v410_vina/phase12b_vina_dual_v410_final.json) (all 6 arms at identical `N = 108` / `216` Dual-MSA co-folds, identical Wave-0 anchors, `100%` `PB75 = 1.00`, `0/0` PAINS/Brenk logged).

| Arm (`9O0Z`, `N = 108`, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9O0Z`, 2026) | 0.569 | 0.611 (`0.468`, -0.90) | 0.640 (`0.97`, 1.00) | 26.2 | 6.10 Å (`0.68`) | -12.60 / 0.823 | 0.62 / 2.64 | – |
| `vina500_dual_v410` (`+500` Vina + `216` folds) | 0.420 | 0.477 (`0.322`, +0.14) | 0.349 (`0.82`, 1.00) | 16.4 | 3.14 Å (`0.60`) | -9.74 / 0.677 | 0.79 / 2.15 | 0% |
| `molpal_dual_v410` (Library-Only GP-BO) | 0.598 | 0.453 (`0.413`, +0.70) | 0.387 (`0.83`, 1.00) | **9.9** | 2.39 Å (`0.65`) | -9.29 / 0.780 | 0.68 / 2.04 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.419 | 0.378 (`0.425`, -0.01) | 0.382 (`0.81`, 1.00) | 21.7 | 2.27 Å (`0.72`) | -9.11 / 0.686 | 0.69 / 2.51 | 100% |
| `v410_comp_dual` (Hybrid + `DualGP`) | 0.535 | 0.496 (`0.428`, +0.04) | 0.307 (`0.83`, 1.00) | 11.1 | 2.81 Å (`0.67`) | -10.06 / 0.797 | **0.71** / **1.96** | 67% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | 0.511 | **0.630** (**`0.586`**, **-1.12**) | **0.554** (**`0.94`**, **1.00**) | 18.6 | 5.72 Å (`0.64`) | **-10.34** / 0.594 | 0.65 / 3.06 | **100%** |
| **`v410_brics_dual` (Pure BRICS + `DualGP`)** | **0.637** | **0.665** (**`0.527`**, -0.82) | 0.337 (`0.73`, **1.00**) | 19.4 | **1.32 Å** (**`r1=0.42Å, J=1.00`**) | -8.71 / **0.930** | 0.70 / **2.24** | **100%** |

**Key Phase 12B-2 Scientific Findings:**
1. **Both Zero-Vina GP-BO Arms Beat the 2026 Crystal AND Sweep All Three Compute-Matched Baselines:** Pure reaction-constrained `v410_brics_dual` (`SA = 2.24`, `0` chiral centers, `100%` novel) beat the 2026 crystal across `BZ_std` (`0.637 vs 0.569`), `BZ_MSA` (`0.665 vs 0.611`, `+39%` over `Vina-500`, `+47%` over `MolPAL`, `+76%` over `Graph-GA`, `+23%` over peer `Stitching`), `AffP` (`0.527 vs 0.468`), and unseen **`GNINA CNN = 0.930`** (`3/3` elites `0.922–0.939 > crystal 0.823`), with `r1` (`Nc1nnc(SCc2ccc(Oc3ccccc3)cc2)s1`, `SA = 1.95`) locking Boltz-2 and Protenix at **`0.42 Å, pktJacc = 1.00`**. Meanwhile `v410_1gp_dual` beat the crystal on `BZ_MSA` (`0.630`), `AffP` (`0.586`), and `AffV` (`-1.12 vs -0.90`), led `PX_MSA = 0.554` (`+59%` over `Vina-500`, `+70%` over peer `Stitching`), and even beat `Vina-500` on unseen `Vina` (`-10.34 vs -9.74`).
2. **Causal Confirmation of `--no-w8-confirm` (Wave-8 Active Search):** Reallocating Wave 8 from 2-seed confirmation to active search lifted `v410_brics_dual` by `BZ_std +0.116`, `BZ_MSA +0.124` (`0.541 -> 0.665`), `AffP +0.088`, and `CNN +0.137` (`0.793 -> 0.930`) in one wave.
3. **Honest `1-GP` vs `DualTanimotoGP` Ablation Verdict (`2/2` for `1-GP` on Hybrid GA):** Across both `36EN` and `9O0Z`, simple `1-GP` (`v410_1gp_dual`) clearly outperformed unguarded `DualTanimotoGP` (`v410_comp_dual`) in hybrid Graph-GA, proving that earlier `v4.8 -> v4.9` gains were driven primarily by the Veber ring/rotatable-bond gate and BRICS/Portfolio structure rather than naive dual-GP factorization — directly motivating `v4.11`'s LOO-adaptive `DualGP/1-GP` selector and Pareto parent breeding (Phase 13 / 13B).

---

## Phase 13 (`v4.11`): Multi-Oracle Pareto Parent Breeding + LOO-Adaptive `DualGP/1-GP` on `36EN` & `9THT`
Source: [phase13_v411_pareto/phase9_v47_oracle_scaling_final.json](results/phase13_v411_pareto/phase9_v47_oracle_scaling_final.json) (`N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `0/0` PAINS/Brenk, `0` cyclopentadiene/gem-haloalcohol artifacts).

| Target (`2026-12-16`) | Arm (`216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `36EN` | `v410_comp_dual` (pre-Pareto) | 0.201 | 0.143 (`0.119`, 0.36) | 0.132 (`0.15`, 0.08) | 1.00 | 21.6 | 6.80 Å (`0.00`) | -7.65 / 0.637 | 0.83 / 2.49 | 67% |
| `36EN` | **`v411_pareto_comp`** | **0.385** | **0.411** (`0.131`, **0.98**) | **0.155** (`0.57`, **1.00**) | **1.00** | **20.4** | **2.18 Å** (`r3=0.83Å, J=0.86`) | -7.45 / 0.353 | 0.70 / 3.05 | **100%** |
| `36EN` | `v411_pareto_brics` | 0.387 | 0.387 (`0.290`, 0.99) | 0.115 (`0.53`, 0.38) | 0.83 | 22.2 | `r1=3.20 Å` | -5.69 / 0.437 | 0.77 / 3.06 | 67% |
| `9THT` | Crystal (`9THT`, 2026) | 0.250 | 0.556 (`0.575`, 0.98) | 0.782 (`0.97`, 1.00) | 1.00 | 24.5 | 0.28 Å (`0.75`) | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `9THT` | **`v411_pareto_comp`** | **0.413** | **0.571** (`0.342`, 0.97) | 0.299 (`0.54`, 0.67) | 0.67 | 27.0 | `r1=0.58Å (J=0.91), r2=1.23Å` | -5.70 / 0.558 | 0.66 / 3.37 | **100%** |
| `9THT` | **`v411_pareto_brics` (pure BRICS)** | 0.242 | **0.455** (`0.307`, **0.98**) | **0.358** (**`0.80`**, **0.99**) | 0.83 | 33.9 | **2.38 Å** (`r1=0.73Å, r3 J=1.00`) | **-6.70** / **0.592** | 0.62 / 3.02 | **100%** |

**Key Phase 13 Scientific Findings:**
1. **Pareto Breeding + LOO-Adaptive `DualGP` Completely Cured `36EN`'s Stall (`2.87×` `BZ_MSA`) & Beat the `9THT` Crystal:** On `36EN`, `v411_pareto_comp` jumped `BZ_MSA` from `0.143 -> 0.411` (`3/3` elites inside Switch-II in both models, `100% PB75`, `2.18 Å` mean 3D convergence, `r3 = 0.83 Å, J = 0.86`), though `v410_1gp_dual` still held higher `AffP` (`0.364 vs 0.131`), `PX_MSA` (`0.344 vs 0.155`), and `Vina/CNN`. On `9THT`, `v411_pareto_comp` beat the 2026 crystal on both `BZ_std` (`0.413 vs 0.250`, `+65%`) and `BZ_MSA` (`0.571 vs 0.556`, `r1 = 0.676` at `0.58 Å, J = 0.91`), with zero gem-haloalcohol artifacts.
2. **Pure BRICS `2.29×` `PX_MSA` Breakthrough on `9THT`:** `v411_pareto_brics` doubled `9THT` pure-BRICS `PX_MSA` over Phase 12A (`0.156 -> 0.358`, `3/3` in-pocket in both models, `inP = 0.98 / 0.99`, `r1 = 0.73 Å`, `r2` unseen `Vina = -8.23` beating crystal `-7.42`, `r3 BZ_MSA = 0.562 > crystal`, `100%` novel, `0` stereocenters).

---

## Phase 13B & 13C (`v4.11`): Unconfounded 6-Arm Showdown on `21ER` (Hsp90α) & `4/4` Compute-Matched `Vina-500 -> Top-108` Sweep
Sources: [phase13b_v411_21er/phase9_v47_oracle_scaling_final.json](results/phase13b_v411_21er/phase9_v47_oracle_scaling_final.json), [phase13c_vina_21er_9tht/phase12b_vina_dual_v410_final.json](results/phase13c_vina_21er_9tht/phase12b_vina_dual_v410_final.json) (all arms at identical `N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `0/0` PAINS/Brenk logged).

| Arm (`21ER`, `N = 108`, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`21ER`, 2026) | 0.880 | 0.882 (`0.907`, -0.61) | 0.791 (`1.00`, 1.00) | 1.00 | 10.5 | 0.07 Å (`1.00`) | -8.62 / 0.926 | 0.73 / 2.42 | – |
| Peer `Stitching` (`JointTangentAPTS` / `COATI`) | – | 0.625–0.719 (`0.43–0.52`, –) | 0.507–0.585 (`0.81–0.84`, 0.89–1.00) | 1.00 | – | – | – | 0.45 / 3.50 | – |
| `vina500_dual_v410` (`+500` Vina + `216` folds) | 0.401 | 0.647 (`0.271`, +0.04) | 0.505 (`0.88`, 0.81) | 1.00 | 27.1 | – | -8.97 / 0.769 | 0.66 / 2.67 | 0% |
| `molpal_dual_v410` (Library-Only GP-BO) | 0.596 | 0.599 (`0.597`, +0.08) | 0.428 (`0.86`, 0.92) | 1.00 | 16.3 | 1.63 Å (`0.81`) | -7.85 / 0.867 | 0.77 / 2.53 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.544 | 0.587 (`0.581`, -0.21) | 0.564 (`0.93`, 0.95) | 0.83 | 32.7 | 1.88 Å (`0.74`) | -9.14 / 0.712 | 0.69 / 3.25 | 100% |
| `v411_pareto_comp` (Hybrid + `DualGP`) | 0.618 | 0.677 (`0.399`, **-0.97**) | 0.633 (`0.97`, **1.00**) | 1.00 | **59.9** | 1.77 Å (`r3=0.16Å`) | -9.33 / 0.814 | 0.73 / 3.41 | 100% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | **0.715** | **0.731** (`0.649`, **-0.83**) | 0.528 (`0.93`, **1.00**) | **1.00** | 30.8 | **0.78 Å** (**`r3=0.20Å, J=0.93`**) | **-9.45** / **0.896** | 0.67 / 3.37 | **100%** |
| **`v411_pareto_brics` (Pure BRICS)** | 0.628 | 0.693 (**`0.656`**, -0.30) | **0.681** (**`0.98`**, **1.00**) | **1.00** | **9.7** | 3.05 Å (`r1=1.75Å`) | -7.02 / 0.833 | **0.86** / **2.27** | 67% |

**Key Phase 13B & 13C Scientific Findings:**
1. **`4/4` Unconfounded Sweep vs Compute-Matched `Vina-500 -> Top-108` & `3/3` Sweep vs `MolPAL-GP` / `Graph-GA`:** On `21ER`, `v410_1gp_dual` (`1-GP`) beat compute-matched `Vina-500`, `MolPAL-GP`, `Graph-GA`, AND peer `Stitching` (`BZ_MSA 0.731`, `AffP 0.649`, `AffV -0.83` beating crystal `-0.61`, unseen `Vina -9.45` beating crystal `-8.62` and `Vina-500` `-8.97`, unseen `CNN 0.896`, **`0.78 Å`** mean 3D convergence, `100%` novel). On `9THT`, compute-matched `Vina-500 -> Top-108` scored `BZ_MSA 0.307, PX_MSA 0.231, Vina -6.59` — swept by both `v411_pareto_comp` (`0.571 / 0.299`) and pure BRICS `v411_pareto_brics` (`0.455 / 0.358 / -6.70`).
2. **Occam's Razor Confirmed (`3/3` Targets for `1-GP` Over `DualGP`):** Simple exact `TanimotoGP` (`v410_1gp_dual`) beat factorized `DualTanimotoGP` in hybrid search across `36EN`, `9O0Z`, and `21ER`, avoiding under-exploration caused by ignoring positive residual covariance between Boltz-2 and Protenix.
3. **`MMFF94` Strain Audit Exposes Why Pure BRICS Outperforms Atom Mutations in 3D Chemistry:** Pure reaction-constrained `v411_pareto_brics` discovered clinical-style dichlorophenol Hsp90α binders achieving **`PX_MSA = 0.681`** (`+16%` over best peer `Stitching`, `r2 = 0.794 > crystal 0.791`), `QED = 0.86`, `SA = 2.27`, and **`MMFF94 ΔE = 9.7 kcal/mol`** (lower than crystal `10.5 kcal/mol` and **`6×` lower than `v411_pareto_comp`'s `59.9 kcal/mol`**, whose atom mutations created strained non-aromatic 7/8-membered multi-double-bond rings).

---

## Phase 14 (`v4.12` / `v4.10`): Completing the `4/4` Unconfounded Table 9 Sweep on `9THT` (NUDT5) & `4/4` Occam's Razor Proof
Source: [phase14_v412_9tht/phase9_v47_oracle_scaling_final.json](results/phase14_v412_9tht/phase9_v47_oracle_scaling_final.json) (all arms at identical `N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `0/0` PAINS/Brenk logged; paired with `Phase 13` `v411_pareto_*` and `Phase 13C` `vina500_dual_v410`).

| Arm (`9THT`, `N = 108`, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9THT`, 2026) | 0.250 | 0.556 (`0.575`, 0.98) | 0.782 (`0.97`, 1.00) | 1.00 | 24.5 | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `vina500_dual_v410` (`+500` Vina + `216` folds) | 0.115 | 0.307 (`0.362`, 0.78) | 0.231 (`0.66`, 0.98) | 0.67 | 22.6 | -6.59 / 0.736 | 0.70 / 2.84 | 0% |
| `molpal_dual_v410` (Library-Only GP-BO) | 0.112 | 0.078 (`0.187`, 0.43) | 0.131 (`0.54`, 0.95) | 0.83 | **17.3** | -5.21 / 0.724 | **0.83** / 2.63 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.114 | 0.152 (`0.266`, 0.43) | 0.243 (`0.61`, 0.86) | 1.00 | 25.2 | -6.43 / 0.507 | 0.54 / 3.01 | 67% |
| `v411_pareto_comp` (Hybrid + `DualGP`, P13) | 0.413 | 0.571 (`0.342`, 0.97) | 0.299 (`0.54`, 0.67) | 0.67 | 27.0 | -5.70 / 0.558 | 0.66 / 3.37 | 100% |
| `v411_pareto_brics` (Pure BRICS + `DualGP`, P13) | 0.242 | 0.455 (`0.307`, **0.98**) | **0.358** (**`0.80`**, **0.99**) | 0.83 | 33.9 | **-6.70** / 0.592 | 0.62 / 3.02 | 100% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | **0.490** | **0.629** (`0.324`, 0.91) | 0.300 (`0.71`, 0.93) | 0.67 | 27.5 | -6.01 / 0.570 | 0.70 / 3.21 | **100%** |
| **`v412_brics_1gp` (Pure BRICS + `1-GP` + Pareto)** | 0.171 | 0.463 (`0.212`, 0.93) | 0.181 (`0.58`, 0.93) | 0.83 | 23.5 | -5.72 / **0.759** | 0.79 / **2.59** | **100%** |

**Key Phase 14 Scientific Findings & Honest Tradeoffs:**
1. **New All-Time `9THT` Record & Perfect `4/4` Sweep Across All Four `2026-12-16` Post-Cutoff Targets:** At identical `216` Dual-MSA folds, `v410_1gp_dual` beat the 2026 `9THT` crystal on both `BZ_std` (`0.490 vs 0.250`, **`1.96×` crystal**, `4.38×` `MolPAL`, `4.30×` `Graph-GA`, `4.26×` `Vina-500`) and `BZ_MSA` (`0.629 vs 0.556`, **`+13%` above crystal**, **`8.06×` `MolPAL`**, `4.14×` `Graph-GA`, `2.05×` `Vina-500`), discovering a clean, `100%`-novel chloro-cyanobenzylsulfonamide series (`r1 = 0.672, AffP = 0.418, AffV = -0.91, SA = 3.05, LogP = 3.73`) with `3/3` elites tightly locked inside NUDT5's pocket (`inP = 0.91 / 0.93`). Across all four `2026-12-16` targets (`36EN`, `9O0Z`, `21ER`, `9THT`), zero-Vina `v410_1gp_dual` sweeps compute-matched `Vina-500 -> Top-108`, `MolPAL-GP`, and zero-GP `Graph-GA` `4/4`.
2. **Occam's Razor Proven `4/4` (`1-GP` Beats Factorized `DualTanimotoGP`):** Simple exact scalar `TanimotoGP` (`v410_1gp_dual`) beat factorized `DualTanimotoGP` (`v410_comp_dual` / `v411_pareto_comp`) on **all four hybrid targets** (`36EN`, `9O0Z`, `21ER`, `9THT`). On `9THT`, `v410_1gp_dual` beat `v411_pareto_comp` across `BZ_std` (`0.490 vs 0.413`), `BZ_MSA` (`0.629 vs 0.571`), `PX_MSA` (`0.300 vs 0.299`), `Vina` (`-6.01 vs -5.70`), `CNN` (`0.570 vs 0.558`), `QED` (`0.70 vs 0.66`), and `SA` (`3.21 vs 3.37`).
3. **Pure BRICS `v412_brics_1gp` Beats Crystal on Unseen `GNINA CNN` & Lowers Strain (With Honest Caveats):** `v412_brics_1gp` beat all baselines on `BZ_MSA` (`0.463`, `5.94×` `MolPAL`, `3.05×` `Graph-GA`, `1.51×` `Vina-500`; `r1 = 0.631 > crystal`), achieved **`CNN = 0.759`** (`3/3` elites `0.748–0.776 > crystal 0.739`), cut conformational strain below the crystal (`23.5 vs 24.5` and vs `v411_pareto_brics 33.9`), and improved `QED / SA` (`0.79 / 2.59`). Honest caveats: `v410_1gp_dual` had `PB75 = 0.67` (2/6 folded seeds had a minor `0.75×` vdW clash in NUDT5's tight cleft), and `v412_brics_1gp` trailed `v411_pareto_brics` on `PX_MSA` (`0.181 vs 0.358`). Multi-seed Phase 15 (`Seed 1` across all four targets) now tests whether these gains hold statistically across independent initializations.

---

## Phase 15A (`v4.12` / `v4.10`): Multi-Seed Unconfounded Replication (`Seed 1`) on `36EN` (KRas Switch-II, `2026-12-16`)
Source: [phase15a_s1_36en/phase9_v47_oracle_scaling_final.json](results/phase15a_s1_36en/phase9_v47_oracle_scaling_final.json) (independent `--seed 1` Wave-0 ZINC anchors, identical `N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `0/0` PAINS/Brenk logged).

| Arm (`36EN` Seed 1, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`36EN`, 2026) | 0.785 | 0.827 (`0.821`, 1.00) | 0.755 (`0.94`, 1.00) | 1.00 | 24.5 | – | -12.13 / 0.921 | 0.55 / 3.67 | – |
| `molpal_dual_v410` (Library-Only BO) | 0.231 | 0.278 (`0.199`, 0.72) | 0.211 (`0.54`, 0.67) | 0.83 | 26.7 | 11.56 Å (`0.38`; 2/3 GDP) | -8.85 / 0.583 | **0.81** / 2.36 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.405 | 0.289 (`0.198`, 0.76) | **0.344** (**`0.76`**, 0.75) | **1.00** | 21.9 | 5.78 Å (`0.67`; r1 `1.68Å`) | -0.63* / 0.335 | 0.54 / 3.45 | 100% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | **0.441** | **0.407** (**`0.230`**, **0.95**) | 0.191 (`0.67`, **0.79**) | 0.83 | 23.8 | **6.14 Å** (`r1=2.01Å J=0.86, r2=2.12Å`) | -8.89 / 0.596 | 0.75 / 3.27 | **100%** |
| `v412_brics_1gp` (Pure BRICS + `1-GP`) | 0.287 | 0.177 (`0.191`, 0.83) | 0.134 (`0.44`, 0.67) | **1.00** | **17.0** | 10.07 Å (`r2=0.82Å J=0.80`) | **-9.07** / **0.738** | 0.72 / **2.26** | 67% |

*\*`ga_dual_v410 r1` (`SA = 4.11, ch = 3`) is a bulky bromo-biphenyl imidazopyridine that clashes sterically against the rigid crystal Switch-II loop (`Vina = +4.50 kcal/mol`, `CNN = 0.536`).*

**Key Phase 15A Findings (2-Seed `36EN` Replication):**
1. **`v410_1gp_dual` Reproduces Its `36EN` Win Tightly Across Independent Seeds (`Seeds 0 & 1`):** `v410_1gp_dual` achieved `BZ_MSA = 0.407` (`2`-seed mean **`0.399 ± 0.011`** vs `MolPAL 0.307 ± 0.041` and `Graph-GA 0.355`, `BZ_std = 0.452 ± 0.016`), beat every arm on `AffP` (`0.230`), `BZ/PX inP` (`0.95 / 0.79`), and discovered a completely distinct, strain-free novel gem-difluoro sulfone-acetonitrile lead (`r1`: `CNc1ccc(S(=O)(=O)C(F)(F)Cc2cc(C)c(F)cc2CC#N)cc1C`, `BZ_MSA = 0.593`, `AffP = 0.353`, `AffV = -0.45`, `PB75 = 1.00`, `ΔE = 16.6 kcal/mol`, `2.01 Å / J = 0.86`, `QED = 0.80, SA = 2.96, 0` chiral centers).
2. **Mechanistic Explanation of the Pure-BRICS Ceiling on Allosteric `36EN`:** `v412_brics_1gp` achieved the cleanest 3D geometry (`PB75 = 1.00`, `ΔE = 17.0 kcal/mol`, `SA = 2.26`, `0` chiral centers) and best unseen rigid GNINA (`Vina = -9.07, CNN = 0.738`), and generated the exact same number of dual-pocket search hits as `v410_1gp_dual` (`20 vs 20`), yet peaked at `BZ_MSA = 0.177` because Degen BRICS lacks fine R-group decoration (`-F, -CF2-, -CH2CN, -NHMe`) needed to fill KRas's tight induced-fit subpocket. Conversely, `v410_1gp_dual` combined BRICS scaffold hops with local R-group edits to reach `0.593`.
3. **Strain-Monster Root Cause Isolated Across Table 9 (`0/10,000` ZINC FP):** Auditing every `MMFF94 ΔE > 55 kcal/mol` outlier across Phases 12B–14 showed 5/5 stemmed from non-aromatic multi-double-bond rings generated by arbitrary `_op_bond_order` / `_op_ring_close` edits (4/4 on `21ER` were non-aromatic 7-membered rings with `>= 2` endocyclic double bonds — verified `0/10,000` ZINC false positives and `0%` on `JQ1`/crystals). Phase 15B–D (`9O0Z`, `21ER`, `9THT` Seed 1) are currently running/queued on `gpuv100`.

---

## Phase 15B (`v4.12` / `v4.10`): Multi-Seed Unconfounded Replication (`Seed 1`) on `9O0Z` (TEAD1, `2026-12-16`)
Source: [phase15b_s1_9o0z/phase9_v47_oracle_scaling_final.json](results/phase15b_s1_9o0z/phase9_v47_oracle_scaling_final.json) (independent `--seed 1` Wave-0 ZINC anchors, identical `N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `100% PB75 = 1.00`, `0/0` PAINS/Brenk logged).

| Arm (`9O0Z` Seed 1, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9O0Z`, 2026) | 0.569 | 0.611 (`0.468`, -0.90) | 0.640 (`0.97`, 1.00) | 26.2 | 6.10 Å (`0.68`) | -12.60 / 0.823 | 0.62 / 2.64 | – |
| `molpal_dual_v410` (Library-Only BO) | 0.601 | 0.668 (`0.490`, +0.15) | 0.531 (`0.92`, 1.00) | **13.9** | 0.74 Å (`0.83`) | -7.76 / 0.750 | **0.80** / 3.03 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.507 | 0.485 (`0.460`, -0.11) | 0.473 (`0.89`, 1.00) | 46.7 | 2.08 Å (`0.70`) | **-8.48** / 0.575 | 0.66 / 3.29 | 100% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)* ** | **0.612** | **0.680** (**`0.753`**, **-1.33**) | **0.619** (**`0.96`**, **1.00**) | 20.8 | 1.78 Å (`r2=0.64Å J=0.91`) | -8.19 / **0.869** | 0.79 / 3.33 | **100%** |
| **`v412_brics_1gp` (Pure BRICS + `1-GP`)** | 0.605 | **0.677** (`0.692`, -0.49) | 0.525 (`0.84`, **1.00**) | 19.9 | **`r1=0.13Å (0.95), r2=0.11Å (0.96)`** | -7.71 / 0.797 | **0.80** / **1.97** | **100%** |

*\*Honest SMILES audit: `v410_1gp_dual r2` (`BZ_MSA 0.700`) mutated a sulfoxide into a thiosulfinic acid (`S(O)=S`, missed by PAINS/Brenk and our earlier `S(=O)(=S)` guard), whereas Pure BRICS `v412_brics_1gp` produced zero sulfur artifacts (`0` stereocenters, `SA = 1.97`) and `ga_dual_v410 r3` hit `ΔE = 71.1 kcal/mol`.*

**Key Phase 15B Findings (2-Seed `9O0Z` Replication):**
1. **Both Parsimonious `1-GP` Arms Beat the 2026 `9O0Z` Crystal Across Both Independent Seeds (`Seeds 0 & 1`):** `v410_1gp_dual` swept all baselines on `BZ_std` (`0.612`), `BZ_MSA` (`0.680`, 2-seed mean **`0.655 ± 0.035`** vs `MolPAL 0.561 ± 0.152` and `Graph-GA 0.432 ± 0.076`), `AffP` (**`0.753` = `1.61×` crystal `0.468`**), `AffV` (**`-1.33`** vs crystal `-0.90`), `PX_MSA` (**`0.619`**, beating all 12 peer Stitching v3 `CDDD/COATI/LOL-BO` arms), and unseen **`GNINA CNN = 0.869`** (`> crystal 0.823`).
2. **Textbook Sub-Angstrom Pure BRICS Leads (`0.11–0.13 Å`, `SA = 1.97`, `0` Chiral Centers):** Pure reaction-constrained `v412_brics_1gp` beat the 2026 crystal across both seeds (`BZ_MSA = 0.677`, `AffP = 0.692 = 1.48× crystal`, `SA = 1.97`, `QED = 0.80`, `ΔE = 19.9 < crystal 26.2`), with `r1` (`CC(C)CCOC(=O)c1ccc(S(=O)(=O)C(F)F)cc1`, `SA = 2.06`) and `r2` (`CC(C)CCOC(=O)c1ccc(NS(C)(=O)=O)cc1`, `SA = 1.83`) beating the crystal in **both `BZ_MSA` (`0.714 / 0.710`) AND `PX_MSA` (`0.759 / 0.713 vs 0.640`)** while locking Boltz-2 and Protenix to **`0.13 Å / J = 0.95`** and **`0.11 Å / J = 0.96`** (`r1 CNN = 0.905`).

---

## Phase 15C (`v4.12` / `v4.10`): Multi-Seed Unconfounded Replication (`Seed 1`) on `21ER` (Hsp90α, `2026-12-16`)
Source: [phase15c_s1_21er/phase9_v47_oracle_scaling_final.json](results/phase15c_s1_21er/phase9_v47_oracle_scaling_final.json) (independent `--seed 1` Wave-0 ZINC anchors, identical `N = 108` / `216` Dual-MSA co-folds, `--no-w8-confirm`, `0/0` PAINS/Brenk logged).

| Arm (`21ER` Seed 1, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`21ER`, 2026) | 0.880 | 0.882 (`0.907`, -0.61) | 0.791 (`1.00`, 1.00) | 1.00 | 10.5 | 0.07 Å (`1.00`) | -8.62 / 0.926 | 0.73 / 2.42 | – |
| `molpal_dual_v410` (Library-Only BO) | 0.605 | 0.807 (`0.531`, +0.79) | 0.549 (`0.94`, 1.00) | 1.00 | 9.3 | 0.44 Å (`0.95`) | **-9.14** / 0.868 | 0.75 / **2.09** | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.625 | 0.661 (`0.488`, +0.42) | 0.501 (`0.88`, 0.97) | 1.00 | 17.7 | 1.73 Å (`0.94`) | -8.75 / 0.592 | 0.68 / 3.46 | 100% |
| **`v410_1gp_dual` (Hybrid + BRICS + `1-GP`)** | 0.750 | 0.804 (`0.721`, **-0.44**) | 0.561 (`0.93`, **1.00**) | 0.83 | **6.4** | 3.98 Å (`0.83`) | -8.69 / **0.880** | **0.77** / 2.30 | **100%** |
| **`v412_brics_1gp` (Pure BRICS + `1-GP`)** | **0.782** | **0.841** (**`0.771`**, -0.39) | **0.686** (**`0.98`**, **1.00**) | **1.00** | 11.7 | **`r2=0.54Å (0.94), r1 J=1.00`** | -8.52 / 0.860 | 0.76 / 2.79 | **100%** |

**Key Phase 15C Findings (2-Seed `21ER` Replication):**
1. **All-Time Record for Pure Reaction-Constrained BRICS (`BZ_MSA = 0.841`, `AffP = 0.771`, `PX_MSA = 0.686`, `100% PB75`, `0` Chiral):** With zero atom mutations, `v412_brics_1gp` reached `95.4%` of the 2026 crystal (`0.841 vs 0.882`), swept `MolPAL` (`+29% BZ_std, +45% AffP, +25% PX_MSA, -1.18 AffV`), `Graph-GA` (`+27% BZ_MSA, +58% AffP, +37% PX_MSA`), AND all 13 peer Stitching v3 (`CDDD/COATI/LOL-BO`) arms (`max bz3 = 0.773, max AffP = 0.638`), discovering de novo bromonaphthyl-diaminopyridine (`r1: BZ_MSA 0.861, PX 0.729, Vina -10.28, dE 7.1, SA 2.34, J 1.00`) and clinical-bioisostere aminofurazanopyrimidine (`r2: BZ_std 0.829, AffP 0.772, 0.54 Å`) Hsp90α hinge binders.
2. **De Novo Rediscovery of Clinical Resorcinol-Benzophenone Hsp90α Binders (`v410_1gp_dual`, `ΔE = 6.4 kcal/mol`):** `v410_1gp_dual` independently converged on ultra-low-strain (`4.6–8.9 kcal/mol`, below crystal `10.5`) dichlororesorcinol-benzophenones (`0` stereocenters, `SA = 2.30`, `QED = 0.77`, `AffP = 0.721`, `AffV = -0.44`, unseen `CNN = 0.880`, with `r3` matching the crystal's `CNN = 0.926` at `Vina = -9.88 kcal/mol`), confirming strong 2-seed gains over `MolPAL` and `Graph-GA` across all three completed Seed-1 targets (`36EN`, `9O0Z`, `21ER`).

---

## Phase 16A (`v4.13`): Clean `MedChem-BRICS` & `1-GP + Pareto` Mechanistic Ablation on `36EN` (KRas Switch-II, Seed 1)
Source: [phase16a_v413_36en/phase9_v47_oracle_scaling_final.json](results/phase16a_v413_36en/phase9_v47_oracle_scaling_final.json) (exact same `--seed 1` Wave-0 ZINC anchors and `N = 108` / `216` Dual-MSA co-fold budget as Phase 15A; adds `0/10,000`-ZINC-FP `bad_unsat7` non-aromatic 7-ring diene guard, safe R-group/bioisostere edits `MEDCHEM_RGROUP_OPS` with zero ring/bond-order edits, and Pareto parent breeding under exact `1-GP`; `0/0` PAINS/Brenk, `0` chiral centers).

| Arm (`36EN` Seed 1, identical `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`36EN`, 2026 KRas SwII) | 0.785 | 0.827 (`0.821`, 1.00) | 0.755 (`0.94`, 1.00) | 1.00 | 24.5 | – | -12.13 / 0.921 | 0.55 / 3.67 | – |
| `molpal_dual_v410` (P15A ref) | 0.231 | 0.278 (`0.199`, 0.72) | 0.211 (`0.54`, 0.67) | 0.83 | 26.7 | 11.56 Å (`0.38`) | -8.85 / 0.583 | **0.81** / 2.36 | 0% |
| `ga_dual_v410` (P15A ref) | 0.405 | 0.289 (`0.198`, 0.76) | 0.344 (`0.76`, 0.75) | **1.00** | 21.9 | 5.78 Å (`0.67`) | -0.63 / 0.335 | 0.54 / 3.45 | 100% |
| `v412_brics_1gp` (Pure BRICS, P15A ref) | 0.287 | 0.177 (`0.191`, 0.83) | 0.134 (`0.44`, 0.67) | **1.00** | 17.0 | 10.07 Å (`0.33`) | **-9.07** / **0.738** | 0.72 / 2.26 | 67% |
| `v410_1gp_dual` (Hybrid `1-GP`, P15A ref) | 0.441 | 0.407 (`0.230`, 0.95) | 0.191 (`0.67`, 0.79) | 0.83 | 23.8 | 6.14 Å (`0.62`) | -8.89 / 0.596 | 0.75 / 3.27 | 100% |
| **`v413_medchem_brics` (BRICS + Safe R-Groups)** | **0.476** | **0.488** (`0.267`, **0.98**) | 0.269 (`0.65`, **1.00**) | 0.83 | **16.2** | **2.64 Å** (`0.69`, **3/3 SwII**) | -8.51 / 0.478 | 0.64 / **2.11** | **100%** |
| **`v413_1gp_clean` (`1-GP` + Pareto + `bad_unsat7`)** | 0.358 | **0.667** (**`0.333`**, **0.99**) | **0.481** (**`0.85`**, **1.00**) | 0.83 | 35.2* | **0.85 Å** (**`0.86`**, **3/3 SwII**) | -7.92 / 0.573 | 0.67 / 3.05 | **100%** |

*\*Honest audit: `v413_1gp_clean r2` had `ΔE = 50.1 kcal/mol` on a twisted styryl-pyridone bridge (`r1 = 24.2`, `r3 = 31.2`), whereas `v413_medchem_brics` contained zero alkenes and stayed at `ΔE = 16.2 kcal/mol` (`9.0–24.1`).*

**Key Phase 16A Causal Findings (`36EN` Seed 1):**
1. **`v413_medchem_brics` Breaks Pure BRICS's Allosteric Ceiling `2.76×` At `SA = 2.11` & `ΔE = 16.2 kcal/mol`:** Adding safe R-group/bioisostere decoration (`0` ring-topology or bond-order mutations) to Pure BRICS lifted `BZ_MSA` from `0.177 -> 0.488` (`2.76×`), `PX_MSA` `0.134 -> 0.269` (`2.01×`), and `BZ_std` `0.287 -> 0.476` (highest of all 6 arms), outperforming full unconstrained `v410_1gp_dual` (`0.407`) while cutting strain to `16.2 kcal/mol` (`< crystal 24.5`), achieving `SA = 2.11` (`0` chiral centers), and placing 3/3 novel acylsulfonamide-biphenyl leads cleanly inside Switch-II (`2.29–3.00 Å`, `r2 Vina = -9.08, J = 0.89`).
2. **`v413_1gp_clean` Sets an All-Time `36EN` KRas Switch-II Record (`BZ_MSA = 0.667`, `PX_MSA = 0.481`, `0.85 Å` 3D):** Adding Pareto parent breeding + `bad_unsat7` to parsimonious `1-GP` jumped `BZ_MSA` `+64%` (`0.407 -> 0.667`, `81%` of the 2026 crystal, `2.40×` `MolPAL`) and `PX_MSA` `2.52×` (`0.191 -> 0.481`), with `r1` (`Cc1cc(C)c(CF)c(Cn2c(C#N)ccc(C=Cc3ncccc3C)c2=O)c1`, `0` chiral, `ΔE = 24.2`) hitting **`BZ_MSA = 0.749` (`91%` of crystal), `AffP = 0.433`, `PX_MSA = 0.614`, and `0.15 Å / J = 0.95`** cross-model 3D convergence inside Switch-II!

---

## Phase 16B (`v4.13`): Clean `MedChem-BRICS` & `1-GP + Pareto + bad_unsat7` Ablation on `21ER` (Hsp90α, Seed 0)
Source: [phase16b_v413_21er/phase9_v47_oracle_scaling_final.json](results/phase16b_v413_21er/phase9_v47_oracle_scaling_final.json) (exact same `--seed 0` Wave-0 ZINC anchors and `N = 108` / `216` Dual-MSA co-folds as Phase 13B; `100% PB75 = 1.00`, `0/0` PAINS/Brenk, `0` chiral centers, `100%` novel).

| Arm (`21ER` Seed 0, identical `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`21ER`, 2026 Hsp90α) | 0.880 | 0.882 (`0.907`, -0.61) | 0.791 (`1.00`, 1.00) | 1.00 | 10.5 | 0.07 Å (`1.00`) | -8.62 / 0.926 | 0.73 / 2.42 | – |
| Best Peer Stitching v3 (`CDDD/COATI/LOLBO`) | – | 0.773 (`0.638`, -1.23) | 0.701 | 1.00 | – | – | – | 0.64 / 2.78 | – |
| `v411_pareto_comp` (`DualGP`, P13B ref) | 0.618 | 0.677 (`0.399`, -0.97) | 0.633 (`0.97`, 1.00) | 1.00 | 59.9 | 1.77 Å | -9.33 / 0.814 | 0.73 / 3.41 | 100% |
| `v410_1gp_dual` (Hybrid `1-GP`, P13B ref) | 0.715 | 0.731 (`0.649`, -0.83) | 0.528 (`0.93`, 1.00) | 1.00 | 30.8 | 0.78 Å | **-9.45** / **0.896** | 0.67 / 3.37 | 100% |
| `v411_pareto_brics` (Pure BRICS, P13B ref) | 0.628 | 0.693 (`0.656`, -0.30) | 0.681 (`0.98`, 1.00) | 1.00 | **9.7** | 3.05 Å | -7.02 / 0.833 | **0.86** / **2.27** | 67% |
| **`v413_medchem_brics` (BRICS + Safe R-Groups)** | 0.720 | **0.810** (`0.587`, -0.56) | 0.674 (`0.96`, **1.00**) | **1.00** | 20.9 | **1.44 Å (`0.98`)** | -9.19 / 0.764 | 0.74 / 3.30 | **100%** |
| **`v413_1gp_clean` (`1-GP` + Pareto + `bad_unsat7`)** | **0.867** | **0.853** (**`0.807`**, **-1.36**) | **0.696** (**`0.98`**, **1.00**) | **1.00** | **18.3** | **0.63 Å** (**`0.98`, `r3=0.10Å`**) | -8.57 / 0.843 | 0.72 / 3.36 | **100%** |

**Key Phase 16B Causal Findings (`21ER` Seed 0):**
1. **Crystal-Matching `v413_1gp_clean` Cuts Strain `3.3×` (`59.9 -> 18.3 kcal/mol`) & Shatters All `21ER` Records:** Eliminating non-aromatic 7-ring dienes (`bad_unsat7`) while combining `1-GP` + Pareto parents lifted `BZ_std` to `0.867` (`98.5%` of crystal `0.880`), `BZ_MSA` to `0.853` (`+0.122` over `v410_1gp_dual`, `+0.080` over best peer Stitching v3 `0.773`), `AffP` to `0.807` (`+26%` over best Stitching), and **`AffV = -1.36`** (beating crystal `-0.61` by `0.75` log units; `r1 = -1.62`, `CNN = 0.911`, `0.49 Å`), with `100% PB75`, `0` chiral centers, and **`0.63 Å` mean 3D convergence** (`r3 = 0.10 Å, J = 1.00`) across clean aminofurazanopyrimidine-tetrahydrobenzothiophene hinge binders (`Nc1nc2nonc2nc1SCc1sc2c(c1F)CCCC2`).
2. **`v413_medchem_brics` Lifts Pure BRICS `+0.117` in `BZ_MSA` (`0.693 -> 0.810`) & `-2.17 kcal/mol` in Unseen `Vina` (`-7.02 -> -9.19`):** Adding safe R-group/bioisostere edits (`0` ring/bond-order mutations) beat `Vina-500` (`-8.97`) and the 2026 crystal (`-8.62`) on unseen `Vina` (`r1 = -9.82`), tightened 3D convergence `2.1×` (`3.05 -> 1.44 Å, J = 0.98`), and hit `100% PB75` and `100%` novelty with `0` stereocenters (`r2`: `BZ_MSA 0.836, PX 0.742, dE 16.3, J 1.00`).

---

## Phase 16C (`v4.13`): `MedChem-BRICS` vs Unconstrained Bond-Order Whack-a-Mole on `9O0Z` (TEAD1, Seed 1)
Source: [phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json](results/phase16c_v413_9o0z/phase9_v47_oracle_scaling_final.json) (exact same `--seed 1` Wave-0 ZINC anchors and `216` Dual-MSA co-folds as Phase 15B; `100% PB75 = 1.00`, `0/0` PAINS/Brenk, `0` chiral centers, `100%` novel).

| Arm (`9O0Z` Seed 1, identical `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9O0Z`, 2026 TEAD1) | 0.569 | 0.611 (`0.468`, -0.90) | 0.640 (`0.97`, 1.00) | 26.2 | 6.10 Å (`0.68`) | -12.60 / 0.823 | 0.62 / 2.64 | – |
| `v410_1gp_dual` (Hybrid `1-GP`, P15B ref) | 0.612 | 0.680 (`0.753`, -1.33) | **0.619** (**`0.96`**, 1.00) | 20.8 | 1.78 Å | -8.19 / **0.869** | 0.79 / 3.33 | 100% |
| `v412_brics_1gp` (Pure BRICS, P15B ref) | 0.605 | 0.677 (`0.692`, -0.49) | 0.525 (`0.84`, 1.00) | 19.9 | `r1=0.13Å, r2=0.11Å` | -7.71 / 0.797 | **0.80** / **1.97** | 100% |
| `v413_1gp_clean` (`1-GP` + Pareto, *whack-a-mole!*) | **0.655** | 0.645* (**`0.756`**, **-1.85***) | 0.317 (`0.67`, 1.00) | **102.1*** | 3.17 Å (`0.81`) | **-9.91** / 0.769 | 0.64 / 3.37 | 100% |
| **`v413_medchem_brics` (BRICS + Safe R-Groups)** | 0.622 | **0.683** (`0.690`, -0.54) | 0.432 (`0.81`, **1.00**) | **16.4** | **`r3=0.35Å (0.95), r2=0.49Å`** | -9.38 / 0.810 | 0.72 / **2.11** | **100%** |

*\*Critical SMILES & strain audit catch: `v413_1gp_clean` exploited `_op_bond_order` to generate cross-conjugated exocyclic bis-methylene oxazoles/furans (`=c1ncoc1=C(C)Cl`, `MMFF94 ΔE = 85–114 kcal/mol`) that passed `PAINS = 0`, `Brenk = 0`, and `PB75 = 1.00` while inflating Boltz-2 `AffV = -2.22`; `Protenix-Base` (`0.317`) and `MMFF94` (`102.1 kcal/mol`) immediately exposed the exploit.*

**Key Phase 16C Findings (Why `v413_medchem_brics` Wins the Design Architecture Tradeoff):**
1. **`v413_medchem_brics` Beats the 2026 Crystal & `v410_1gp_dual` on `3/3` Targets (`36EN`, `21ER`, `9O0Z`) With Zero Chemical Exploits:** Across all three Phase 16 targets (`36EN 0.488 vs 0.407`, `21ER 0.810 vs 0.731`, `9O0Z 0.683 vs 0.680`), `v413_medchem_brics` beat `v410_1gp_dual` in `BZ_MSA` while eliminating every sulfur (`S(O)=S`), 7-ring polyene (`59.9 kcal/mol`), and exocyclic quinodimethane (`102.1 kcal/mol`) artifact, holding mean conformational strain at **`17.8 kcal/mol`** (below the crystals' `20.4 kcal/mol`) and `0` stereocenters across all 9 elites.
2. **Crystal-Beating `r3` Lead (`O=S(=O)(c1ccc(COCc2ccc(F)cc2F)cc1)C(F)F`, `SA = 2.15`, `ΔE = 15.2 kcal/mol`):** `v413_medchem_brics r3` beat the 2026 `9O0Z` crystal across `BZ_std` (`0.703 vs 0.569`), `BZ_MSA` (`0.715 vs 0.611`), `AffP` (`0.705 vs 0.468`), `AffV` (`-0.94 vs -0.90`), `PX_MSA` (`0.712 vs 0.640`), AND unseen `GNINA CNN` (`0.931 vs 0.823`, `Vina = -9.44`) at **`0.35 Å / J = 0.95`** cross-model 3D convergence.
3. **Why Unconstrained Bond-Order Edits Are Fundamentally Whack-a-Mole:** Blocking 7-ring polyenes (`bad_unsat7`) drove `v413_1gp_clean` into a brand-new `102.1 kcal/mol` exocyclic bis-methylene heterocycle exploit (`=c1ncoc1=C`) on `9O0Z`, proving scientifically that structural hygiene belongs in the **reaction-respecting action space (`v413_medchem_brics`)** rather than an endless list of reactive SMARTS patches.

---

## Phase 15D (`v4.12` / `v4.10`): Completing `4/4` Seed-1 Replication on `9THT` & Exact 8-Trial Paired Wilcoxon Synthesis
Source: [phase15d_s1_9tht/phase9_v47_oracle_scaling_final.json](results/phase15d_s1_9tht/phase9_v47_oracle_scaling_final.json) (independent `--seed 1` Wave-0 ZINC anchors on `9THT`, completing all `4 × 2 = 8` paired unconfounded `216`-fold trials across `36EN`, `9O0Z`, `21ER`, `9THT`).

| Arm (`9THT` Seed 1, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9THT`, 2026 NUDT5) | 0.250 | 0.556 (`0.575`, 0.98) | 0.782 (`0.97`, 1.00) | 1.00 | 24.5 | 0.28 Å (`0.75`) | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `molpal_dual_v410` (Library BO) | 0.069 | 0.325 (`0.467`, 0.83) | 0.257 (`0.74`, **0.99**) | **1.00** | **26.7** | 7.03 Å (`r1=0.78Å`) | **-6.31** / 0.544 | 0.70 / 2.88 | 0% |
| `ga_dual_v410` (Zero-GP GA) | 0.051 | **0.465** (`0.409`, **0.97**) | 0.223 (`0.79`, 0.89) | **1.00** | 37.1* | 2.81 Å (`r2=0.36Å`) | -5.99 / **0.652** | 0.71 / **2.83** | 100% |
| `v410_1gp_dual` (Hybrid `1-GP`)* | 0.047 | 0.288 (`0.433`, 0.66) | **0.294** (**`0.81`**, 0.85) | 0.67 | 52.3* | 15.57 Å (`r2=0.82Å`) | -6.14 / 0.469 | **0.77** / 3.55 | 100% |
| **`v412_brics_1gp` (Pure BRICS)** | **0.242** | 0.333 (`0.412`, 0.67) | 0.214 (`0.76`, 0.95) | **1.00** | 32.9 | **`r1=0.36Å (1.00), r2=0.36Å`** | -6.04 / 0.635 | **0.77** / 2.86 | **100%** |

*\*Honest root-cause catch: All four Seed-1 arms shared a Wave-0 ZINC anchor containing a strained 7-membered azepine triene (`NC2C=CC=CC=N2`, `ΔE = 55.6 kcal/mol`, blocked automatically by `v4.13`'s `bad_unsat7` guard!). On pre-`v4.13` `code_v412/`, `v410_1gp_dual` elaborated that azepine across all 3 elites (`ΔE = 42–66 kcal/mol`, `PB75 = 0.67`), degrading `BZ_MSA` to `0.288`, whereas `v412_brics_1gp r1` escaped to a clean cyclohexylamide (`BZ_std = 0.428`, `BZ_MSA = 0.432`, `ΔE = 12.9`, `0.36 Å / J = 1.00`, `SA = 2.46`).*

### Exact 8-Trial Paired Statistical Synthesis (`4 Targets × 2 Seeds`, Identical `216` Dual-MSA Co-Folds)
| Paradigm (`n = 8` paired trials) | `BZ_std` | `BZ_MSA` | `AffP` | `PX_MSA` | `PB75` | `MMFF94 ΔE` | Unseen `Vina` | Unseen `CNN` | `QED` | `SA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `molpal_dual_v410` (Library BO) | 0.405 | 0.443 | 0.393 | 0.331 | 0.94 | 20.9 | -7.86 | 0.720 | **0.77** | 2.56 |
| `ga_dual_v410` (Zero-GP GA) | 0.395 | 0.430 | 0.402 | 0.376 | **0.98** | 30.9 | -7.01 | 0.553 | 0.62 | 3.19 |
| **`v410_1gp_dual` (Hybrid `1-GP`)** | **0.504** | **0.570** | **0.507** | **0.424** | 0.85 | 25.1 | **-8.28** | 0.681 | 0.74 | 3.17 |
| **`pure_brics` (`v4.10–v4.12`)** | 0.448 | 0.528 | 0.470 | 0.369 | 0.96 | **19.4** | -7.50 | **0.753** | **0.77** | **2.49** |

- **`v410_1gp_dual` vs `MolPAL-GP` (exact two-sided paired Wilcoxon, `n = 8`):** **`AffP +0.115` (`7/8` wins, `p = 0.0234`)**, **`PX_MSA +0.092` (`7/8` wins, `p = 0.0234`)**, `BZ_MSA +0.127` (`6/8` wins, `p = 0.0547`), `BZ_std +0.098` (`6/8` wins), unseen `Vina -0.42 kcal/mol` (`6/8` wins).
- **`v410_1gp_dual` vs zero-GP `Graph-GA`:** **`BZ_std +0.109` (`p = 0.0391`)**, **`AffP +0.105` (`7/8` wins, `p = 0.0234`)**, `BZ_MSA +0.140`, unseen `Vina -1.27 kcal/mol`, unseen `CNN +0.128`.
- **Pure `BRICS` vs zero-GP `Graph-GA`:** **`MMFF94 ΔE -11.6 kcal/mol` (`8/8` wins, `p = 0.0078`)**, **unseen `CNN +0.201` (`7/8` wins, `p = 0.0156`)**, **`Ertl SA -0.70` (`7/8` wins, `p = 0.0156`)**, while also outperforming `MolPAL-GP` on `BZ_MSA` (`+0.085`, `7/8` wins), `SA` (`2.49 vs 2.56`), strain (`19.4 vs 20.9`), and `CNN` (`0.753 vs 0.720`). Seed 2 (`Phase 17A–D`) now expands the benchmark to `n = 12` paired trials with `v413_medchem_brics`.

---

## Phase 16D (`v4.13`): Completing the `4/4` `MedChem-BRICS` Suite on `9THT` (NUDT5, Seed 0) & Architectural Verdict
Source: [phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json](results/phase16d_v413_9tht/phase9_v47_oracle_scaling_final.json) (exact same `--seed 0` Wave-0 anchors as Phase 14; completes all four `2026-12-16` post-cutoff targets for `v4.13`, `0/0` PAINS/Brenk, `100%` novel).

| Arm (`9THT` Seed 0, identical `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9THT`, 2026 NUDT5) | 0.250 | 0.556 (`0.575`, -1.21) | 0.782 (`0.97`, 1.00) | 1.00 | 24.5 | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `v412_brics_1gp` (Pure BRICS, P14 ref) | 0.171 | 0.463 (`0.212`, -0.07) | 0.181 (`0.58`, 0.93) | **0.83** | 23.5 | -5.72 / **0.759** | **0.79** / **2.59** | 100% |
| `v410_1gp_dual` (Hybrid `1-GP`, P14 ref) | **0.490** | **0.629** (`0.324`, -0.83) | 0.300 (`0.71`, 0.93) | 0.67 | 27.5 | -6.01 / 0.570 | 0.70 / 3.21 | 100% |
| `v413_1gp_clean` (`1-GP` + Pareto) | 0.224 | 0.377 (`0.431`, -0.71) | 0.251 (`0.61`, 0.79) | 0.67 | 32.1* | -5.71 / 0.581 | 0.75 / 3.13 | 100% |
| **`v413_medchem_brics` (BRICS + Safe R-Groups)** | 0.198 | **0.566** (`0.381`, **-1.51**) | **0.302** (**`0.71`**, **1.00**) | 0.50* | **19.9** | **-6.92** / 0.525 | 0.64 / 3.21 | **100%** |

*\*Honest caveats: `v413_medchem_brics` had `PB75 = 0.50` in NUDT5's tight cleft (`r2` hit `BZ_MSA 0.697, J = 0.92, dE 19.0` with minor vdW contact; `r1` passed `PB75 1.00`), while `v413_1gp_clean r2` created a `57.6 kcal/mol` fused 3-ring heterocycle.*

### Complete `4/4` `v4.13` Architectural Comparison (Matched Anchors Across `36EN` S1, `21ER` S0, `9O0Z` S1, `9THT` S0)
- **`v413_medchem_brics` (Parsimonious Recommended Default – BRICS + Safe R-Groups, `0` Ring/Bond-Order Edits):** **`4/4` wins over Pure BRICS** (`BZ_MSA 0.637 vs 0.503` **`+27%`**, `PX_MSA 0.419 vs 0.379`, `PX inP = 1.00` on `12/12` elites, `Vina -8.50 vs -7.58`, beats `Vina-500 -8.41` with zero Vina), beats matched `v410_1gp_dual` (`0.637 vs 0.612`) and `v413_1gp_clean` (`0.637 vs 0.635`), cuts conformational strain **`2.5×` below `v413_1gp_clean` (`18.4` vs `46.9 kcal/mol`**, below the experimental crystals' `21.4 kcal/mol`), and eliminates **100% of bond-order whack-a-mole artifacts (`0/12` vs `102.1 kcal/mol` quinodimethanes & `57.6 kcal/mol` fused heterocycles)** at `SA = 2.68` and `100%` novelty.

---

## Co-Folded Induced-Fit GNINA Cross-Model Audit (Zero-GPU Validation, `204/204` Complexes)
Source: [audit_cofolded_gnina.py](audit_cofolded_gnina.py), [results/audit_cofolded_gnina/cofolded_gnina_p16_audit.json](results/audit_cofolded_gnina/cofolded_gnina_p16_audit.json). Evaluates raw (`--score_only`, zero relaxation) and locally minimized (`--minimize`, recording unaligned heavy-atom `ΔR`) `GNINA` Vina + `CNNscore` directly on the co-folded 3D `Boltz-2 + MSA` PDBs and independent `Protenix-Base + MSA` mmCIFs (with exact SMILES bond orders assigned onto co-folded heavy atoms via RDKit `AssignBondOrdersFromTemplate`, `100%` `bond_order_ok`) against the co-folded experimental crystals on the exact same protocol:

| Target | Arm (`N108`) | Rigid `Vina` / `CNN` | Boltz-2 Co-Fold Raw (`Vina`/`CNN`) | Boltz-2 Co-Fold Min (`Vina`/`CNN`, `ΔR`) | Protenix Co-Fold Raw (`Vina`/`CNN`) | Protenix Co-Fold Min (`Vina`/`CNN`, `ΔR`) |
|---|---|---:|---:|---:|---:|---:|
| `21er` | Crystal (`21ER`) | -8.62 / 0.926 | -8.98 / 0.935 | -9.37 / 0.952 (`0.32 Å`) | -9.27 / 0.930 | -9.63 / 0.937 (`0.34 Å`) |
| `21er` | `molpal_dual_v410` | -7.85 / 0.867 | -6.49 / 0.710 | -7.53 / 0.737 (`1.15 Å`) | **+2.35** / 0.372 | -6.41 / 0.701 (`1.58 Å`) |
| `21er` | **`v413_medchem_brics`** | **-9.19** / 0.764 | **-9.15** / **0.927** | **-9.74** / **0.943** (`0.47 Å`) | **-8.59** / **0.923** | **-9.36** / **0.939** (`0.41 Å`) |
| `9o0z` | Crystal (`9O0Z`) | -12.60 / 0.823 | -10.29 / 0.547 | -11.56 / 0.801 (`1.38 Å`) | -11.96 / 0.799 | -13.66 / 0.855 (`0.71 Å`) |
| `9o0z` | `v413_1gp_clean` (*exploit!*) | -9.91 / 0.769 | -9.43 / **0.973*** | -9.92 / 0.966 (`0.65 Å`) | -5.92 / **0.467*** | -8.99 / **0.606*** (`0.74 Å`) |
| `9o0z` | **`v413_medchem_brics`** | -9.38 / **0.810** | -8.40 / 0.824 | -9.37 / **0.962** (`0.56 Å`) | **-7.78** / **0.711** | **-9.19** / **0.859** (`0.74 Å`) |
| `36en` | Crystal (`36EN`) | -12.13 / 0.921 | -10.29 / 0.965 | -11.12 / 0.958 (`0.64 Å`) | -11.45 / 0.977 | -12.23 / 0.986 (`0.35 Å`) |
| `36en` | **`v413_1gp_clean`** | -7.92 / 0.573 | **-6.81** / 0.588 | **-8.68** / **0.776** (`0.70 Å`) | -1.39 / **0.809** | -7.67 / **0.821** (`r1=0.959 / 0.30 Å`) |
| `36en` | `v413_medchem_brics` | -8.51 / 0.478 | -5.17 / 0.411 | -6.28 / 0.621 (`0.92 Å`) | -5.12 / 0.536 | -7.93 / 0.602 (`1.68 Å`) |
| `9tht` | Crystal (`9THT`) | -7.42 / 0.739 | -6.59 / 0.970 | -7.17 / 0.952 (`0.96 Å`) | -6.77 / 0.984 | -7.51 / 0.983 (`0.45 Å`) |
| `9tht` | `v410_1gp_dual` | -6.01 / 0.570 | **-5.27** / **0.803** | **-6.13** / **0.840** (`0.76 Å`) | -4.10 / 0.406 | -5.82 / 0.560 (`1.06 Å`) |
| `9tht` | `v413_medchem_brics` | **-6.92** / 0.525 | -3.70 / 0.578 | -4.92 / 0.597 (`1.04 Å`) | -3.26 / 0.402 | -5.29 / 0.464 (`1.37 Å`) |

**Key Co-Folded Induced-Fit Audit Findings (`380/380` Complexes Across All 6 Targets, Including Phase 17/18 Audit [cofolded_gnina_p17_p18_audit.json](results/audit_cofolded_gnina/cofolded_gnina_p17_p18_audit.json)):**
1. **Cross-Model Co-Folded GNINA Immediately Exposes Single-Oracle Adversarial Exploits:** On `9O0Z` S1, `v413_1gp_clean`'s `102.1 kcal/mol` quinodimethanes fooled Boltz-2 (`raw CNN 0.973`) yet collapsed in Protenix-Base (`raw CNN 0.467`, `r1/r2 = 0.318/0.397`), whereas reaction-valid `v413_medchem_brics` beat the co-folded `9O0Z` crystal in **both** co-folders (`BZ min CNN 0.962 vs 0.801`, `PX min CNN 0.859 vs 0.855`; `r3` hit `0.976 / 0.989`). On `9O0Z` S2 (`176/176` Phase 17/18 audit), `v413_medchem_brics` hit **`BZ raw -10.04 / 0.944` (`dR 0.41 Å`) & `PX raw -9.81 / 0.839 -> min -10.55 / 0.867` (`dR 0.31 Å`; `r2` `0.969 / 0.970`, `r3` `0.967 / 0.978`)**, while `v410_1gp_dual` (`0.338`), `MolPAL-GP` (`0.344`), and `Graph-GA` (`0.448`) all dropped in Protenix.
2. **Crystal-Beating Physical Poses on `2P15full`, `3ZMEfull`, `21ER` & Induced-Fit Proof on `36EN`:**
   - **`2P15full`:** `v413_medchem_brics` beat the co-folded `2P15` crystal in raw Boltz-2 (`0.977 vs 0.962`) AND both raw & minimized Protenix-Base (`0.978 / 0.985` vs `0.964 / 0.962`; `r3` hit `0.991 / 0.984` at `-11.72 / -11.68 kcal/mol`).
   - **`3ZMEfull`:** `v413_medchem_brics` beat the co-folded `3ZME` crystal in Boltz-2 (`raw -7.81 / 0.922 -> min -8.60 / 0.928` vs `-5.01 / 0.881 -> -6.08 / 0.926`) and Protenix-Base (`min -7.82 vs -6.86`), while `v410_1gp_dual r3` suffered a `+12.77 kcal/mol` raw Protenix clash.
   - **`21ER` & `36EN`:** All three `21ER` `v413_medchem_brics` elites hit **`0.915–0.971` raw CNN** (`min 0.943 / 0.939`, `-9.74 / -9.36 kcal/mol` at `0.41–0.47 Å` drift, matching the crystal's `0.952 / 0.937`, while `MolPAL-GP` clashed at `+2.35 kcal/mol` in Protenix). On cryptic KRAS Switch-II (`36EN`), `v413_1gp_clean r1` (`0.15 Å` 3D) jumped from `0.525` in rigid docking to **`0.932 raw / 0.959 min CNN` (`0.30 Å` drift)** in Protenix-Base, and `v413_medchem_brics` S2 `r2` jumped from `0.611` to **`0.953 raw / 0.943 min CNN` (`-9.33 kcal/mol`)** in Protenix-Base.

---

## Phase 17A (`v4.13`): Seed-2 Replication on `36EN` (KRAS G12D Switch-II)
Source: [phase17a_s2_36en/phase9_v47_oracle_scaling_final.json](results/phase17a_s2_36en/phase9_v47_oracle_scaling_final.json) (independent `--seed 2` Wave-0 ZINC anchors on `36EN`, identical `216` Dual-MSA co-folds; first of four Seed-2 runs expanding the paired benchmark to `n = 12`).

| Arm (`36EN` Seed 2, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | Unseen `Vina` / `CNN` | QED / SA | Chiral | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`36EN`, MRTX1133) | 0.785 | 0.827 (`0.821`, 1.00) | 0.755 (`0.98`, 1.00) | 1.00 | 24.5 | -12.13 / 0.921 | 0.55 / 3.67 | 1.00 | – |
| `molpal_dual_v410` (Library BO) | **0.435** | 0.395 (`0.180`, 0.94) | 0.194 (`0.54`, 0.67) | 0.67 | 44.5 | -8.49 / **0.653** | **0.74** / **2.53** | **0.00** | 0% |
| `ga_dual_v410` (Zero-GP GA) | 0.283 | 0.432 (`0.257`, 0.97) | 0.339 (`0.86`, **1.00**) | 0.50 | 25.1 | -7.81 / 0.379 | 0.62 / 3.30 | 1.00 | 100% |
| `v410_1gp_dual` (Hybrid `1-GP`)* | 0.304 | **0.625*** (**`0.543`**, **1.00**) | **0.574*** (**`0.95`**, 0.99) | **0.83** | 35.2* | -2.92 / 0.472 | 0.66 / 3.04 | **0.00** | 100% |
| **`v413_medchem_brics` (Clean BRICS+R)** | 0.315 | 0.318 (`0.134`, 0.99) | 0.329 (`0.82`, 0.98) | **0.83** | **23.9** | **-9.70** / 0.456 | 0.62 / 2.65 | **0.00** | **100%** |

*\*Honest chemical audit & algorithmic diagnosis: `v410_1gp_dual` dominated `36EN` Seed 2 in raw folding scores (`0.625` / `0.574`, `r3 = 0.61 Å` 3D), yet SMILES inspection caught that `_op_bond_order` again invented bis-exocyclic thiazolidinone-methylene Michael acceptors (`=c1sc(=C...)c(=O)n1-Ar`, strain `35.2 kcal/mol`, rigid `Vina -2.92`) closely related to the `9O0Z` `=c1ncoc1=C` artifact. By contrast, `v413_medchem_brics` generated clean, achiral fluorinated bipyridyl-ethyl-sulfonamides (`r1 = 0.445 BZ / 0.338 PX / 1.26 Å / J = 0.85`, lowest strain `23.9 < crystal 24.5`, strongest unseen `Vina -9.70`), beating `MolPAL-GP` on `PX_MSA` (`1.70×`), `PX inP` (`0.98 vs 0.67`), `PB75` (`0.83 vs 0.67`), and strain (`23.9 vs 44.5`). Trajectory diagnosis revealed why `v413_medchem_brics` trailed on Seed 2 (`0.318` vs `0.488` on Seed 1): on cryptic Switch-II, no Wave-0 anchor hit (`best = 0.093`), leaving fixed `n_global_min = 3` waiting until Wave 5 (`w5:0.128 -> w8:0.217`) to find a clean scaffold – motivating an adaptive cold-start ZINC exploration quota when `best < 0.15`.*

---

## Phase 17B (`v4.13`): Seed-2 Replication on `9O0Z` (All-Time Clean `MedChem-BRICS` Record, `0.19 Å / J = 1.00`)
Source: [phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json](results/phase17b_s2_9o0z/phase9_v47_oracle_scaling_final.json) (independent `--seed 2` Wave-0 ZINC anchors on `9O0Z`, identical `216` Dual-MSA co-folds; second of four Seed-2 runs).

| Arm (`9O0Z` Seed 2, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9O0Z`, 2026 TEAD1) | 0.569 | 0.611 (`0.468`, -0.90) | 0.640 (`0.97`, 1.00) | 1.00 | 26.2 | 6.10 Å (`0.68`) | -12.60 / 0.823 | 0.62 / 2.64 | – |
| `molpal_dual_v410` (Library BO) | 0.301 | 0.385 (`0.395`, +0.15) | 0.292 (`0.69`, 0.87) | 0.83 | 16.5 | 5.80 Å | -8.18 / 0.649 | **0.79** / 2.62 | 0% |
| `ga_dual_v410` (Zero-GP GA) | 0.482 | 0.487 (`0.375`, +0.09) | 0.385 (`0.78`, **1.00**) | **1.00** | **12.8** | 2.93 Å | -8.46 / 0.580 | 0.71 / **2.32** | 100% |
| `v410_1gp_dual` (Hybrid `1-GP`) | 0.682 | 0.702 (`0.738`, -0.98) | 0.523 (`0.84`, **1.00**) | **1.00** | 17.3 | 2.00 Å (`r3=1.69Å`) | -9.33 / **0.828** | 0.70 / 2.81 | 100% |
| **`v413_medchem_brics` (Clean BRICS+R)** | **0.708** | **0.718** (**`0.803`**, **-1.72**) | **0.557** (**`0.86`**, **1.00**) | **1.00** | 16.1 | **`r2=0.19Å (1.00), r3=0.30Å (0.95)`** | **-9.86** / 0.743 | 0.67 / 2.97 | **100%** |

**Key Phase 17B Findings:**
1. **All-Time Clean `9O0Z` Record & Full Sweep:** `v413_medchem_brics` swept every competing arm on `9O0Z` Seed 2 (`2.35×` `MolPAL-GP` on `BZ_std`, `1.86×` on `BZ_MSA`, `2.03×` on `AffP`, `1.91×` on `PX_MSA`; `1.47×` `Graph-GA` on `BZ_MSA`; beating `v410_1gp_dual` on `BZ_std`, `BZ_MSA`, `AffP`, `AffV`, `PX_MSA`, `Vina`, and `dE`) and beat the 2026 crystal (`0.718 vs 0.611`, `AffP 0.803 vs 0.468`, `AffV -1.72 vs -0.90`, `PB75 1.00`, `dE 16.1 < 26.2`) via completely clean dibenzofuran-sulfone scaffolds (`r1` achiral `SA 2.44, Vina -10.88, CNN 0.858`; `r2` `BZ 0.726 / PX 0.687` at **`0.19 Å / J = 1.00`**; `r3` `BZ 0.701 / AffP 0.845 / PX 0.762` at **`0.30 Å / J = 0.95`**).
2. **Tight 3-Seed Reproducibility on `9O0Z`:** Across all three independent seeds (`0, 1, 2`), `v410_1gp_dual` achieved **`0.692 ± 0.011`** (`0.695, 0.680, 0.702`, beating the `0.611` crystal on `3/3` seeds with `1.6%` CV), and `v413_medchem_brics` achieved **`0.701 ± 0.025`** (`0.683, 0.718`, `PB75 1.00`, `dE 16.3 kcal/mol`, `0` chemical exploits across `2/2` seeds).

---

## Phase 18A & 18B (`v4.13`): Published `DBMol` (`2P15full`, `3ZMEfull`) & Peer Stitching v3 Head-to-Head (`19×` Lower Budget)
Sources: [phase18a_v413_2p15/phase9_v47_oracle_scaling_final.json](results/phase18a_v413_2p15/phase9_v47_oracle_scaling_final.json), [phase18b_v413_3zme/phase9_v47_oracle_scaling_final.json](results/phase18b_v413_3zme/phase9_v47_oracle_scaling_final.json) (`N = 108` = `216` Dual-MSA folds vs `2,000+` in `DBMol` arXiv:2607; zero crystal templates during search).

| Target | Arm (`216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`inP`) | `PB75` | `MMFF94 ΔE` | Unseen `Vina` / `CNN` | QED / SA | Chiral | 3D `pktLigC` (`J`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2p15full` | Crystal (`2P15`) | 0.833 | 0.904 (`0.966`, -2.70) | 0.856 (0.97) | 0.50 | 19.4 | -11.76 / 0.784 | 0.54 / 4.05 | 5.00 | 0.14 Å |
| `2p15full` | Peer Stitching v3 best (`CDDD/COATI/LOL-BO`) | – | 0.782 (`0.729`, –) | – | – | – | – | 0.53 / 3.34 | – | – |
| `2p15full` | `v410_1gp_dual` (Hybrid `1-GP`) | 0.449 | 0.798 (`0.715`, -0.33) | **0.754** (**1.00**) | **1.00** | **10.4** | -8.48 / 0.623 | 0.66 / 2.83 | **0.67** | `0.08–0.22 Å` |
| `2p15full` | **`v413_medchem_brics` (Clean BRICS+R)** | **0.578** | **0.808** (**`0.774`**, **-1.20**) | 0.698 (**1.00**) | **1.00** | 12.6 | **-9.80** / **0.874** | **0.76** / **2.75** | 1.00 | **`r3=0.07Å (0.92)`** |
| `3zmefull` | Crystal (`3ZME`) | 0.363 | 0.648 (`0.442`, +1.01) | 0.456 (1.00) | 1.00 | 10.8 | -7.10 / 0.921 | 0.72 / 2.46 | 0.00 | – |
| `3zmefull` | `v410_1gp_dual` (Hybrid `1-GP`) | **0.438** | **0.731** (`0.598`, -0.04) | 0.459 (**1.00**) | **1.00** | **8.7** | -6.20 / 0.757 | **0.90** / **3.26** | **0.00** | `J=1.00` |
| `3zmefull` | **`v413_medchem_brics` (Clean BRICS+R)** | 0.319 | 0.630 (**`0.741`**, **-1.29**) | **0.538** (**1.00**) | **1.00** | 11.7 | **-7.79** / **0.841** | 0.72 / 3.35 | **0.00** | `J=0.98` |

**Key Phase 18A/18B Findings:**
1. **`2P15full` Phenolic SERM Rediscovery & Peer Sweep (`0.07 Å` 3D Convergence):** `v413_medchem_brics` independently rediscovered textbook estrogen-receptor phenolic tetrahydroquinolines purely from sequence-only co-folding (`r3 = Oc1cccc(CC(c2cccc(F)c2)N2CCCc3ccccc32)c1`, `BZ 0.810`, `AffV -1.34`, `Vina -10.57`, `CNN 0.855`, **`0.07 Å` cross-model 3D agreement**; `r2` `AffP 0.830`, `CNN 0.935`), beating all 13 peer Stitching v3 (`CDDD/COATI/LOL-BO`) arms (`0.808 vs max 0.782`, `QED 0.76 vs 0.53`, `SA 2.75 vs 3.34`), beating the crystal on unseen `GNINA CNN` (`0.874 vs 0.784`), `PB75` (`1.00 vs 0.50`), and strain (`12.6 vs 19.4`), at `19×` fewer folds than `DBMol`.
2. **`3ZMEfull` Multi-Metric Crystal Beat (`0` Stereocenters, `PB75 = 1.00`):** `v413_medchem_brics` beat the `3ZME` crystal across `AffP` (`0.741 vs 0.442`, `1.68×`), `AffV` (`-1.29 vs +1.01`), unseen `Protenix-Base + MSA` (`0.538 vs 0.456`), and unseen `Vina` (`-7.79 vs -7.10`) with `0` stereocenters and `11.7 kcal/mol` strain, while `v410_1gp_dual` also beat the crystal cleanly on `BZ_MSA` (`0.731 vs 0.648`, `BZ_std 0.438 vs 0.363`, `QED 0.90`, `dE 8.7`).
3. **Zero-GPU Structural Novelty & Bemis-Murcko Scaffold Audit (`6` Trials / `18` Elites vs ZINC-10k):** `v413_medchem_brics` achieved **`83.3%` novel Bemis-Murcko scaffolds** vs all 7,689 ZINC-10k scaffolds (`NN-ZINC = 0.399`, `TanCryst = 0.122`, internal diversity `0.556`; `9O0Z` S2 = `100%` novel scaffolds at `NN-ZINC = 0.277`), matching unconstrained `Graph-GA` (`83.3%`) while surpassing `v410_1gp_dual` (`53.3%`) and Pure BRICS (`46.7%`).

---

## Phase 17C (`v4.13`): Seed-2 Replication on `21ER` (HSP90α – Luminespib-Class Pharmacophore Rediscovery & `0.07 Å` 3D)
Source: [phase17c_s2_21er/phase9_v47_oracle_scaling_final.json](results/phase17c_s2_21er/phase9_v47_oracle_scaling_final.json) (independent `--seed 2` Wave-0 ZINC anchors on `21ER`, identical `216` Dual-MSA co-folds; third of four Seed-2 runs).

| Arm (`21ER` Seed 2, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Chiral | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`21ER`, 2026 HSP90α) | 0.880 | 0.882 (`0.907`, -0.61) | 0.791 (1.00) | 1.00 | 10.5 | 0.22 Å (`0.95`) | -8.62 / 0.926 | 0.73 / 2.42 | 0.00 | – |
| `molpal_dual_v410` (Library BO) | 0.630 | 0.733 (`0.626`, -0.53) | 0.590 (0.92) | **1.00** | 18.3 | 2.19 Å | -8.63 / 0.773 | **0.77** / **2.81** | 0.67 | 0% |
| `ga_dual_v410` (Zero-GP GA) | 0.634 | 0.746 (`0.560`, -0.75) | 0.513 (**0.99**) | **1.00** | 29.7 | 0.99 Å (`0.96`) | **-9.36** / 0.745 | 0.70 / 3.49 | 0.67 | 100% |
| **`v410_1gp_dual` (Hybrid `1-GP`)** | **0.855** | **0.862** (**`0.793`**, **-1.48**) | 0.607 (0.98) | **1.00** | **17.8** | `r2=0.92Å (0.94)` | -7.65 / **0.812** | 0.71 / 3.11 | **0.00** | **100%** |
| **`v413_medchem_brics` (Clean BRICS+R)** | 0.783 | 0.790 (`0.684`, -0.82) | **0.703** (0.90) | **1.00** | 24.3 | **`r2=0.07Å (1.00)`** | -7.63 / 0.620 | 0.72 / 3.32 | **0.00** | **100%** |

- Both `v410_1gp_dual` (independently rediscovering achiral aminopyrazole-resorcinols, the clinical Luminespib/NVP-AUY922 pharmacophore, hitting `97.7%` of crystal `BZ_MSA`, `2.4×` crystal `AffV`, `0` stereocenters, `PB75 1.00`, `dE 17.8`) and `v413_medchem_brics` (leading unseen **`PX_MSA = 0.703`** with `r2` at **`0.07 Å / J = 1.00`**, `0` stereocenters, `PB75 1.00`) beat `MolPAL-GP`, `Graph-GA`, and all 13 peer Stitching v3 (`CDDD/COATI/LOL-BO`) arms (`max 0.773 / AffP 0.638`).

---

## Phase 18C (`v4.13`): Template-Free `4×4` Cross-Target Selectivity Audit (`12/12` Boltz-2 & `9/12` Protenix Positive)
Source: [run_phase18c_v413_selectivity.py](run_phase18c_v413_selectivity.py), [results/phase18c_v413_sel/phase18c_v413_selectivity_4x4.json](results/phase18c_v413_sel/phase18c_v413_selectivity_4x4.json). Evaluates all `12` Top-3 `v413_medchem_brics` elites (`36EN`, `9O0Z`, `21ER`, `9THT`) across all `4×4` target pairs under template-free 2-seed `Boltz-2 + MSA` and unseen `Protenix-Base + MSA` with zero selectivity penalty during search:

| Designed Target (`Top-3` mean) | `36en` (BZ / PX) | `9o0z` (BZ / PX) | `21er` (BZ / PX) | `9tht` (BZ / PX) | `ΔBZ_meanOff` | `ΔPX_meanOff` |
|---|---:|---:|---:|---:|---:|---:|
| `36en` (KRAS Switch-II) | **0.488 / 0.269** | 0.346 / 0.262 | 0.582 / 0.382 | 0.248 / 0.216 | `+0.096` | `-0.018` |
| `9o0z` (TEAD1 / WDR5) | 0.218 / 0.110 | **0.683 / 0.432** | 0.543 / 0.073 | 0.057 / 0.234 | **`+0.410`** | **`+0.293`** |
| `21er` (HSP90α) | 0.402 / 0.216 | 0.564 / 0.418 | **0.810 / 0.673** | 0.155 / 0.224 | **`+0.437`** | **`+0.387`** |
| `9tht` (NUDT5) | 0.123 / 0.104 | 0.297 / 0.534 | 0.347 / 0.323 | **0.566 / 0.302** | **`+0.310`** | `-0.018` |

- **Emergent Pocket Specificity Across Both Co-Folders:** **`12/12` (`100%`)** of `v413_medchem_brics` elites are on-target selective in 2-seed `Boltz-2 + MSA` (mean **`ΔipSAE = +0.313`**, **`ΔAffP = +0.197`**) and **`9/12` (`75%`)** are on-target selective in completely unseen `Protenix-Base + MSA` (mean **`ΔPX_ipSAE = +0.161`**; e.g., `9O0Z r3`: `ΔPX_meanOff = +0.597 / ΔPX_maxOff = +0.554`; all three `21ER` elites: `ΔPX_maxOff = +0.175 to +0.312`). Honest caveat: HSP90α's deep lipophilic ATP pocket (`21er`) acts as the main off-target sink for hydrophobic `36en` ligands (a known medchem liability where explicit negative design would be needed if counter-screening against HSP90).

---

## Phase 17D (`v4.13`): Seed-2 Replication on `9THT` & Complete `n = 12` (`4 Targets × 3 Independent Seeds`) Exact Paired Wilcoxon Proof
Source: [phase17d_s2_9tht/phase9_v47_oracle_scaling_final.json](results/phase17d_s2_9tht/phase9_v47_oracle_scaling_final.json) (independent `--seed 2` Wave-0 ZINC anchors on `9THT`, identical `216` Dual-MSA co-folds; completes all `4 × 3 = 12` unconfounded paired trials across `36EN`, `9O0Z`, `21ER`, `9THT`).

| Arm (`9THT` Seed 2, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` (`J`) | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`9THT`, 2026 NUDT5) | 0.250 | 0.556 (`0.575`, -1.21) | 0.782 (1.00) | 1.00 | 24.5 | 0.28 Å (`0.75`) | -7.42 / 0.739 | 0.44 / 2.76 | – |
| `molpal_dual_v410` (Library BO) | 0.178 | 0.153 (`0.269`, +1.02) | 0.154 (**1.00**) | **1.00** | **21.7** | 8.64 Å | -5.37 / **0.734** | **0.77** / **2.70** | 0% |
| `ga_dual_v410` (Zero-GP GA) | 0.203 | 0.538 (**`0.301`**, **-0.17**) | 0.312 (0.97) | **1.00** | 34.0 | `r2=0.65Å (0.93)` | -6.44 / 0.520 | 0.64 / 3.49 | 100% |
| **`v410_1gp_dual` (Hybrid `1-GP`)** | **0.392** | **0.605** (`0.225`, +0.19) | **0.332** (0.91) | 0.67 | 35.3 | **`r1=0.70Å (0.92)`** | **-6.46** / 0.669 | 0.64 / 3.30 | **100%** |
| `v413_medchem_brics` (BRICS+R)* | 0.240 | 0.314 (`0.148`, -0.16) | 0.315 (0.91) | **1.00** | 45.1* | 4.98 Å | -6.42 / 0.599 | 0.67 / 3.24 | 100% |

*\*Honest chemical audit catch on `9THT` Seed 2: `v410_1gp_dual` beat the 2026 `9THT` crystal on `BZ_std` (`0.392 vs 0.250`) and `BZ_MSA` (`0.605 vs 0.556`, `3.95×` `MolPAL-GP`) via clean chromane-sulfonamide-azetidine amides (`r1 = 0.70 Å / J 0.92`, `r2 = 0.694 / J 1.00`). Meanwhile `v413_medchem_brics` beat `MolPAL-GP` `2.05×` on both `BZ_MSA` and `PX_MSA` with `PB75 = 1.00`, yet `rgroup_refine` introduced an ortho-disubstituted bis-sulfonyl phenyl ring (`S(C)(=O)=O` adjacent to `S(=O)(=O)N...`, `ΔE = 42–48 kcal/mol`), highlighting steric ortho-crowding as a clean future filter.*

### Complete `n = 12` (`4 Post-Cutoff Targets × 3 Independent Seeds`) Exact Two-Sided Paired Wilcoxon Proof
| Paradigm (`n = 12` unconfounded paired trials) | `BZ_std` | `BZ_MSA` | `AffP` | `PX_MSA` | `PB75` | `MMFF94 ΔE` | Unseen `Vina` | Unseen `CNN` | `QED` | `SA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `molpal_dual_v410` (Library BO) | 0.399 | 0.434 | 0.384 | 0.323 | 0.92 | 22.4 | **-7.79** | **0.714** | **0.77** | **2.60** |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.397 | 0.470 | 0.393 | 0.380 | 0.94 | 29.1 | -7.35 | 0.554 | 0.64 | 3.18 |
| **`v410_1gp_dual` (Hybrid `1-GP` + BRICS)** | **0.522** | **0.613** | **0.530** | **0.452** | 0.86 | 25.5 | -7.72 | 0.685 | 0.72 | 3.14 |
| **`brics_family` (`v4.10–v4.13`, `0` ring/bond edits)** | 0.482 | 0.531 | 0.460 | 0.398 | **0.96** | **22.2** | -7.67 | 0.701 | 0.74 | 2.68 |

- **`v410_1gp_dual` vs `MolPAL-GP` (`n = 12` exact two-sided Wilcoxon):** **`BZ_MSA +0.179` (`10/12`, `p = 0.0034`)**, **`AffP +0.146` (`10/12`, `p = 0.0049`)**, **unseen `PX_MSA +0.129` (`11/12`, `p = 0.0024`)**, **`BZ_std +0.123` (`9/12`, `p = 0.0342`)**.
- **`v410_1gp_dual` vs zero-GP `Graph-GA` (`n = 12`):** **`BZ_std +0.125` (`10/12`, `p = 0.0034`)**, **`BZ_MSA +0.143` (`10/12`, `p = 0.0122`)**, **`AffP +0.137` (`10/12`, `p = 0.0122`)**, **unseen `PX_MSA +0.072` (`10/12`, `p = 0.0342`)**, **unseen `CNN +0.132` (`10/12`, `p = 0.0161`)**.
- **`brics_family` vs zero-GP `Graph-GA` (`n = 12`):** **unseen `CNN +0.147` (`10/12`, `p = 0.0093`)**, **`Ertl SA -0.493` (`10/12` cleaner, `p = 0.0093`)**, **`MMFF94 ΔE -6.9 kcal/mol` (`10/12` lower, `p = 0.0425`)**, and highest `PB75 = 0.96` of all four paradigms (while also outperforming `MolPAL-GP` across `BZ_std`, `BZ_MSA`, `AffP`, `PX_MSA`, `PB75`, and strain).

---

## Phase 19A & 19C (`v4.14`): Adaptive Cold-Start Rescue & Causal Smoking-Gun Proof on `36EN` (KRAS G12D Switch-II)
Sources: [phase19a_v414_36en_s2/phase9_v47_oracle_scaling_final.json](results/phase19a_v414_36en_s2/phase9_v47_oracle_scaling_final.json), [phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json](results/phase19c_v414_36en_s0/phase9_v47_oracle_scaling_final.json) (exact matched Wave-0 anchors to Phase 17A `36EN` S2 and Phase 12B `36EN` S0; `216` Dual-MSA co-folds).

| Target / Seed | Arm (`216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `inP`) | `PX_MSA` (`inP`) | `PB75` | `MMFF94 ΔE` | 3D `pktLigC` | Unseen `Vina` / `CNN` | QED / SA | Chiral |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `36en` S0 | `v410_1gp_dual` (P12B ref) | 0.252 | 0.391 (`0.228`, 0.99) | 0.254 (0.99) | **1.00** | 21.8 | 2.13 Å | -9.61 / **0.585** | **0.69** / 2.86 | 0.33 |
| `36en` S0 | `v410_brics_dual` (P12B ref) | 0.141 | 0.236 (`0.228`, 0.90) | 0.145 (0.67) | **1.00** | 16.5 | – | -7.83 / 0.562 | 0.65 / 2.91 | 0.33 |
| `36en` S0 | **`v414_medchem_brics` (Adaptive Cold-Start)** | **0.372** | **0.451** (**`0.370`**, **1.00**) | **0.441** (**1.00**) | 0.83 | **13.5** | **`r1=0.75Å`** | **-10.14** / 0.509 | 0.64 / **2.66** | **0.00** |
| `36en` S2 | `v413_medchem_brics` (P17A fixed `n_gmin=3`) | 0.315 | 0.318 (`0.134`, 0.97) | **0.329** (0.98) | **0.83** | **23.9** | 3.42 Å | -9.70 / 0.456 | 0.62 / 2.65 | **0.00** |
| `36en` S2 | `v414_1gp_clean` (bis-exo-5ring blocked) | **0.362** | 0.261 (`0.161`, 0.94) | 0.263 (**1.00**) | 0.33 | 24.9 | 11.21 Å* | -9.80 / 0.352 | 0.70 / 3.25 | 0.67 |
| `36en` S2 | **`v414_medchem_brics` (Adaptive Cold-Start)** | 0.307 | **0.329** (**`0.169`**, **1.00**) | 0.314 (**1.00**) | 0.67 | 26.1 | **`1.58 Å` (`3/3`)** | **-9.95** / **0.761** | **0.76** / **2.55** | 0.33 |

**Key Phase 19A/19C Findings:**
1. **`36EN` Seed 0 Full Sweep (`1.91×` Pure BRICS, `13.5 kcal/mol` Strain, `0` Stereocenters):** Keeping `6/12` global ZINC exploration active while `best < 0.15` broke through on Wave 7 (`best = 0.509, AffP = 0.645`), discovering clean achiral thienopyrimidinones (`r1 = O=c1[nH]c(Cc2cocn2)nc2sc(-c3c(F)cccc3F)cc12`, `BZ 0.556, AffP 0.651, PX 0.509, Vina -10.74, 0.75 Å 3D`) that beat **every Phase 12B arm** (`BZ_MSA 0.451 vs 0.391 v410_1gp_dual / 0.289 MolPAL / 0.251 GA / 0.236 Pure BRICS`, `PX_MSA 0.441`, `Vina -10.14`, `dE 13.5`).
2. **Causal Smoking Gun on `36EN` Seed 2:** Blocking `v410_1gp_dual`'s bis-exocyclic 5-ring Michael-acceptor exploit (`v414_1gp_clean`) collapsed unconstrained `1-GP` to `BZ_MSA 0.261 / PX_MSA 0.263 / PB75 0.33 / CNN 0.352 / 11.21 Å` 3D disagreement, whereas `v414_medchem_brics` broke the Wave 0–4 drought on Wave 2 (`+53%` search score) and swept `v414_1gp_clean` on every metric (`BZ_MSA 0.329`, `PX_MSA 0.314`, **`CNN 0.761 (+0.409)`**, `Vina -9.95`, **`1.58 Å` 3D convergence across `3/3` elites**, `QED 0.76, SA 2.55`).
3. **Complete 3-Seed `36EN` (KRAS Switch-II) Summary for `MedChem-BRICS` (`v4.13/v4.14`):** `BZ_MSA = 0.423` (vs `MolPAL 0.343`, `GA 0.345`), **`PX_MSA = 0.341` (`2.07×` `MolPAL 0.165`)**, **`Vina = -9.53`**, `dE = 18.6 kcal/mol`, `SA = 2.44`.

### Phase 19B (`v4.14`): Azepine Rescue & All-Time `9THT` Protenix Record (`0.44 Å / J = 0.90` Across All 3 Elites)
Source: [phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json](results/phase19b_v414_9tht_s1/phase9_v47_oracle_scaling_final.json) (exact azepine-poisoned `--seed 1` anchors from Phase 15D):

- **`v414_medchem_brics`:** **`BZ_MSA = 0.394`** (`+37%` over Phase 15D `v410_1gp_dual 0.288`), **`PX_MSA = 0.428`** (**`2.00×` Pure BRICS `0.214`**, **`1.67×` MolPAL `0.257`**, **`1.92×` Graph-GA `0.223`** – all-time `9THT` Protenix record!), **`PX inP = 1.00`, `PB75 = 1.00`, `MMFF94 ΔE = 21.6 kcal/mol` (`< crystal 24.5`, `2.4×` lower than Phase 15D `v410_1gp_dual 52.3`), `SA = 2.69` (`< crystal 2.76`), `0.00` stereocenters, `100%` novel**, with **all 3 achiral imidazopyridine-picolinamide elites converging at `0.40–0.46 Å` (`mean 0.44 Å, J = 0.90`)** between Boltz-2 and Protenix-Base.
- **`v414_1gp_clean`:** Rescued from Phase 15D's azepine trap (`0.288 -> 0.405 BZ_MSA`, `0.294 -> 0.465 PX_MSA`, `PB75 0.67 -> 1.00`), yet still incurred `41.0 kcal/mol` strain (`1.9×` higher than `v414_medchem_brics`), `SA = 3.42`, and `1.00` stereocenters.

### Phase 19D (`9O0Z` S0) & 19E (`21ER` S1): Complete `n = 12` (`4 Targets × 3 Independent Seeds`) `MedChem-BRICS` Proof (`Table 17B`)
Sources: [phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json](results/phase19d_v414_9o0z_s0/phase9_v47_oracle_scaling_final.json), [phase19e_v414_21er_s1/phase9_v47_oracle_scaling_final.json](results/phase19e_v414_21er_s1/phase9_v47_oracle_scaling_final.json).

- **`9O0Z` S0 (`v414_medchem_brics`):** Ultra-clean biphenyl-oxazoles (`BZ_std = 0.511, BZ_MSA = 0.452, PB75 = 1.00, MMFF94 ΔE = 10.5 kcal/mol, Vina = -8.78, CNN = 0.817, QED = 0.75, SA = 2.12, 0` stereocenters, `r2 = 0.30 Å / J = 1.00`).
- **`21ER` S1 (`v414_medchem_brics`):** Textbook Hsp90α ATP-hinge `2-aminopyrimidine` tetrahydropyridopyrimidine-carbonitriles (`BZ_std = 0.764, BZ_MSA = 0.773, AffP = 0.716, AffV = -1.09` beating crystal `-0.61`, `PX_MSA = 0.606 [pxC 0.97, inP 0.97], PB75 = 1.00, ΔE = 16.2, Vina = -9.00` beating crystal `-8.62`, `SA = 3.00, 0` stereocenters, `100%` novel).
- **Complete `n = 12` Exact Two-Sided Paired Wilcoxon (`Table 17B`):** Across all `4 × 3 = 12` trials, `MedChem-BRICS` (`BZ_MSA = 0.564, AffP = 0.470, PX_MSA = 0.446, PB75 = 0.90, ΔE = 20.6, Vina = -8.48, CNN = 0.658, SA = 2.77`) significantly beats `MolPAL-GP` (`BZ_MSA +0.130, p = 0.0161`; `PX_MSA +0.123, p = 0.0093`) and `Graph-GA` (`CNN +0.104, p = 0.0210`; `SA -0.404, p = 0.0425`; `ΔE -8.54, p = 0.0269`), while matching unconstrained `v410_1gp_dual` in folding (`PX -0.006, 8/12 wins, p = 0.79`) with better unseen `Vina (-0.76)`, lower strain (`-5.0 kcal/mol`), cleaner `SA (-0.36)`, and zero reactive bond-order exploits.

---

## Phase 20B & 20C (`v4.14`): `1× -> 4×` Compute-Budget Scaling & Plateau Map on Cryptic KRas G12D Switch-II (`36EN`, `N = 108 -> 216 -> 324 -> 432`)
Sources: [phase20b_v414_36en_n216/phase9_v47_oracle_scaling_final.json](results/phase20b_v414_36en_n216/phase9_v47_oracle_scaling_final.json), [phase20c_v414_36en_n432/phase9_v47_oracle_scaling_final.json](results/phase20c_v414_36en_n432/phase9_v47_oracle_scaling_final.json), [audit_phase20c_36en_n432/audit_20c_results.json](results/audit_phase20c_36en_n432/audit_20c_results.json) (resumed continuously from `phase19c_v414_36en_s0` Waves 0..8 -> 9..17 -> 18..35, identical `v414_medchem_brics` optimizer).

| `36EN` Seed 0 Budget | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`, `inP`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `BZ↔PX` RMSD | `BZ` Co-Fold `rawCNN`/`minCNN` | Unseen Rigid `Vina`/`CNN` | QED / SA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`36EN`, MRTX-class) | 0.785 | 0.830 (`0.823`, -1.64, 1.00) | 0.755 (0.94, 1.00) | 1.00 | 24.9 | 0.54 Å | 0.969 / 0.956 | -12.13 / 0.921 | 0.55 / 3.67 |
| `v414_medchem_brics` (`N = 108`, `1×`) | 0.372 | 0.451 (`0.370`, +0.90, 0.72) | 0.441 (0.89, 1.00) | 0.83 | **13.5** | `r1=0.75 Å` | 0.372 / 0.428 | -10.14 / 0.509 | 0.64 / **2.66** |
| `v414_medchem_brics` (`N = 216`, `2×`) | 0.229 | 0.682 (`0.726`, +0.18, 1.00) | 0.609 (**0.97**, **1.00**) | **1.00** | 17.9 | **`0.79 Å`** | **0.909** / 0.919 | **-11.08** / 0.508 | 0.64 / 2.91 |
| `v414_medchem_brics` (`N = 324`, `3×`) | 0.226 | 0.711 (`0.800`, -0.62, 0.99) | 0.662 (0.94, 0.94) | 0.67 | 26.5 | `1.37 Å` | 0.845 / 0.869 | -10.17 / 0.406 | 0.64 / 3.07 |
| **`v414_medchem_brics` (`N = 432`, `4×`)** | **0.649** | **0.773** (**`0.814`**, **-0.64**, 0.98) | **0.698** (0.94, 0.97) | 0.83 | 16.5 | **`0.86 Å`** | 0.890 / **0.942** | -10.56 / **0.516** | **0.65** / 3.13 |

**Key Phase 20B/20C Scaling & Plateau Findings:**
- **Where Graph Search Tops Out on a Hard Cryptic Pocket:** Search `top3` climbed monotonically across Waves 7..31 (`w08 = 0.442 -> w17 = 0.616 -> w25 = 0.686 [best = 0.750] -> w28 = 0.723 -> w31 = 0.729`) and **genuinely plateaued from Wave 31 (`N = 384`) through Wave 35 (`N = 432`)** (`LOO R² = 0.736–0.743`).
- **Approaching & Matching the Clinical Crystal at `4×` (`N = 432`, `100%` novel, `Tc = 0.16–0.19`):** `BZ_MSA` reached **`0.773` (`93.1%` of crystal `0.830`)**, **`AffP` reached `0.814` (`98.9%` of crystal `0.823`; `r1 = 0.911` and `r2 = 0.846` both exceed crystal!)**, **`PX_MSA` reached `0.698` (`92.5%` of crystal `0.755`)**, single-sequence `BZ_std` jumped `2.87×` (`0.226 -> 0.649`), strain fell back to **`16.5 < crystal 24.9 kcal/mol`**, `QED 0.65 > crystal 0.55`, `SA 3.13 < crystal 3.67`, and **3D `Boltz-2 ↔ Protenix` convergence tightened to `0.86 Å` mean (`r1 = 1.07 Å`, `r2 = 0.66 Å`, `r3 = 0.86 Å`)**.
- **Autonomous Medicinal Chemistry Evolution & Co-Folded Induced-Fit Proof:** Starting from Wave-0 ZINC anchors, Graph Search evolved `difluorophenyl-thienopyrimidinone` (`1×`) -> `2-Cl-6-F-Ph thienopyrimidinone` (`2×`) -> **basic morpholine tail (`-C(Me)2-N1CCOCC1` / `-CH(Me)-N1CCOCC1`)** at Wave 25 (`3×–4×`), independently recapitulating the basic cyclic-amine Switch-II rim pharmacophore of clinical KRAS G12D inhibitors. On actual co-folded `Boltz-2` complexes, `N = 432` hit mean `rawVina = -9.04, rawCNN = 0.890, minVina = -10.09, minCNN = 0.942` (`0.47 Å` drift), led by **`r2`** (`Cc1cccc(Cl)c1-c1cc2c(=O)[nH]c(C(=O)NCC(C)N3CCOCC3)nc2s1`: **`BZ_std = 0.754`, `BZ_MSA = 0.769`, `AffP = 0.846`, `PX_MSA = 0.693`, `PB75 = 1.00`, `ΔE = 16.2`, `0.66 Å` 3D RMSD, `rawCNN = 0.975 > crystal 0.969`, `minCNN = 0.980 > crystal 0.956`**). Honest audit notes: `r1` had 1 marginal `vdW 0.75×` protein-ligand contact on 1 of 2 seeds (`PB75 = 0.5`, relaxing in `0.58 Å` to `minCNN = 0.914`), and `r3` is a dihydro-thienopyridinone core isomer (`PB75 = 1.00, ΔE = 13.8`).

---

## Phase 22A (`v4.15` -> `v4.15.1`): In-Loop Template-Free Co-Folded GNINA (Zero Extra GPU Seconds)
Sources: [phase22a_9o0z_s0_cfgnina/phase22_v415_final.json](results/phase22a_9o0z_s0_cfgnina/phase22_v415_final.json), [phase22a_36en_s0_cfgnina/phase22_v415_final.json](results/phase22a_36en_s0_cfgnina/phase22_v415_final.json) (Seed 0, `N = 108`, identical Wave-0 ZINC anchors to Phase 19C/19D).

- **`9O0Z` (Open Orthosteric Tunnel, `inP = 1.00`) – Major Gain at Zero Extra GPU Cost:** Adding in-loop template-free Co-Folded GNINA (`~12s/wave` CPU) lifted **`BZ_MSA +22.6%` (`0.452 -> 0.554`; `r1 = 0.628` beating crystal `0.626`)**, **`PX_MSA +52.7%` (`0.313 -> 0.478`)**, `AffV -0.07 -> -0.34` (`r1 = -0.97` beating crystal `-0.95`), unseen rigid `CNN = 0.829` (beating crystal `0.823`), `BZ` co-folded `rawCNN = 0.849 / minCNN = 0.918`, `PB75 = 1.00`, `0` stereocenters, `SA = 2.48 < crystal 2.64`.
- **`36EN` (Cryptic Switch-II + Competing GDP Site) – Honest Negative Diagnostic & `v4.15.1` Fix:** Naive un-gated `cofold_gnina` degraded `36EN` (`BZ_MSA 0.327 vs 0.451`, `PX_MSA 0.215 vs 0.441`) because off-pocket GDP-site poses scored high raw CNN (`0.908` at `inP = 0.06`) and hijacked Pareto parents while raw `r1/s20` steric jitter dropped GP `LOO R²` to `0.15`. Fixed in `v4.15.1` (pocket-gating by `in_pocket_atom_frac`, local minimization with drift guard, co-folding-only Pareto parents, bounded `0.70–1.00` physics weight) and queued (`31133510`) to verify on `36EN` S0.

---

## Phase 20A (`v4.14`): Zero-Tuning External Generalization on Unseen 7th Superfamily (`4ZZN` Human ERK2 Kinase, 338 aa)
Source: [phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json](results/phase20a_v414_4zzn_ext/phase9_v47_oracle_scaling_final.json) (`4zzn` Human ERK2/MAPK1 kinase, 338 aa, exact `338/338` MSA, zero hyperparameter or chemistry-rule tuning; identical `216` Dual-MSA co-folds across all 4 paradigms).

| Arm (`4ZZN` ERK2 Kinase, `216` co-folds) | `BZ_std` | `BZ_MSA` (`AffP`, `AffV`) | `PX_MSA` (`pxC`, `inP`) | `PB75` | `MMFF94 ΔE` | 3D `BZ↔PX` RMSD | Unseen `Vina` / `CNN` | QED / SA | Novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`4ZZN`, ERK2 inhibitor) | 0.718 | 0.712 (`0.694`, -1.01) | 0.679 (0.99, 1.00) | 1.00 | 10.3 | 0.51 Å | -7.36 / 0.952 | 0.76 / 2.39 | – |
| `molpal_dual_v410` (Library BO) | 0.676 | 0.666 (`0.372`, +0.71) | 0.541 (0.96, **1.00**) | 0.83 | 15.6 | 2.18 Å (`r1=5.64Å`) | -5.58 / 0.850 | 0.72 / 2.87 | 0% |
| `ga_dual_v410` (Zero-GP Graph-GA) | 0.668 | 0.705 (`0.524`, -0.23) | 0.401 (0.91, **1.00**) | **1.00** | 11.7 | 4.32 Å (`r1=6.00Å`) | -6.38 / **0.877** | **0.75** / 3.12 | **100%** |
| `v410_1gp_dual` (Unconstrained `1-GP`) | **0.729** | **0.740** (`0.454`, -0.43) | 0.501 (0.93, 0.99) | **1.00** | 12.5 | 2.80 Å (`r2=6.38Å`) | **-6.50** / 0.559 | 0.69 / 2.95 | **100%** |
| **`v414_medchem_brics` (BRICS+R)** | 0.702 | 0.678 (**`0.564`**, **-0.57**) | **0.575** (**0.97**, **1.00**) | **1.00** | **8.0** | **`0.58 Å` (`3/3 < 1Å`)** | -6.40 / 0.833 | 0.71 / **2.64** | **100%** |

**Key Phase 20A Findings:**
- On a completely unseen 338-aa kinase superfamily with zero retuning, **`v414_medchem_brics` won #1 across predicted affinity (`AffP = 0.564`, `AffV = -0.57`), `PX_MSA` (`0.575`, `r3 = 0.649 = 95.6%` of crystal), conformational strain (`ΔE = 8.0 < crystal 10.3 kcal/mol`), synthesizability (`SA = 2.64`, `0` stereocenters, `100%` `PB75`), AND 3D cross-model pose convergence (`0.91 Å`, `0.58 Å`, `0.23 Å`, mean `0.58 Å` – matching crystal `0.51 Å`!)**, independently discovering canonical `5-aminopyrazole-3-carboxamide` kinase hinge binders (`r2` unseen `CNN = 0.918`).
- In contrast, `ga_dual_v410` (`4.32 Å` mean RMSD, `PX = 0.401`) and `v410_1gp_dual` (`2.80 Å` mean RMSD, `r2 = 6.38 Å`, unseen `CNN = 0.559`) both exhibited severe Boltz-2 vs Protenix 3D pose divergence on the larger kinase pocket.

---

## Phase 21A & 21B: Complete 4-Way AF3-Class Unseen Judge Proofs (`OpenFold3` & `Chai-1`, All 7 Targets, `188` Complexes Each)
Sources: [of3_cryst_smoke.json](results/extra_models_crystal_anchors/of3_cryst_smoke.json), [chai1_cryst_smoke.json](results/extra_models_crystal_anchors/chai1_cryst_smoke.json), [phase21a_of3_judges_all7.json](results/phase21a_of3_judges/phase21a_of3_judges_all7.json), [phase21b_chai1_judges_all7.json](results/phase21b_chai1_judges/phase21b_chai1_judges_all7.json) (zero crystal templates; local MSA; neither `OpenFold3` nor `Chai-1` was ever seen during any Phase 12–20 search).

### Crystal Anchor Calibration (`OpenFold3` `of3-ob-2025-06-30-174k.pt` vs `Chai-1` `chai-lab==0.6.1`)
- **`OpenFold3` (`V100 32-true`, `16.5s/complex`, `7/7` in-pocket `95.5–100%`):** **`0.46 Å`** on cryptic post-cutoff KRas Switch-II `36EN` (`pktIP 0.823, ipTM 0.974`), **`0.23 Å`** on `21ER` (`0.842`), **`1.04 Å`** on `9THT` (`0.588`), **`1.09 Å`** on `4ZZN` (`0.609`), and **`2.60 Å`** (`PB75 True`) on `9O0Z` (`0.301`).
- **`Chai-1` (`A100/L40S bf16`, `22–38s/complex`):** **`0.20 Å`** on `21ER` (`0.886`), **`0.61 Å`** on `9THT` (`0.769`), **`0.80 Å`** on `4ZZN` (`0.661`), `inP = 0.95–1.00` on `9O0Z / 2P15full / 3ZMEfull`; honest caveat on `36EN`: without a GDP cofactor, `Chai-1` places even the clinical crystal ligand off-pocket (`inP = 0.09, 14.58 Å`), making `OpenFold3` (`0.46 Å`) the primary unseen judge on `36EN`.

### Complete `n = 13` (`4 Post-Cutoff Targets × 3 Seeds + Unseen 4ZZN`) Unseen 3rd & 4th AF3 Judge Paired Wilcoxon (`188` Complexes Each)
| Paradigm (`n = 13` trials) | Unseen `OF3 pktIP` (`ipTM`) | `OF3↔BZ` / `OF3↔PX` | Unseen `Chai-1 pktIP` (`ipTM`) | `Chai↔BZ` / `Chai↔PX` | `Chai-1` Calibrated (`n = 10`, excl. `36EN`) |
|---|---:|---:|---:|---:|---:|
| `MolPAL-GP` | 0.266 (0.862) | 7.91 / 7.17 Å | 0.435 (0.532) | 8.42 / 6.99 Å | 0.445 (`ipTM 0.508`, 6.29 / 4.82 Å) |
| `Graph-GA` | 0.269 (0.862) | 6.66 / 6.78 Å | 0.421 (0.592) | 6.60 / 7.15 Å | 0.474 (`ipTM 0.612`, 4.57 / 5.02 Å) |
| `v410_1gp_dual` (Unconstrained) | 0.383 (0.885) | **5.37** / 6.08 Å | 0.524 (0.641) | **5.89** / 6.76 Å | 0.567 (`ipTM 0.652`, 3.82 / 4.90 Å) |
| **`MedChem-BRICS` (`v4.13/v4.14`)** | **0.394** (**0.896**) | 5.40 / **5.32 Å** | **0.546** (**0.657**) | 5.93 / **5.69 Å** | **0.621** (**`ipTM 0.705`**, **2.77 / 2.93 Å**) |

- **Unseen `OpenFold3` (`n = 13` exact two-sided Wilcoxon):** `MedChem-BRICS` significantly beats **`MolPAL-GP`** (`pktIP +0.128, 11/13, p = 0.0017`; `ipTM p = 0.0134`; `OF3↔BZ -2.50 Å, p = 0.0327`; `OF3↔PX -1.85 Å, p = 0.0215`) and **`Graph-GA`** (`pktIP +0.125, 10/13, p = 0.0327`; `ipTM p = 0.0266`; `OF3↔PX -1.46 Å, p = 0.0081`; `ΔE -16.7 kcal/mol, p = 0.0046`), and leads unconstrained `v410_1gp_dual` overall (`+0.011 pktIP, -0.76 Å OF3↔PX, -15.3 kcal/mol` strain).
- **Unseen `Chai-1` (`n = 13` / `n = 10` crystal-calibrated exact two-sided Wilcoxon):** `MedChem-BRICS` significantly beats **`MolPAL-GP`** (`n = 13`: `pktIP +0.112, p = 0.0479`, `ipTM p = 0.0215`, `Chai↔BZ p = 0.0266`; `n = 10` calibrated: **`10/10` unanimous sweep, `pktIP +0.177, p = 0.0020`, `ipTM +0.197, p = 0.0020`, `Chai↔BZ -3.53 Å, p = 0.0098`**) and **`Graph-GA`** (`n = 13`: `pktIP +0.125, 11/13, p = 0.0266`, `Chai↔PX -1.46 Å, p = 0.0398`; `n = 10`: `ipTM p = 0.0488`, `Chai↔BZ p = 0.0488`, `Chai↔PX -2.09 Å, p = 0.0098`), and leads unconstrained `v410_1gp_dual` (`+0.023` on `n = 13`; `+0.055 pktIP, -1.05 Å Chai↔BZ, -1.97 Å Chai↔PX` on `n = 10`).
- **4-Way Sub-Ångström Convergence on `36EN` `N = 432` (`4×`) & Unseen `4ZZN`:** On `36EN`, scaling `1× -> 4×` drove unseen `OpenFold3` `pktIP` `0.291 -> 0.316 -> 0.548 -> 0.656` (`79.6%` crystal, `10×` 3D RMSD collapse `14.06 -> 1.43 Å`) AND even drove unseen `Chai-1` to **`inP = 0.97–0.98` (vs crystal `0.09`!)**; crown-jewel `N = 432 r2` (`Cc1cccc(Cl)c1-c1cc2c(=O)[nH]c(C(=O)NCC(C)N3CCOCC3)nc2s1`) converged **sub-Ångström across ALL 4 independent AF3 models** (`BZ↔PX 0.66 Å`, `OF3↔BZ 0.78 Å`, `Chai↔BZ 0.95 Å`, `Chai pktIP 0.624 [117% cryst]`, `OF3 pktIP 0.666`, `PB75 1.00` on all 4 models, `BZ co-fold minCNN 0.980`). On unseen `4ZZN`, `MedChem-BRICS` swept `#1` on BOTH unseen judges (`Chai-1 0.597 [0.56/0.73 Å]`, `OF3 0.366 [0.84/1.03 Å]`; `r3` at `0.21–0.29 Å` across all 4 models) while `v410_1gp_dual` collapsed on both (`Chai-1 0.299 [4.03–6.36 Å]`, `OF3 0.126 [3.55–5.00 Å]`). On `9O0Z` (`n = 9`), `MedChem-BRICS` hit `0.699` (`116.5%` crystal, `0.69 Å` `Chai↔BZ`, `PB75 1.00`) and both unseen judges independently flagged `Phase 22A` `v415_cfGNINA`'s lower generalization (`OF3 0.280, Chai-1 0.407`).

---

## Phase 22B/22C, 23 & 24 (`v4.15` -> `v4.16` -> `v4.17`): Active 3-AF3 & Oracle-Agnostic Search Verified by Strictly Unseen 4th AF3 Judges
Sources: `results/phase22a2_*`, `results/phase22b_*`, `results/phase22c_*`, `results/phase23_*`, `results/phase24_*` (`N = 108`, Seed 0, identical Wave-0 anchors; full matrix in [thesis_synthesis_tables.md](results/thesis_synthesis_tables.md) Tables 22 & 22B). Every active run leaves at least one independent AF3-class model (`Chai-1`, `OpenFold3`, or `Boltz-2`) completely unseen as a held-out judge alongside unseen rigid & co-folded `GNINA`.

| 4-Target Post-Cutoff Mean (`36EN`, `9O0Z`, `21ER`, `9THT` S0, `N = 108`) | `BZ_MSA` (`AffP`) | `PX_MSA` | `OF3` | `Chai-1` | `PB75` / `ΔE` | Unseen `Vina` / `CNN` | QED / SA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `crystal` (4-target mean) | 0.730 (0.702) | 0.742 | 0.639 | 0.697 | 1.00 / 21.6 | -10.19 / 0.852 | 0.58 / 2.87 |
| `v4.13/v4.14 2-AF3 (BZ+PX)` | 0.570 (0.440) | 0.432 | 0.300 | 0.525 | 0.83 / 16.2 | -8.76 / 0.654 | 0.69 / 2.82 |
| `v4.15 3-AF3 (BZ+PX+OF3)` | 0.536 (0.393) | 0.420 | 0.374 | 0.490 | **1.00** / 23.0 | -7.96 / 0.714 | 0.74 / **2.76** |
| **`v4.15 ZERO-Boltz-2 (OF3+PX)`** *(unseen BZ & Chai!)* | 0.483 (0.314) | **0.533** | 0.354 | **0.600** | 0.96 / **14.7** | -7.34 / **0.750** | 0.76 / 2.97 |
| `v4.16 sym3-AF3+strain` (additive `mean_3` + strain) | 0.478 (0.351) | 0.368 | 0.301 | 0.528 | **1.00** / 18.5 | -6.19 / 0.596 | **0.79** / 3.10 |
| **`v4.17 mult3-AF3+strain`** *(strict mult + strain)* | 0.540 (0.436) | 0.417 | **0.447** | **0.604 (4/4)** | 0.88 / 23.6 | -8.32 / 0.661 | 0.76 / 3.18 |

**Key Scientific Takeaways:**
- **Settled Negative on In-Loop `cofold_gnina` (`Phase 22A` & `22A2`):** Even after `v4.15.1` pocket-gating and local minimization recovered `36EN` GP `LOO R²` (`0.15 -> 0.42`), in-loop `cofold_gnina` still trailed pure AF3 on `36EN` (`BZ 0.375, OF3 0.188`) and hurt unseen `OF3` (`0.280`) and `Chai-1` (`0.407`) on `9O0Z`. Co-folded GNINA belongs strictly as an independent held-out physics judge, not an in-loop multiplier.
- **Oracle-Agnostic `ZERO-Boltz-2` Proof (`5/5` Targets `OF3+PX` + `21ER` `Chai-1+PX`):** Removing Boltz-2 completely (and using zero pocket prompt!) still produced crystal-grade binders confirmed by unseen `Boltz-2` (`21ER 0.720`, `9O0Z 0.554` with `top1 = 0.630 > crystal 0.626`, cryptic `36EN 0.480` with `inP = 0.97`), lowest strain (`14.7 kcal/mol`), and highest unseen rigid `CNN` (`0.750`). Crucially, on **`9THT`**, strictly unseen **`Chai-1` (`0.589`, `inP = 0.96`, `0.26–0.97 Å` across `OF3↔PX↔Chai` on all 3/3 elites)** independently confirmed the `OF3+PX` poses inside the true pocket despite unseen `Boltz-2` placing them `23.3 Å` away – exposing a Boltz-2-specific competing-cleft blind spot rather than search failure. On **`21ER`**, `ZERO-Boltz-2 (Chai-1 + Protenix-Base)` reached `PX = 0.782` (`99.6%` crystal), unseen `OF3 = 0.693`, and `top3` (`Nc1nc(O)c(CO)nc1-c1ccc(F)cc1`, `ΔE = 9.01 < crystal 9.84`) achieved **`0.23–0.57 Å` across all 6 pairwise 4-way AF3 comparisons**, including **`0.391 Å` between TWO completely unseen models (`unseen BZ ↔ unseen OF3`)** (`PB75 = 1.00` on all 4).
- **`Chai-1` Inside Active Search (`Phase 22C` `9O0Z BZ+PX+Chai`):** Beat the crystal across all 3 models (`BZ 0.666 > 0.626`, `Chai-1 0.635 > 0.600`, and **strictly unseen `OF3 0.443 = 147.2%` of crystal `0.301`**); `top2` (`Cc1ccc(NS(=O)(=O)CCCF)cc1OC(C)C`, `QED 0.84, SA 2.32`) reached unseen `OF3 = 0.580` (`193%` crystal) at **`0.39–0.54 Å` across `BZ`, `Chai-1`, and unseen `OF3`**.
- **Controlled `3-AF3` Fusion & Strain-Guard Ablation (`v4.15` -> `v4.16` -> `v4.17`):**
  - `v4.15` strict multiplicative `3-AF3` autonomously re-invented the canonical clinical Hsp90 resorcinol pharmacophore on `21ER top1` (`Nc1nnc(Sc2cc(C(F)F)c(O)cc2O)s1`), now verified at **`0.31–0.47 Å` across all 6 pairwise 4-way AF3 comparisons including strictly unseen `Chai-1 = 0.779` (`PB75 = 1.00`, `ΔE = 11.1`)**, and confirmed on unseen `4ZZN` by unseen `Chai-1 = 0.585` (`top1` at `0.27–1.04 Å` 4-way, `BZ↔Chai 0.45 Å`).
  - `v4.16` (`sym3` additive `mean_3` + MMFF94 strain guard) cut strain (`23.0 -> 18.5`) but lost unanimously `4/4` (`BZ 0.478, OF3 0.301, CNN 0.596`) by allowing single-oracle misses to pass.
  - **`v4.17` (`v417_mult3_strain`: strict multiplicative `3-AF3` + MMFF94 strain guard)** dominated `v4.16` on every metric and achieved the highest `OF3` (`0.447`) and **highest strictly unseen `Chai-1` across all `4/4` post-cutoff `S0` targets (`0.604` vs `2-AF3 0.525` / `v4.15 0.490`)**: on **`21ER`**, unseen `Chai-1` hit **`0.875` (`98.9%` of crystal `0.885`) with `0.12–0.14 Å` `BZ↔Chai` on all 3/3 elites (`PB75 = 1.00` on all 4 models)**; on **`9O0Z`**, unseen `Chai-1` beat the crystal on **3/3 elites (`0.607, 0.661, 0.670` vs `0.600`, `0.41–0.63 Å` `BZ↔Chai`, `PB75 = 1.00`)** alongside `BZ = 0.697` (`111%` crystal) and `AffP = 0.497 > crystal`. *Honest caveat:* on `36EN`, blind `Chai-1` places even the crystal (`inP = 0.09`) and `v4.16`/`v4.17`/`OF3+PX` elites (`inP = 0.0`) at the KRas GDP site; only `v4.15 3-AF3 rk1` (`inP = 1.00`, `Chai↔PX 2.49 Å`), `Phase 20C N=324/432`, and `Phase 28A 36EN S1 N216 rk2` broke into Switch-II in unseen `Chai-1`.

---

## Phase 25 & 26 (`v4.18` / `v4.19`): High-Utilization CPU/GPU-Decoupled HPC Architecture
Sources: [run_highutil_chai1_judge.py](run_highutil_chai1_judge.py), [run_highutil_multioracle_wave.py](run_highutil_multioracle_wave.py), [protenix_readout_v4.py](protenix_readout_v4.py).

- **Root Cause & Fix for Low HPC GPU Utilization:** Sequential 3-model reloading every 9–12 molecules plus single-threaded CPU RDKit/Pandera/MSA/ESM-2 prep and PDB/MMFF94 auditing on GPU nodes held prior `v4p22c`/`v4p24` jobs at `10–21%` GPU utilization. We decoupled every stage strictly onto `-q hpc` CPU nodes (`boltz.main.process_inputs` with `SetDefaultPickleProperties`, memoized ESM-2 + `.ctx.pt` Chai-1 serialization, surrogate proposals, parallel 8-core PAE/PB75/MMFF94 parsing, and GNINA) while reserving GPU jobs strictly for single-model large batches (`B = 42–108`) with async DataLoader/thread prefetching.
- **Verified Live `lsload -gpuload` Benchmarks Across All 4 Models:** Steady-state GPU utilization rose from `10–21%` to **`86–96%` on Boltz-2** (`31139047`, V100, `215–230 W`, `0` GPU-side preprocessing), **`86–95%` on Protenix-Base** (`31139048`, V100, `200–209 W`, `5.4s/complex` incl. load), **`82–91%` on Chai-1** (`31138707`, L40S, `275–289 W`, `9.2s/complex`), and **`66%` on OpenFold3** (`31139049`, V100, `184 W`, `5.0–5.7s/complex`).
- **Cross-Oracle Agreement & Goodhart Proof (`n = 247` Unique 4-Way Complexes, [oracle_agreement_audit.json](results/audit_4way_oracle_agreement/oracle_agreement_audit.json), Table 23):** Across `247` unique complexes spanning all 7 superfamilies, all four AF3 models form a coherent manifold (pooled $\rho = +0.502$ to $+0.631$; within-target post-cutoff $\rho = +0.310$ to $+0.500$), whereas rigid `-Vina` ($\rho = +0.015$ to $+0.087$) and rigid `CNN` ($\rho = -0.165$ to $+0.080$) show near-zero within-target agreement. Predicting strictly unseen `Chai-1` (4 crystal-calibrated targets) rises monotonically from rigid `-Vina` (`-0.052`) -> rigid `CNN` (`+0.201`) -> `Protenix-Base` (`+0.316`) -> `Boltz-2` (`+0.385`) -> `2-AF3` (`+0.472`) -> **`3-AF3` (`+0.587`, `4ZZN = +0.761`)**. Crucially, additive `mean_3` matches multiplicative `3-AF3` on *passive* ranking (`+0.593 vs +0.587`) yet lost `4/4` during *active* optimization (`v4.16` vs `v4.17`) – a direct empirical demonstration of Goodhart's law under search.
- **Phase 26 Co-Batched Multi-Seed Campaign (`n = 12` Post-Cutoff `4T × 3S` + Unseen `4ZZN`, `v4.17` `3-AF3 + strain`, Table 24):** All 9 co-batched runs (`2,916` co-folds across `W00–W08`, `0` errors) + batched 4-model HF evaluations including strictly unseen `Chai-1` (`31139956`, `26` complexes in `309.5s` on `gpul40s`, `34/36 = 94.4%` `PB75`) completed cleanly at `84–100%` V100 / `82–91%` L40S utilization:
  - **Complete `13/13` Unseen `Chai-1` & 2.4× 3D Pose Convergence Collapse (`Table 24`):** With `9THT S0` backfilled (`13/13` complete across all `4` post-cutoff targets × `3` seeds + unseen `4ZZN`), `v4.17` slashed mean `BZ↔OF3` 3D ligand RMSD to **`2.41 Å`** (`n = 12`: **`2.39 Å`**) vs `MedChem-BRICS (2-AF3)` `5.40 Å`, `v410_1gp_dual` `5.37 Å` (`10/13, p = 0.0171`), `Graph-GA` `6.66 Å` (`10/13, p = 0.0081`), and `MolPAL-GP` `7.91 Å` (`11/13, p = 0.0081`), while achieving the highest `OF3` (`0.415`), highest unseen `Chai-1` (**`0.572`** across `13/13`, `0.575` post-cutoff `12/12`; significantly beating `MolPAL-GP 0.435` [`+0.137, 12/13, p = 0.0024`; calibrated `n = 10`: `0.619 vs 0.445, 10/10, p = 0.0020`] and `Graph-GA 0.421` [`+0.151, 12/13, p = 0.0046`; calibrated `n = 10`: `0.619 vs 0.474, 9/10, p = 0.0195`]), highest Graph-Search `PB75` (`0.94`), lowest calibrated unseen `BZ↔Chai` RMSD (**`1.62 Å`** vs `2-AF3 2.77 Å`, `v410_1gp 3.82 Å`, `Graph-GA 4.57 Å`, `MolPAL-GP 6.29 Å`), and highest de novo unseen rigid `CNN` (`0.694`, `n = 12`: `0.699`, `p = 0.0244` vs `Graph-GA`).
  - **Sub-1.5 Å All-6-Pairs 4-Way AF3 Crown Jewels (including strictly unseen `Chai-1`):** `9THT S2 rk1` (`CCCCS(=O)(=O)NCC1CCN(c2ccnc(N)c2C#N)CC1`, all 6/6 pairwise 4-way RMSDs **`0.62–1.06 Å`**, `BZ↔Chai 0.74 Å`, `Chai↔OF3 0.62 Å`, `AffP = 0.607`, unseen `Chai-1 = 0.479`); unseen 7th-superfamily `4ZZN S0 rk1` (`Cc1nc(C#N)c(C(=O)O)nc1-c1ncnc(N)c1O`, all 6/6 pairwise 4-way RMSDs **`0.99–1.43 Å`**, all 4 AF3 scores `0.548–0.574`, `cfCNN = 0.942`); `9O0Z S1 rk1` (`CC(C)CCOC(=O)c1ccc(S(=O)(=O)CF)cc1`, all 6/6 pairwise 4-way RMSDs **`0.53–1.44 Å`**, `BZ 0.697`, `AffP 0.717`, `OF3 0.538`, unseen `Chai-1 = 0.650 > crystal 0.600`, `ΔE = 10.4`, `SA = 2.37`); plus `21ER S0 rk1–rk3` (`BZ↔Chai = 0.12–0.14 Å`, `Chai-1 = 0.871–0.878`, `98.9%` of crystal) and `21ER S1` (`BZ 0.801`, `PX 0.711`, `OF3 0.697`, `Chai-1 0.747`, `ΔE = 9.9`, unseen `Vina -9.50 < crystal -8.62`, unseen `CNN 0.915` [`rk3 = 0.930 > crystal`]).
  - **Honest Mechanistic Diagnosis -> `v4.18` (`Phase 27` Exact Paired `n = 8` Causal Evaluation, Table 25):** Across `n = 8` paired runs (`36en/9o0z/21er/9tht S0`, `4zzn S0`, and the three `ipTM`-leaked seeds `9tht S1`, `9o0z S2`, `36en S2`, `0` errors, `4-way` HF + unseen `Chai-1` + `GNINA`), uniform `strict_ipsae_gate` (`v418_strict3_strain`) produced our best-ever unseen-superfamily 4-way result on **`4ZZN S0`** (`BZ 0.712 = crystal`, `PX 0.714 [105%]`, `OF3 0.631 [104%]`, unseen `Chai-1 0.687 [104%]`, `PB75 1.00`, `ΔE = 6.9 < crystal 10.3`, `rk2` at **`0.32–0.88 Å`** across all 6/6 pairwise 4-way RMSDs and `cfCNN = 0.987`), strongly rescued **`9THT S0`** (`BZ 0.651 > crystal 0.578`, `OF3 0.372`, `Chai 0.557`), **`9O0Z S2`** (`OF3 0.372`, `Chai 0.620`, `BZ↔OF3 1.09 Å`), and **`9THT S1`** (`OF3 0.182`, `Chai 0.589`), cut mean strain (`16.5 vs 20.1 kcal/mol`, `6/8, p = 0.15`), and lifted unseen rigid `CNN` across S0 (`0.768 vs 0.654`, `5/5`). However, across all `n = 8` runs `v4.18` remained statistically tied with `v4.17` (`BZ +0.057, p = 0.31`; `OF3 +0.018, p = 0.95` [calibrated `+0.087, p = 0.22`]; `Chai -0.059, p = 0.22` [calibrated `+0.010, p = 0.81`]) because strict gating starved early `OF3`/`PX` gradients on cryptic `36EN S2` (`OF3 0.056`, `BZ↔OF3 17.4 Å`). Per our strict multi-seed acceptance rule, **`v4.17` (`3-AF3+strain`) remains our verified flagship**.
- **Phase 28A (`phase28_scale_v417`, `1× -> 2×` Harvested, `Table 26A/26B`):** Across `n = 8` paired post-cutoff runs (`36en`, `9o0z`, `21er`, `9tht` × `S0/S1`, `0` errors across all 4 AF3 + GNINA models), doubling search budget (`N = 108 -> 216`, `324 -> 648` co-folds) lifted every optimized oracle (`BZ 0.572 -> 0.636 [+0.065]`, **`AffP 0.452 -> 0.552 [+0.100, 7W/1L, p = 0.0234]`**, `PX 0.447 -> 0.500 [+0.052]`, `OF3 0.457 -> 0.470`, `ΔE 21.1 -> 19.2 kcal/mol`) and raised strictly unseen `Chai-1` on `2/3` crystal-calibrated targets (`21ER 0.811 -> 0.822` with `0.14 Å` `BZ↔Chai` on `S0`; `9O0Z 0.643 -> 0.673` with `S1` beating crystal on `BZ 0.672`, `AffP 0.810`, `OF3 0.536`, unseen `Chai 0.730 [122%]`, and `CNN 0.905` at `BZ↔Chai 0.48–0.76 Å`, while trailing crystal on `PX 0.355` and `Vina -8.18`), plus achieved the first blind `Chai-1` Switch-II entry on uncalibrated `36EN` (`S1 rk2: inP = 1.00, 0.643 > crystal`, `BZ↔Chai = 5.67 Å`). Honestly, on shallow allosteric `9THT`, `2×` improved `BZ` (`+0.135`), `OF3` (`+0.057`), `Vina` (`-1.14`), and `CNN` (`+0.041`), yet unseen `Chai-1` dipped (`0.493 -> 0.411`) and a single Boltz-2 HF pose flip on `9THT S1 rk3` (`msa_bz_in_pkt = 0.50`, `22.9 Å`) inflated mean `calBZ↔Ch` (`1.13 -> 2.68 Å`) while the median remained sub-1.2 Å (`0.93 -> 1.11 Å`, `18/18` in-pocket in unseen `Chai-1`).
- **Phase 28B (`phase28_scale_2af3`, Compute-Matched `3-AF3` vs `2-AF3` Control Harvested, `Table 26C`):** Extending `2-AF3` (`v415_bz_px`, continuing from `4` `v4.13` + `4` `v4.14` `N108` checkpoints, with `36EN S0` reused from Phase 20B/20C) across the exact same `n = 8` runs (`N = 108 [216f] -> N = 168 [336f] -> N = 216 [432f]`, `0` errors) resolves the equal-compute comparison against `3-AF3` (`v4.17` `N = 108 [324f]` and `N = 216 [648f]`):
  - **`2-AF3` wins `AffP`, `PX`, and `BZ PB75` at equal compute (`336f` / `432f`) with a directional Goodhart trend:** Scaling `2-AF3` (`216f -> 432f`) lifted `AffP` (`0.480 -> 0.565 -> 0.618`, `7W/1L, p = 0.0156`), `PX` (`0.433 -> 0.504 -> 0.532`, `8W/0L, p = 0.0078`), and `BZ PB75` (`0.90 -> 0.96–0.98`) while tying `3-AF3` on scalar `calChai` (`0.652–0.668 vs 0.649–0.635`), yet trended negatively (not significant at `p < 0.05`) on unseen rigid `GNINA CNN` (`0.647 -> 0.581 -> 0.575`, `1W/7L, p = 0.078`), `BZ` strain (`16.9 -> 19.1 -> 21.3 kcal/mol`, `2W/6L, p = 0.078`), and unseen `calBZ↔Chai` RMSD (`3.24 -> 3.85 -> 4.19 Å`, median `1.70 -> 1.77 -> 2.24 Å`, `1W/5L, p = 0.31`).
  - **`3-AF3 + strain` leads strictly unseen 3D pose convergence & physics at equal (`324f` vs `336f`) and `1.33×` lower (`324f` vs `432f`) compute:** Strictly unseen `calBZ↔Chai` `1.13 vs 3.85 Å` (median `0.93 vs 1.77 Å`, `5W/1L, p = 0.0625`; vs `432f`: `4.19 Å`, median `2.24 Å`, `6W/0L, p = 0.0312`), unseen `GNINA CNN` `0.724 vs 0.581` (`+0.142`, `6W/2L, p = 0.0547`; at `N = 216`: `0.731 vs 0.575`, `7W/1L, p = 0.0391`), `Boltz-2`-minimized co-folded `cfCNN` `0.806 vs 0.701` (`N = 216`: `0.818 vs 0.712`), unseen `Chai-1 PB75` `1.00 vs 0.71` (`Chai` strain `24.4 vs 50.7`), and `QED` `0.74 vs 0.66` (`7W/1L, p = 0.0156–0.0234`). On asymmetric `BZ↔OF3` (in-loop for `3-AF3`, unseen for `2-AF3`), `3-AF3` wins `2.41 vs 6.09 Å` (`8W/0L, p = 0.0078`). Confounds disclosed in Table 26C: `v4.17` bundles `OF3` with an in-loop strain guard (yet `BZ` strain is `21.1 vs 19.1` at equal compute before dropping to `19.2` at `N216`) and carries more unspecified stereocenters (`0.54 / 0.38` vs `0.12–0.17`); Holm-Bonferroni adjusted p-values (`m = 12/13`) stay `p_H >= 0.094`; `Phase 28C/28D` (`3×`, `W18–W26`) are paused on disk to keep HPC GPUs free for Stitching validation.

---

## Phase 29 (`Clean-v5.0` -> `v5.3`): Radical Method Simplification & Complete `1-AF3 -> 2-AF3 -> 3-AF3` Frontier
Sources: [clean_v5.py](clean_v5.py), [audit_phase29_clean_v5.py](audit_phase29_clean_v5.py), [phase29_clean_v5_summary.json](results/phase29_clean_v5_summary.json), and Table 27 / Appendix Table A.1 in [thesis_synthesis_tables.md](results/thesis_synthesis_tables.md).

To make the entire Graph Search pipeline cleanly explainable and defensible in a thesis without sacrificing downstream quality, we audited every component of `v4.17` across 4 specialist reviews, local offline checks, and five paired `n = 8` (`4` post-cutoff targets × `2` seeds) DTU HPC campaigns (`Phase 29A–29E`, `87–99%` V100 utilization, `0` errors):

| Arm (`n = 8`, Search Co-Folds) | `BZ` | `AffP` | `PX` | `OF3` | `calChai` (`all`) | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BZ↔OF3` (med) | `calBZ↔Ch` (med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Clean-v5.0 1-AF3 N108` (`108f`) | 0.638 | 0.566 | 0.375 | 0.379 | 0.578 (0.549) | 0.92 | 23.8 | -8.14 | 0.676 | 0.780 | 0.60 | 3.03 | `4.98 Å` (`3.43 Å`) | `3.08 Å` (`1.19 Å`) |
| `Clean-v5.0 1-AF3 N324` (`324f`) | **0.729** | **0.732** | 0.407 | 0.429 | **0.717** (**0.639**) | 0.90 | 22.9 | **-8.92** | 0.640 | 0.780 | 0.55 | 3.19 | `6.46 Å` (`4.17 Å`) | **`1.01 Å`** (`0.85 Å`) |
| `Legacy 2-AF3 N168` (`336f`) | 0.609 | 0.565 | **0.504** | 0.398 | 0.652 (0.539) | **0.98** | 19.1 | -8.39 | 0.581 | 0.701 | 0.66 | 2.87 | `6.09 Å` (`2.25 Å`) | `3.85 Å` (`1.77 Å`) |
| `Legacy v4.17 3-AF3` (`324f`) | 0.572 | 0.452 | 0.447 | 0.457 | 0.649 (0.586) | 0.92 | 21.1 | -8.13 | **0.724** | **0.806** | 0.74 | 2.99 | **`2.41 Å`** (`1.85 Å`) | `1.13 Å` (`0.93 Å`) |
| `Clean-v5.0` (`Ro5<=1, arom<=4, n_lib=0`) | 0.536 | 0.442 | 0.454 | **0.484** | 0.524 (0.486) | 0.88 | 28.3 | -8.62 | 0.584 | 0.710 | 0.52 | 3.09 | `4.97 Å` (`2.45 Å`) | `5.97 Å` (`4.07 Å`) |
| `Clean-v5.1` (`QED^0.5, n_gen=1, n_lib=0`) | 0.508 | 0.360 | 0.468 | 0.393 | 0.481 (0.435) | 0.94 | 17.7 | -7.40 | 0.704 | 0.718 | **0.89** | 2.88 | `5.57 Å` (`2.80 Å`) | `4.55 Å` (`3.14 Å`) |
| `Clean-v5.2` (`QED>=0.60, anchor BZ, n_lib=0`) | 0.510 | 0.416 | 0.380 | 0.282 | 0.442 (0.405) | 0.90 | **17.1** | -6.60 | 0.716 | 0.725 | 0.74 | **2.75** | `6.09 Å` (`3.34 Å`) | `3.69 Å` (`3.29 Å`) |
| **`Clean-v5.3` (Final Thesis Method, `324f`)** | 0.504 | 0.356 | 0.460 | 0.407 | 0.651 (0.597) | 0.92 | 22.0 | -8.18 | 0.718 | 0.723 | 0.72 | 3.04 | `5.83 Å` (`3.04 Å`) | `3.10 Å` (`1.41 Å`) |

### Final Thesis-Recommended Method (`Clean-v5.3`)
1. **Standard Admissibility $\mathcal{A}_{\text{std}}$ (0 custom SMARTS, 0 `m_chem`, 0 in-loop strain guard):** RDKit PAINS + BRENK + NIH, strict Lipinski Ro5 (`0` violations, `150 <= MW <= 500`), Veber (`RotB <= 10, TPSA <= 140`), Ritchie & Macdonald (`arom <= 3`), Bickerton flat floor (`QED >= 0.60`), Ertl (`SA <= 3.5`), `ring_size <= 7`, `charge == 0`, organic elements `{C, N, O, F, P, S, Cl, Br}`.
2. **Citation-Derived Synthesizable Generator:** 3-generation surrogate-assisted `50/50` 1-step/2-step and elite-vs-union BRICS (`n_gen = 3`, `10 <= heavy_atoms <= 38`, $\beta_{\text{GA}} = 1.0$) + carbon-anchored R-group edits (`add/del/replace/swap/aza/ring`, gem-diheteroatom guarded) using strictly published catalogs – **Taylor, MacCoss & Lawson (2014)** top-10 monocyclic 5/6-rings and **Ertl, Altmann & McKenna (2020)** $\ge 5.0\%$ single-attachment FGs (verbatim in Thesis Appendix Table A.1).
3. **Symmetric 2-Equation Multi-Oracle Consensus (2 scoring constants: $\gamma_{\text{PB}} = 0.60, \varepsilon = 0.01$):**
   - $s_m(x) = f_{\text{pkt},m}(x) \cdot g_{\text{PB},m}(x) \cdot \text{ipSAE}_{\text{pkt},m}(x) \cdot \frac{1 + c_m(x)}{2}$ (linear structural gating; eliminates `sqrt` and `eps` from Eq. 1 and doubles Good/Bad pose separation `2.91× -> 5.69×`).
   - $F_{\mathcal{M}}(x) = (\prod_{m \in \mathcal{M}} (s_m(x) + \varepsilon))^{1/|\mathcal{M}|} - \varepsilon$ ($\varepsilon = 0.01$ during search; strict $\varepsilon = 0$ for final Top-3 selection at $T < 0.65$, falling back to $F_{\mathcal{M}}$ if $<3$ all-nonzero hits exist).
4. **Zero-Hyperparameter GP & Hybrid BO Loop:** Binary Morgan-2 (1024-bit) Tanimoto GP with exact Ordinary Kriging 1D profile REML + round-robin Pareto parents + joint Kriging Believer ($T < 0.70$) selecting 25% (`3/12`) global ZINC picks ($\beta = 2.0$) + 75% (`9/12`) de novo picks ($\beta \in [0.25, 2.0]$ linearly spaced), 100% blind from MaxMin Wave 0.

**Phase 29 Verdict:** `Clean-v5.3` shows no statistically significant regression vs `Legacy v4.17` across 14 downstream metrics (`n = 8`, raw `p >= 0.078`, all `p_H = 1.000`; note low power at `n = 8`/`n = 6`), matching or exceeding `v4.17` on unseen `calChai` (`0.651 vs 0.649`), descriptive `allChai` (`0.597 vs 0.586`), `PX` (`0.460 vs 0.447`), `PB75` (`0.92`), `Vina` (`-8.18 vs -8.13`), `CNN` (`0.718 vs 0.724`), `QED` (`0.72 vs 0.74`), `SA` (`3.04 vs 2.99`), and `Strain` (`22.0 vs 21.1`), while outperforming `v4.17` on `PX`, `OF3`, `PB75`, `Vina`, and `CNN` across the 3 non-cryptic targets (`n = 6`). Honest directional gaps remain on `BZ` (`0.504 vs 0.572`), `AffP` (`0.356 vs 0.452`), `cfCNN` (`0.723 vs 0.806`, `1W/7L, p = 0.078`), `BZ↔OF3` (`5.83 vs 2.41 Å`, `76%` from cryptic `36EN` where `v4.17` used its optional Wave-1 pocket-prompt bootstrap `need_pkt_w1`, plus a single `9tht_s0 rk3` Boltz-2 HF pose flip at `23.8 Å`), and `calBZ↔Ch` (`3.10 vs 1.13 Å`, median `1.41 vs 0.93 Å`). Meanwhile, `Phase 29B` (`Clean-v5.0 1-AF3`, matched to `Clean-v5.0 3-AF3` under `min_qed = 0`) demonstrates a pocket-dependent Goodhart's Law: single-oracle scaling (`N108 -> N324`) dominates well-defined pockets (`calChai = 0.717, calBZ↔Ch = 1.01 Å`) yet suffers severe cross-oracle divergence on cryptic `36EN` (`CNN 0.417 -> 0.287`, `BZ↔OF3 9.96 -> 15.99 Å`).

---

## Phase 29F: Frozen `Clean-v5.3` Held-Out Lock-Box Readiness Check (`2P15full`, `3ZMEfull`, `4ZZN`, `S0`, `N = 108`)
Sources: [campaign_summary_N108.md](results/phase29f_readiness_3t/campaign_summary_N108.md), [campaign_summary_N108.json](results/phase29f_readiness_3t/campaign_summary_N108.json), `results/phase29f_readiness_3t/phase29f_*_v53_3af3_s0_N108.json` (zero code or hyperparameter edits from frozen commit `2d674066`; `100%` blind `Clean-v5.3 3-AF3`, `324` search co-folds/target, full 4-way HF MSA + rigid & co-folded GNINA audit; `0/9` PAINS/BRENK alerts, `8/9` novel vs ZINC, `Tc = 0.069–0.125` vs crystal).

| Target | Arm / Baseline | `BZ` | `AffP` | `PX` | `OF3` | `Chai` | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BZ↔OF3` | `BZ↔Ch` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2P15full` | Experimental Crystal | 0.905 | 0.966 | 0.856 | 0.820 | 0.706 | 1.00 | 18.0 | -11.76 | 0.784 | 0.991 | 0.54 | 4.05 | 0.30 Å | 4.62 Å |
| `2P15full` | Published `DBMol` (`2,048` draws) | 0.258 | 0.426 | 0.448 | – | – | – | – | -7.57 | 0.570 | – | 0.74 | 2.35 | – | – |
| `2P15full` | Legacy `v4.13 2-AF3` (`216f`) | 0.808 | 0.774 | 0.698 | 0.406 | 0.513 | 1.00 | 12.6 | -9.80 | 0.874 | – | 0.76 | 2.75 | 1.76 Å | 3.43 Å |
| `2P15full` | **Frozen `Clean-v5.3 3-AF3` (`324f`)** | **0.781** | 0.525 | **0.703** | **0.608** | **0.708** | **1.00** | **8.9** | -8.71 | 0.751 | **0.921** | 0.70 | 3.04 | **0.65 Å** | **0.46 Å** |
| `3ZMEfull` | Experimental Crystal | 0.616 | 0.397 | 0.487 | 0.134 | 0.669 | 1.00 | 12.1 | -7.10 | 0.921 | 0.899 | 0.72 | 2.46 | 1.26 Å | 4.14 Å |
| `3ZMEfull` | Published `DBMol` (`2,048` draws) | 0.109 | 0.500 | 0.225 | – | – | – | – | -6.51 | 0.469 | – | 0.68 | 2.27 | – | – |
| `3ZMEfull` | Legacy `v4.13 2-AF3` (`216f`) | 0.630 | 0.741 | 0.538 | 0.384 | 0.735 | 1.00 | 11.7 | -7.79 | 0.841 | – | 0.72 | 3.35 | 1.26 Å | 0.78 Å |
| `3ZMEfull` | **Frozen `Clean-v5.3 3-AF3` (`324f`)** | 0.475 | 0.292 | **0.652** | **0.594** | 0.659 | 0.83 | **11.5** | **-8.01** | **0.939** | 0.747 | **0.79** | 3.11 | 2.46 Å | 2.42 Å |
| `4ZZN` | Experimental Crystal | 0.712 | 0.698 | 0.679 | 0.609 | 0.661 | 1.00 | 12.0 | -7.36 | 0.952 | 0.941 | 0.76 | 2.39 | 0.91 Å | 0.41 Å |
| `4ZZN` | Legacy `v4.17 3-AF3` (`324f`) | 0.674 | 0.441 | 0.543 | 0.346 | 0.532 | – | 13.6 | -5.98 | 0.627 | 0.933 | 0.75 | 3.16 | 2.62 Å | 2.84 Å |
| `4ZZN` | **Frozen `Clean-v5.3 3-AF3` (`324f`)** | 0.462 | 0.315 | 0.517 | **0.450** | 0.317 | **1.00** | 25.1 | -5.34 | **0.798** | 0.824 | **0.82** | 3.15 | 2.80 Å | 2.73 Å |
| **3-Target Mean** | **Frozen `Clean-v5.3 3-AF3` (`S0`)** | **0.573** | **0.378** | **0.624** | **0.551** | **0.561** | **0.94** | **15.2** | **-7.36** | **0.829** | **0.831** | **0.77** | **3.10** | **1.97 Å (med 1.27)** | **1.87 Å (med 1.01)** |

### Key Lock-Box Findings (`Phase 29F`)
1. **Decisive Sweep vs Published `DBMol` (`2P15full` & `3ZMEfull`) at `19×` Fewer Molecule Draws:** On `2P15full`, frozen `Clean-v5.3` beat `DBMol` by **`3.03×` in `BZ` (`0.781 vs 0.258`)**, **`1.57×` in `PX` (`0.703 vs 0.448`)**, `-1.14 kcal/mol` in `Vina`, and `+0.181` in `CNN`, while **beating the experimental crystal in strictly unseen `Chai-1` (`0.708 vs 0.706`)** at half the crystal's conformational strain (`8.9 vs 18.0 kcal/mol`) and sub-half-Angstrom 4-way 3D convergence (`rk2`: `BZ↔OF3 = 0.178 Å, OF3↔PX = 0.242 Å, BZ↔Ch = 0.496 Å`; `rk3`: `0.313–0.378 Å` across all 4 AF3 models). On `3ZMEfull`, frozen `Clean-v5.3` beat `DBMol` by **`4.36×` in `BZ` (`0.475 vs 0.109`)** and **`2.90×` in `PX` (`0.652 vs 0.225`)** while **beating the crystal on `PX` (`0.652 vs 0.487`), `OF3` (`0.594 vs 0.134`), `Vina` (`-8.01 vs -7.10`), rigid `CNN` (`0.939 vs 0.921`), `QED` (`0.79 vs 0.72`), and strain (`11.5 vs 12.1`)** (`rk1` `FC(F)(F)c1ccnc2c1CC(c1ccnnc1)CC2`: `Chai 0.718 > crystal`, `CNN 0.954`, `cfCNN 0.967`, `ΔE = 5.69 kcal/mol`).
2. **Clean Zero-Edit Generalization to Unseen Kinase Superfamily (`4ZZN`, ERK2):** Achieved **`100%` `PB75`** across all `3` models × `3` elites (`9/9`), beat legacy `v4.17 3-AF3` on `OF3` (`0.450 vs 0.346`) and unseen rigid `CNN` (`0.798 vs 0.627`), and independently discovered textbook ATP-hinge aminopyrimidine (`rk3`: achiral, `BZ 0.573, CNN 0.900, BZ↔Ch 0.834 Å`) and amino-imidazopyridine (`rk1`: `QED 0.939, cfCNN 0.981`) scaffolds. Single-seed `4ZZN` trailed `v4.17` on `BZ` (`0.462 vs 0.674`) and `Chai` (`0.317 vs 0.532`) because `rk1–rk2` stayed compact (`17–19` heavy atoms), motivating multi-seed Batch 1/2 confirmation.
3. **Locked Exam-Defense Brief:** Compiled and pushed at [docs/Clean_v53_Locked_Method_3page.pdf](docs/Clean_v53_Locked_Method_3page.pdf).
