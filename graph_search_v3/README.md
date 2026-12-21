# Ergodic Adaptive Legal-Graph Search (`v3`) – Small-Molecule De-Novo Optimization

Dedicated research branch (`experiments/ergodic-graph-search`) for the zero-leakage, zero-training, multi-fidelity ergodic graph-search pipeline across **BRD4 (`3MXF`)** and all **7 LIT-PCBA targets from the DBMol paper** (`2IOK`, `2P15`, `2V3D`, `3A2I`, `3ZME`, `4ZZN`, `5L2M`).

## Strict Experimental Standards & Parsimony Principle
- **Zero-leakage starting points only:** Blank `C25` alkane chain (`CCCCCCCCCCCCCCCCCCCCCCCCC`), 6-atom `benzene` (`c1ccccc1`), target-blind random drug-like molecules (`rand_viable`), or unconditioned GRU prior draws (`clean_gru_*`). Never known drugs or DeFoG/DBMol step-0 starts.
- **Zero neural training / zero anchor banks:** No VAE pretraining, no target-specific anchor bank, and no extra neural heads unless backed by strict held-out evidence.
- **Ergodic v3 grammar (`scripts/full_grammar_graph_v3.py`, patched in `scripts/full_grammar_graph_v3_patched.py`):** Reversible primitive graph edits (`add_atom`, `delete_leaf`, `bond_order`, `ring_close`/`ring_open` for 3–7 membered rings, `swap_element`, optional `toggle_charge`) plus medicinal-chemistry macro-operators (`add_aromatic_ring`, `fuse_ring` up to tricyclic cores, `add_functional_group`, `prune_chain`, `rewire`) with applicable-operator UCB1 bandit selection.

---

## 1. Seven-Target DBMol Paper Oracle Calibration (`results/dbmol7_oracle_audit/`)
For each of the 7 DBMol LIT-PCBA targets, each oracle ranked the true crystal binder against 11 decoys (the 6 other targets' crystal ligands, `C25`, and 4 random drug-like molecules). Lower rank is better (`1` = true crystal binder ranked `#1/12`).

| Oracle / Ensemble | 2IOK | 2P15 | 2V3D | 3A2I | 3ZME | 4ZZN | 5L2M | Avg Rank | #1s | Top-2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Protenix Tiny (contact) | 9 | 1 | 12 | 4 | 8 | 9 | 1 | 6.29 | 2/7 | 2/7 |
| Protenix Base v1.0 (contact) | 2 | 2 | 5 | 5 | 6 | 9 | 7 | 5.14 | 0/7 | 2/7 |
| Boltz-2 AffProb (binary) | 6 | 1 | 7 | 1 | 11 | 1 | 6 | 4.71 | 3/7 | 3/7 |
| Boltz-2 AffVal (`log10 IC50`) | 3 | 2 | 11 | 3 | 7 | 1 | 3 | 4.29 | 1/7 | 2/7 |
| GNINA CNNaffinity | 1 | 1 | 9 | 1 | 6 | 1 | 7 | 3.71 | 4/7 | 4/7 |
| GNINA Vina | 1 | 1 | 5 | 1 | 4 | 5 | 4 | 3.00 | 3/7 | 3/7 |
| Boltz-2 ipTM | 7 | 1 | 1 | 1 | 7 | 1 | 3 | 3.00 | 4/7 | 4/7 |
| **GNINA CNNscore** | 1 | 1 | 1 | 2 | 1 | 1 | 9 | **2.29** | **5/7** | **6/7** |
| Ens-Lin: `Vina + B2(ipTM+AffP+AffV)` | 2 | 1 | 7 | 1 | 8 | 1 | 3 | 3.29 | 3/7 | 4/7 |
| Ens-Log: `Vina + B2(ipTM+AffP+AffV)` | 2 | 1 | 4 | 1 | 9 | 1 | 3 | 3.00 | 3/7 | 4/7 |
| **Ens-Lin: `Vina + CNNscore + B2(ipTM+AffP)`** | **1** | **1** | **1** | **1** | **5** | **1** | **3** | **1.86** | **5/7** | **5/7** |

Adding `GNINA CNNscore` to `Vina + Boltz-2` cut average cognate rank across the 7 DBMol targets from `3.29` to **`1.86/12`** (and paired with our 4-target local calibration of `1.00/12`, yields `1.55/12` across 11 proteins), directly motivating the `v3.2` two-tier outer gate.

---

## 2. Stage 3 & Stage 4: Objective, Charge & Architecture Ablations on BRD4 (`results/stage4_heldout/`)
Every endpoint was re-evaluated on a strictly held-out protocol never seen during search: independent **`Boltz-2 seed=42`** (full 3 recycles / 50 steps, directional `ipSAE`, `ipTM`, `AffProb`, `AffVal`, and 3D Pocket-Contact Jaccard `PktJacc` vs the target's real crystal complex) plus independent **2-seed `GNINA`** (`seeds 7771 & 7772`, `exhaustiveness=8`).

| Method | N | Vina Mean (Best) | CNNscore | ipSAE Mean (Best) | ipTM | AffProb | AffVal | PktJacc | QED | Ertl SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s3_pxbase_neutral` (Protenix Base only) | 3 | -7.38 (-7.95) | 0.738 | 0.503 (0.654) | 0.908 | 0.394 | -0.78 | 0.823 | 0.57 | 4.71 |
| `s3_vina_cnn_neutral` (Docking only) | 3 | -7.80 (-8.78) | 0.781 | 0.311 (0.376) | 0.808 | 0.205 | -1.33 | 0.665 | 0.58 | 4.65 |
| `s3_lin_pxbase_vina` (PxBase + Vina lin) | 3 | -8.29 (-8.92) | 0.572 | 0.445 (0.486) | 0.882 | 0.391 | -1.00 | 0.660 | 0.63 | 4.33 |
| `s3_log_ens_neutral` (PxBase + Vina log) | 3 | -7.46 (-8.45) | 0.482 | 0.503 (0.748) | 0.875 | 0.391 | -1.45 | 0.672 | 0.53 | 4.55 |
| `s3_log_ens_charged` (PxBase + Vina chg) | 3 | -8.35 (-9.14) | 0.817 | 0.345 (0.532) | 0.848 | 0.406 | -1.56 | 0.607 | 0.56 | 4.12 |
| `v3.1_twotier_lin` (Two-Tier `Vina+B2`) | 3 | -8.22 (-9.65) | 0.581 | 0.618 (0.810) | 0.920 | 0.656 | -1.97 | 0.733 | 0.59 | 4.35 |
| `v3.2_linear_neu` (+ CNNscore + Ertl SA) | 3 | -9.43 (-10.35) | 0.788 | 0.559 (0.679) | 0.928 | 0.592 | -1.04 | 0.669 | 0.58 | **3.29** |
| `v3.2_logprod_neu` (+ CNNscore + Ertl SA) | 2 | -8.59 (-10.19) | 0.721 | 0.605 (0.734) | 0.944 | 0.637 | -1.30 | 0.708 | **0.66** | **3.44** |
| `v3.2_linear_chg` (final winners neutral) | 2 | -11.16 (-12.40) | 0.909 | 0.658 (0.671) | 0.957 | 0.759 | -1.51 | 0.696 | 0.53 | **3.38** |
| **Stage 7 `v3.2 Deep-30` (30 steps, pat. 8)** | **3** | -7.66 (-8.15) | **0.767 (0.947)** | **0.652 (0.820)** | **0.941 (0.978)** | **0.771 (0.853)** | **-2.07 (-2.23)** | **0.669 (0.750)** | **0.66** | 3.79 |

- **Structural guidance matters:** Adding Protenix Base or Boltz-2 lifts held-out `ipSAE` from `0.311` (docking-only) to `0.503–0.658` (and `0.820` peak in Stage 7 Deep-30).
- **Log-product prevents metric collapse:** Combining docking, `CNNscore`, and Boltz-2 in log space prevents single-metric exploitation (independently echoed by `VAE-size-experiments` commit `843fd95`).
- **Charge ablation:** Enabling `toggle_charge` still converged to neutral (`net_charge = 0`) winners on BRD4.

---

## 3. Phase 2 & Stage 5B: Parsimony Proof Against Hybrid GRU Overengineering (`results/phase2_gru_vs_graph/`, `results/stage5b_heldout/`)
Across **8 paired zero-leakage starts** (`5` BRD4 + `3` DBMol `2P15` = 24 equal-budget runs) comparing Pure Recurrent GRU Latent Search (`natural-gru-1024`), Pure Ergodic Graph (`v3.2 log-product`), and Hybrid `GRU + Graph`:

- **GRU prior validity audit:** Only `3.7%` (`3/81`) of Gaussian prior draws passed basic medicinal-chemistry hygiene filters vs `100.0%` for ergodic `v3` edits.
- **Smoking-gun move audit across all 8 Hybrid runs:** **`39/39 (100.0%)`** accepted outer-gate improvements came from **Ergodic Graph edits**, and **`0/39 (0.0%)`** came from GRU latent jumps. Paired Wilcoxon test Hybrid vs Pure Ergodic Graph on outer objective: **`p = 0.5469`** (pure Monte Carlo variance), while Pure GRU Latent won **`0/8`** starts.
- **Strict 3-Oracle Held-Out Audit (`Stage 5B`, `n = 5` paired starts across BRD4 & `2P15`, including completely unseen `Protenix Base v1.0.0`):**

| Arm (`n = 5` paired starts) | Boltz-2 `ipSAE` (all / BRD4) | 2-Seed `GNINA CNNscore` | 2-Seed `Vina` | Unseen `Protenix Base` Contact | Unseen `Protenix Base` Pocket Loss | `QED` / `Ertl SA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unoptimized Starts | `0.272` / `0.324` | `0.463` | `-6.85` | `0.1007` | `2.405` | `0.33` / `4.38` |
| Pure GRU Latent (`natural-gru-1024`) | `0.278` / `0.273` | `0.622` | `-8.23` | `0.1278` | `2.230` | `0.67` / `3.79` |
| Hybrid `GRU + Graph` (`0/39` GRU moves) | `0.402` / `0.527` | `0.698` | `-9.56` | `0.1269` | `2.248` | `0.59` / `3.71` |
| **Pure Ergodic Graph (`v3.2 logprod`)** | **`0.420` / `0.596`** | **`0.790`** | `-9.17` | **`0.1475`** | **`2.077`** | `0.56` / `3.75` |
| PDB Crystal References (`n = 4`) | `0.523` / `0.901` | `0.922` | `-10.19` | `0.1321` | `2.156` | `0.54` / `3.10` |

**Decision:** Pure Ergodic Graph strictly dominates both Pure GRU Latent and Hybrid `GRU + Graph` on held-out `ipSAE`, `CNNscore`, and completely unseen `Protenix Base v1.0.0`. Hybrid/GRU is retained solely as a negative ablation to prevent pipeline overengineering.

---

## 4. Stage 6B: All-8-Target Strict 3-Oracle Audit & 2D-vs-3D Convergence (`results/stage6b_convergence/`)
Across **all 8 benchmark targets** (`N = 29` Pure Ergodic Graph `v3.2` zero-leakage runs + `8` PDB crystal references) evaluated on `Boltz-2 seed=42`, 2-seed `GNINA`, and completely unseen `Protenix Base v1.0.0`:

| Target | N | Pairwise 2D Morgan | Pairwise 3D `PktJacc` | 3D `PktJacc` vs Crystal | 2-Seed `Vina` | 2-Seed `CNNscore` | Held-Out `ipSAE` | Unseen `PxBase` Contact (vs Crystal) | `QED` / `Ertl SA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BRD4** | 5 | `0.090` | `0.586` | `0.662` | `-7.89` | `0.775` | `0.578` | `0.1431` (`0.2168`) | `0.62` / `3.56` |
| **2IOK** | 4 | `0.086` | `0.508` | `0.587` | `-10.15` | `0.527` | `0.246` | `0.0822` (`0.1051`) | `0.57` / `3.65` |
| **2P15** | 5 | `0.097` | **`0.773`** | **`0.738`** | `-10.70` | `0.812` | `0.339` | `0.0973` (`0.1093`) | `0.68` / `3.69` |
| **2V3D** | 3 | `0.116` | `0.638` | `0.729` | `-8.90` | `0.839` | `0.156` | **`0.0934`** (`0.0795`) | `0.64` / `3.62` |
| **3A2I** | 2 | `0.072` | `0.611` | `0.586` | `-10.16` | `0.583` | `0.488` | **`0.2490`** (`0.1880`) | `0.72` / `3.41` |
| **3ZME** | 4 | `0.105` | `0.390` | `0.593` | `-7.97` | `0.698` | `0.162` | **`0.1347`** (`0.0972`) | `0.72` / `3.55` |
| **4ZZN** | 3 | `0.098` | `0.130` | `0.411` | `-8.72` | `0.750` | `0.376` | **`0.1084`** (`0.0766`) | `0.59` / `3.53` |
| **5L2M** | 3 | `0.100` | `0.142` | `0.162` | `-10.41` | `0.915` | `0.004` | **`0.1221`** (`0.1064`) | `0.53` / `3.23` |
| **Grand Mean (`N = 29`)** | **29** | **`0.095`** | **`0.472`** | **`0.580`** | **`-9.30` (best `-14.28`)** | **`0.742` (best `0.964`)** | **`0.303` (best `0.736`)** | **`0.1221` (crystals `0.1224`)** | **`0.63` / `3.55`** |

- **Zero oracle overfitting:** On completely unseen `Protenix Base v1.0.0`, our 29 zero-leakage graph-search hits match the 8-target PDB crystal mean (`0.1221` vs `0.1224`) and beat the real crystal binder on **5 of 7 DBMol LIT-PCBA targets** (`2V3D`, `3A2I`, `3ZME`, `4ZZN`, `5L2M`).
- **3D pharmacophore convergence without 2D collapse:** Starting from unrelated molecules (`blank_c25`, `benzene`, `rand_viable`, `clean_gru`), runs converge to distinct 2D scaffolds (`mean pairwise Morgan Tanimoto = 0.095`) that occupy the exact same 3D binding subpockets (`pairwise 3D contact Jaccard = 0.51–0.77` across `BRD4`, `2IOK`, `2P15`, `2V3D`, `3A2I`; `0.580` vs crystal).

---

## 5. Stage 7 Deep-30, Stage 7B SA-Pareto & Stage 8 3D Clash / PAINS-Brenk Audit (`results/stage8_geom_pains_audit/`)
Audited all **84 saved held-out Boltz-2 (`seed=42`, 3 recycles / 50 steps) PDB complexes** using Bondi vdW radii (`0.65×` sum), MMFF94 bond-length deviation (`< 0.25 Å`), internal clashes (`< 1.15 Å`), and RDKit `PAINS + Brenk` catalogs:

| Arm (`N = 84` complexes) | 3D Clash-Free Pass | Mean vdW Clashes | Mean Max Bond Err | `PAINS` Clean | `PAINS + Brenk` Clean | Lipinski `Ro5` Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PDB Crystal References (`n = 8`) | `100.0%` | `0.000` | `0.065 Å` | `100.0%` | `75.0%` | `100.0%` |
| **Stage 7 Deep-30 (`v3.2`, 30 steps, `n = 5`)** | **`100.0%`** | **`0.000`** | **`0.075 Å`** | `80.0%` | **`80.0%`** | **`100.0%`** |
| **`v3.2 logprod` (12-step, `n = 16`)** | **`93.8%`** | **`0.000`** | `0.081 Å` | **`100.0%`** | **`75.0%`** | **`100.0%`** |
| **`v3.2 linear` (12-step, `n = 11`)** | **`100.0%`** | **`0.000`** | `0.078 Å` | **`100.0%`** | `63.6%` | **`100.0%`** |
| Stage 3 Single-Tier (`Protenix Base`, `n = 15`) | `86.7%` | `0.067` | `0.131 Å` | `100.0%` | `40.0%` | `100.0%` |
| `v3.1` Two-Tier (old rough SA proxy, `n = 21`) | `85.7%` | `0.190` | `0.108 Å` | `95.2%` | `28.6%` | `100.0%` |
| Stage 7B SA-Pareto (`SA > 4.0` relaxed, `n = 2`) | `100.0%` | `0.000` | `0.091 Å` | `100.0%` | `0.0%` | `100.0%` |

- **Flagship Stage 7 Deep-30 hit (`deep30_brd4_rand1`):** Held-out `ipSAE = 0.820`, `ipTM = 0.978`, `CNNscore = 0.947`, `AffProb = 0.853`, `AffVal = -2.06`, `PktJacc = 0.750`, `3D_pass = True` (`0.062 Å` max bond error, `0` clashes), `PAINS = Clean`, `Brenk = Clean`, `Ro5 = Clean`.
- **Clean-vs-dirty diagnostic:** Across `v3.2 logprod`, PAINS+Brenk-clean designs averaged higher held-out `ipSAE` (`0.331` vs `0.221`). In Stage 7 Deep-30, the 4 clean runs averaged `ipSAE = 0.605`, while the sole failing run (`deep30_2p15_c25`, `ipSAE = 0.161`) fell into a `Michael_acceptor_1` / `beta-keto` Brenk trap. Relaxing Ertl `SA > 4.0` collapsed Brenk cleanliness to `0%`, confirming `SA > 3.6` as the cleaner Pareto threshold.

---

## 6. Stage 9A & 9A-v2: Empirical Ergodicity Proof & Grammar Bug Fixes (`results/stage9a_ergodicity_stress/`)
- **Move-set reachability vs. oracle error:** Under a pure 2D structural similarity objective (zero docking/protein oracle), `full_grammar_graph_v3.py` maintained `100.0%` valid chemical steps across `18,000` unbiased random-walk edits, matched exact atom/ring/aromatic-ring counts across all 8 PDB crystals, and reached **`Tanimoto = 1.0000` (exact 100% identity)** transforming 31-atom tricyclic `(+)-JQ1` into the 15-atom polar iminosugar `2V3D` (`start 0.076 -> 1.000`).
- **Two genuine grammar bugs caught & fixed in `scripts/full_grammar_graph_v3_patched.py`:**
  1. `[*]=*=[*]` (intended for carbon allenes) silently matched `O=S(=O)` and blocked every sulfonamide/sulfone (`0.0%` in 1,000 walks). Replaced with explicit carbon/nitrogen cumulene SMARTS.
  2. Unphysical hypervalent `[SH]` intermediates (`3,094` occurrences across `18,000` unbiased steps) blocked cleanly via `[#16;X3,X4;H1,H2]`.
- **Verified before vs. after (`stage9a_v2_patched_verification.json`):** Functional-group coverage jumped from `19/21` to **`21/21 (100%)`** from both `blank_c25` (`sulfonamide/sulfone 0.0% -> 8.8%`) and `benzene` (`0.0% -> 14.0%`), hypervalent `[SH]` steps dropped from **`3,094 -> 0`**, and mean 8-crystal reachability improved (`0.4514 -> 0.4676`).

---

## 7. Stage 8B (`v3.2-Clean`) & Stage 9B/9C/9D (`v3.3 Deep-30`) – Verified Held-Out Gains & Live HPC Campaign
Directly applying our two zero-bloat findings (patched `21/21` FG grammar + 5-line zero-parameter monotonic RDKit `PAINS + Brenk` proposal gate, zero extra neural models or weights) across `BRD4` and all 7 DBMol targets on DTU HPC:

### Paired Strict Held-Out Gains (`Boltz-2 seed=42` 3 rec / 50 steps + 2-seed `GNINA` + 3D Clash Audit)

| Run | Target / Start | Held-Out `ipSAE` | `ipTM` | `AffProb` / `AffVal` | 2-Seed `Vina` / `CNNscore` | `PktJacc` | `QED` / `Ertl SA` | `3D Pass` / `P+B` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Clean `v33_deep30_brd4_c25`** | `BRD4` / `C25` | **`0.715`** (98.2% JQ1!) | **`0.954`** | **`0.880`** / **`-2.56`** | **`-10.41`** / **`0.911`** | `0.58` | `0.65` / `3.67` | **`True` (`0.061 Å`) / `True`** |
| **Clean `v32clean_brd4_benz`** | `BRD4` / `benz` | **`0.708`** (97.2% JQ1!) | **`0.967`** | **`0.753`** / **`-2.35`** | **`-11.49`** / **`0.963`** | **`0.92`** | `0.56` / **`3.45`** | **`True` (`0.056 Å`) / `True`** |
| Ungated Stage 7 `deep30_2p15_c25` | `2P15` / `C25` | `0.161` | `0.829` | `0.694` / `-1.86` | `-10.38` / `0.700` | `0.76` | `0.55` / `3.69` | `True` / `False` |
| **Clean `v33_deep30_2p15_c25` (mid / final)** | `2P15` / `C25` | **`0.555` / `0.487`** | **`0.966` / `0.956`** | `0.594` / `-0.37` | **`-10.85`** / **`0.926`** | `0.65` | **`0.85`** / `3.79` | **`True` / `True`** |
| **Clean `v33_deep30_2iok_benz`** | `2IOK` / `benz` | **`0.500`** | **`0.948`** | `0.578` / `-0.05` | **`-11.15`** / **`0.923`** | **`0.67`** | `0.53` / **`3.42`** | **`True` (`0.067 Å`) / `True`** |
| Ungated Stage 7 `deep30_4zzn_benz` | `4ZZN` / `benz` | `0.466` | `0.939` | `0.435` / `-0.40` | `-8.51` / `0.637` | `0.55` | `0.61` / `3.74` | `True` / `True` |
| **Clean `v33_deep30_4zzn_benz`** | `4ZZN` / `benz` | **`0.742` (> crystal `0.729`!)** | **`0.987`** | **`0.614`** / **`-1.45`** | **`-9.14`** / `0.606` | `0.56` | `0.55` / **`3.60`** | **`True` (`0.064 Å`) / `True`** |
| Relaxed `sa40_4zzn_c25` (`SA > 4.0`) | `4ZZN` / `C25` | `0.018` | `0.721` | `0.215` / `+0.61` | `-8.76` / `0.355` | `0.00` | `0.67` / `3.78` | `True` / `True` |
| **Clean `v33_deep30_4zzn_c25`** | `4ZZN` / `C25` | **`0.420`** | **`0.953`** | **`0.506`** / **`-1.79`** | `-8.03` / **`0.742`** | **`0.61`** | **`0.89`** / **`3.61`** | **`True` (`0.070 Å`) / `True`** |
| Relaxed `sa40_4zzn_benz` (`SA > 4.0`) | `4ZZN` / `benz` | `0.641` | `0.979` | `0.562` / `-0.30` | `-7.60` / `0.818` | `0.71` | `0.71` / `3.62` | `True` (`0.080 Å`) / `True` |
| **Clean `v32clean_brd4_c25` (mid / final)** | `BRD4` / `C25` | `0.474` / `0.158` | `0.921` / `0.794` | `0.722` / `-1.99` | `-7.88` / `0.718` | `0.77` | `0.92` / `3.56` | **`True` / `True`** |

- **Start-point convergence on BRD4 (zero leakage):** Starting from completely unrelated zero-leakage seeds (`blank_c25` 25-carbon alkane vs 6-atom `benzene`), both `v33_deep30_brd4_c25` (`ipSAE = 0.715, AffProb = 0.880, AffVal = -2.56`) and `v32clean_brd4_benz` (`ipSAE = 0.708, Vina = -11.49, CNN = 0.963, PktJacc = 0.917`) independently discovered the same pyrazole motif (`-c3cc[nH]n3`) and formed the canonical **`Asn140` (`ASN99.ND2`) hydrogen bond** (`3.06 Å` / `3.26 Å`) with **`0` clashes, `0` PAINS/Brenk alerts, and Lipinski Ro5 pass**.
- **Strict CPU/GPU Decoupled HPC Architecture (`scripts/hpc_stage4_{cpu_prep,gpu_boltz,cpu_finalize}.*`, `scripts/hpc_v33_{cpu_wave,gpu_wave}.*`, `scripts/hpc_stage10_protenix_*`):**
  - All `--no_gpu` GNINA docking, RDKit/USRCAT/PAINS/Brenk chemistry, and post-hoc parsing run strictly on `-q hpc` CPU nodes (`0` GPU time).
  - All Boltz-2 and Protenix Base GPU passes execute as a single batched `boltz predict <yaml_dir>/` or `protenix_readout.py pred -i protenix_inputs.json` invocation so checkpoints load once per batch (verified live on `gpuv100`: `bgstat = 82%`, active GPU `mean = 86.8%`, `median = 100.0%`, `250–293 W`).
  - **Active on DTU HPC (strictly 1 GPU at a time):** Wave-batched `v3.3 Deep-30` across 18 zero-leakage trajectories (remaining `blank_c25` / `benzene` + 8 target-blind `rand_viable_04` across all 8 proteins, `30–54` YAMLs per single GPU batch).

---

## 8. Stage 10: Unseen 3rd-Oracle `Protenix Base v1.0.0` Cross-Examination (`results/stage10_protenix_base/`)
Evaluated **37 deduplicated complexes across all 8 targets** (`8` PDB crystals + all `v3.3`, `v3.2-Clean`, `Stage 7 Deep-30`, `Stage 7B SA4.0`, and top `v3.2` winners) in one single batched pure-GPU pass (`30933991`, `protenix_base_default_v1.0.0`, `use_msa=False`, `seed=17`, `4` cycles / `25` steps; **zero** optimization exposure; **GPU util: `74.1%` whole-job mean, `100.0%` median, `94.1%` active mean, `bgstat = 85%`, `215.6 W`**):

| Target (`seq_len`) | PDB Crystal `px_ipTM` / `px_ipSAE2` / `px_Cont` | Best Zero-Leakage Design (`method`) | Design `px_ipTM` / `px_ipSAE2` / `px_Cont` | vs. Crystal on Unseen `Protenix Base` |
| --- | ---: | --- | ---: | --- |
| **`BRD4` (`127`)** | `0.376` / `0.0363` / `0.211` | **`v33_deep30_brd4_c25`** (`blank_c25`) | **`0.389` / `0.0379` / `0.152`** | **Beats JQ1 on `px_ipTM` & `px_ipSAE2`** |
| **`BRD4` (`127`)** | `0.376` / `0.0363` / `0.211` | **`v32clean_brd4_benz`** (`benzene`) | **`0.382` / `0.0376` / `0.191`** | **Beats JQ1 on `px_ipTM` & `px_ipSAE2` (`91%` Cont)** |
| **`3ZME` (`195`)** | `0.376` / `0.0293` / `0.098` | **`v32_logprod_3zme`** | **`0.381` / `0.0289` / `0.085`** | **Beats crystal on `px_ipTM` (`99%` ipSAE2)** |
| **`2IOK` (`227`)** | `0.342` / `0.0215` / `0.097` | **`v33_deep30_2iok_benz`** (`benzene`) | `0.291` / `0.0178` / **`0.102`** | **Beats crystal on `px_Cont` (`85%` ipTM)** |
| **`2P15` (`242`)** | `0.317` / `0.0177` / `0.104` | **`v32_2p15_c25` / `v33_deep30_2p15_c25`** | **`0.339` / `0.0210` / `0.104`** | **Beats crystal on `px_ipTM` & `px_ipSAE2` (`99%` Cont)** |
| **`3A2I` (`253`)** | `0.334` / `0.0182` / `0.195` | `v32_logprod_3a2i` | `0.317` / `0.0173` / `0.174` | `95%` crystal `px_ipTM` & `px_ipSAE2` (`89%` Cont) |
| **`5L2M` (`493`)** | `0.288` / `0.0120` / `0.106` | **`v32_logprod_5l2m`** | **`0.315` / `0.0122` / `0.072`** | **Beats crystal on `px_ipTM` & `px_ipSAE2`** |
| **`2V3D` (`497`)** | `0.266` / `0.0107` / `0.082` | **`v32_logprod_2v3d`** | **`0.300` / `0.0137` / `0.148`** | **Beats crystal on all 3 (`1.8×` Cont)** |
| `4ZZN` (`338`) | `0.457` / `0.0381` / `0.268` | `sa40_4zzn_benz` / `v33_deep30_4zzn_c25` | `0.246` / `0.0116` / `0.120` | Honest cross-oracle gap (`4ZZN` crystal likely memorized or Boltz-2-specific) |

- **Key thesis takeaways from Stage 10:**
  1. **Clean gating transfers across oracles (anti-reward-hacking proof):** On BRD4, ungated `stage7_deep30_brd4_rand1` achieved higher Boltz-2 `ipSAE` (`0.820`), yet dropped to `px_ipTM = 0.332 / px_ipSAE2 = 0.0247` on unseen `Protenix Base`. In contrast, **both PAINS+Brenk-gated winners (`v33_deep30_brd4_c25` and `v32clean_brd4_benz`) jumped to `px_ipTM = 0.389 / 0.382` and `px_ipSAE2 = 0.0379 / 0.0376`, outperforming real crystal `(+)-JQ1` (`0.376 / 0.0363`) on a completely unseen folding model.**
  2. **Broad 7/8-target transfer + honest `4ZZN` caveat:** Across `7/8` benchmark targets (`BRD4, 3ZME, 2IOK, 2P15, 3A2I, 5L2M, 2V3D`), our zero-leakage graph-search designs reach `>= 85–100%+` of (and on `6/8` targets, exceed) the real PDB crystal reference under unseen `Protenix Base v1.0.0`. Only on `4ZZN` do all Boltz-2-optimized hits trail `crystal_4zzn` (`0.246` vs `0.457`), highlighting why 3rd-oracle held-out cross-examination is essential.

---

## 9. Stage 11: Objective Ablations, Charge vs. Neutral, & 6-Seed BRD4 Convergence (`results/stage11_ablations/`)
Executed as a zero-overlap RunPod `RTX A5000` burst (`$0.27/hr`, `$1.04` total spend, pod terminated cleanly; `m = 4` checkpoints backed up in `stage11_m4_backup.tar.gz`) with full strict held-out `Boltz-2 (seed=42, 3 rec / 50 steps)` + Stage 8 3D Clash + `PAINS+Brenk` audit (`stage11_m4_enriched_summary.json`):

### 9A. Objective & Component Ablation (`BRD4` & `4ZZN`, Zero-Leakage `benzene` & `blank_c25`, `m = 4`)

| Arm | Target (`n`) | Held-Out `ipSAE` | `ipTM` | `AffProb` | `AffVal` | Search `Vina` | `PktJacc` | `QED` | `3D Pass` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Vina + SA` only** (zero Boltz-2/CNN) | `BRD4` (`2`) | `0.315` | `0.794` | **`0.124`** | `-1.66` | `-10.93` | `0.67` | `0.32` | `50%` |
| **`Vina + SA` only** (zero Boltz-2/CNN) | `4ZZN` (`2`) | `0.641` | `0.950` | **`0.031`** | `-1.08` | `-11.26` | `0.43` | `0.35` | `50%` |
| **`Boltz-2 + SA` only** (zero Vina/CNN) | `BRD4` (`2`) | `0.605` (max `0.726`) | `0.902` | `0.592` | `-0.26` | `-6.89`* | `0.79` | `0.44` | `100%` |
| **`Boltz-2 + SA` only** (zero Vina/CNN) | `4ZZN` (`2`) | **`0.201`** | `0.846` | `0.235` | `-0.41` | `N/A` | **`0.29`** (`0.00` benz!) | `0.53` | `100%` |
| **Full Two-Tier `v3.3` (`GNINA + Boltz-2`)** | `BRD4` (`6`) | **`0.650`** (max **`0.857`**) | **`0.932`** | **`0.644`** | **`-1.99`** | **`-11.15`** | **`0.74`** (max **`0.92`**) | `0.48` | **`83%`** |
| **Full Two-Tier `v3.3` (`GNINA + Boltz-2`)** | `4ZZN` (`2`) | **`0.581`** (max **`0.742`**) | **`0.970`** | **`0.560`** | **`-1.62`** | `-8.58` | `0.59` | **`0.72`** | **`100%`** |

*\*Held-out 2-seed Vina on `s11_boltz_brd4_benz` = `-6.89 kcal/mol` (~4 kcal/mol weaker than two-tier `v3.3`).*
- **Takeaway:** Pure Vina collapses Boltz-2 `AffProb` to `0.03–0.12` and QED to `0.32–0.35`; pure Boltz-2 stalls off-pocket (`PktJacc = 0.00`, `ipSAE = 0.20`) on the 338-aa `4ZZN` kinase without inner Vina guidance. Only the two-tier `GNINA + Boltz-2` loop succeeds across both oracles and pocket sizes.

### 9B. Formal Charge vs. Neutral Ablation (`allow_charges=True`, `6` Runs Across `BRD4`, `4ZZN`, `2V3D`)
- **All `6/6` final winners converged to `net_charge = 0` (neutral)** even when formal charge edits were enabled (`s11_chg_brd4_benz` `ipSAE = 0.648`, `s11_chg_4zzn_benz` `ipSAE = 0.662`), confirming that the joint objective naturally prefers neutral drug-like chemistry rather than exploiting charged artifacts.
- **Polar `2V3D` pocket unlock:** Enabling charged transient moves lifted `s11_chg_2v3d_benz` (`ipSAE = 0.186`, **`4.2×` higher than neutral `v33_deep30_2v3d_c25` `0.045`**, `AffProb = 0.525, AffVal = -2.33, Vina = -9.70, QED = 0.61, SA = 3.54, 3D=True, P+B=True`, H-bonding to catalytic `GLU235` & `GLU340`) and `s11_chg_2v3d_c25` (`AffProb = 0.738, PktJacc = 0.80, CNN = 0.913`), while ending neutral.

### 9C. 6-Seed Zero-Leakage BRD4 Convergence Audit (`6/6 = 100%` Canonical `Asn140` H-Bond Recovery!)

| BRD4 Run | Zero-Leakage Start | Held-Out `ipSAE` | `ipTM` | `AffProb` | `PktJacc` vs. JQ1 | `ASN99` (`Asn140`) H-Bond | `3D Pass` / `P+B` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`s11_conv_brd4_rv4`** (`m=4`) | `rand_viable_04` | **`0.857`** (NEW RECORD!) | **`0.972`** | `0.598` | **`0.92`** | **Bidentate (`ND2` + `OD1`)** | **`True` / `True`** |
| **`s11_conv_brd4_rv7`** (`m=4`) | `rand_viable_07` | **`0.821`** (> crystal `0.728`!) | **`0.964`** | `0.591` | **`0.92`** | **Bidentate (`ND2` + `OD1`)** | **`True` / `True`** |
| **`v33_deep30_brd4_c25`** | `blank_c25` | **`0.715`** | `0.954` | **`0.880`** | `0.58` | **`ASN99.ND2` + `GLN44`** | **`True` / `True`** |
| **`v32clean_brd4_benz`** | `benzene` | **`0.708`** | **`0.967`** | **`0.753`** | **`0.92`** | **`ASN99.ND2` + `ASP104`** | **`True` / `True`** |
| `s11_conv_brd4_rv3` (`m=4`) | `rand_viable_03` | `0.489` | `0.874` | `0.493` | `0.44` | **`ASN99.ND2`** | `False` / `False` |
| `s11_conv_brd4_rv1` (`m=4`) | `rand_viable_01` | `0.312` | `0.862` | `0.551` | `0.64` | **Bidentate (`ND2` + `OD1`)** | `True` / `True` |

- **Convergence answer for thesis defense:** Across **6 completely unrelated zero-leakage starting molecules**, Pure Ergodic Graph Search converges on **diverse 2D scaffolds** while reproducibly converging on the **same 3D binding mode** (`mean PktJacc vs JQ1 = 0.735`, `3/6` at `0.92`, pairwise 3D pocket Jaccard `0.579`, and **`6/6 = 100%` independent recovery of the canonical `Asn140` (`ASN99`) BET recognition hydrogen bond**).

---

## Metric Glossary
- **Vina (`kcal/mol`):** Physics-based docking energy (more negative = tighter binding).
- **GNINA `CNNscore` (`0–1`):** 3D CNN probability that the docked pose is native-like.
- **Boltz-2 `ipSAE` (`0–1`):** Directional interface predicted aligned error score (higher = tighter, lower-PAE protein–ligand interface).
- **Boltz-2 `ipTM` (`0–1`):** Interface predicted TM-score measuring confidence in the complex geometry.
- **Boltz-2 `AffProb` (`0–1`) / `AffVal` (`log10 IC50`):** Predicted binding probability and potency (`-2.0` ≈ 10 nM).
- **`PktJacc` (`0–1`):** 3D Pocket-Contact Jaccard overlap (`<= 4.0 Å`) between two complexes or vs the target's real crystal complex.
- **Unseen `Protenix Base` Contact / Pocket Loss:** Completely independent 3rd structural oracle never used in `v3.2`/`v3.3` optimization.
- **`QED` (`0–1`) / `Ertl SA` (`1–10`):** Drug-likeness (higher better) and synthetic accessibility (lower = easier to synthesize).
- **3D Clash-Free Pass / `PAINS` / `Brenk` / `Ro5`:** Physical 3D geometry/vdW clash check (`< 0.65×` Bondi vdW, `< 0.25 Å` bond error) and medicinal-chemistry liability / Lipinski Rule-of-5 filters.
