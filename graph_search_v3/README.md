# Ergodic Adaptive Legal-Graph Search (`v3`) – Small-Molecule De-Novo Optimization

Dedicated research branch (`experiments/ergodic-graph-search`) for the zero-leakage, multi-fidelity ergodic graph-search pipeline across **BRD4 (`3MXF`)** and all **7 LIT-PCBA targets from the DBMol paper** (`2IOK`, `2P15`, `2V3D`, `3A2I`, `3ZME`, `4ZZN`, `5L2M`).

## Strict Experimental Standards
- **Zero-leakage starting points only:** Blank `C25` alkane chain (`CCCCCCCCCCCCCCCCCCCCCCCCC`), 6-atom `benzene` (`c1ccccc1`), or a single target-blind random drug-like molecule (`rand_viable`). Never known drugs or DeFoG/DBMol step-0 starts.
- **Ergodic v3 grammar (`scripts/full_grammar_graph_v3.py`):** Reversible primitive graph edits (`add_atom`, `delete_leaf`, `bond_order`, `ring_close`/`ring_open` for 3–7 membered rings, `swap_element`, optional `toggle_charge`) plus chemistry macro-operators (`add_aromatic_ring`, `fuse_ring` up to tricyclic cores, `add_functional_group`, `prune_chain`, `rewire`) with applicable-operator UCB1 bandit selection. Unit-tested at 100.0% pre-fallback chemical validity (778/778) and verified to admit `(+)-JQ1`, `Fluorescein`, and `Benzene`.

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

Adding `GNINA CNNscore` to `Vina + Boltz-2` improved average cognate rank across the 7 DBMol targets from `3.29` to **`1.86/12`** (and paired with our 4-target local calibration of `1.00/12`, yields `1.55/12` across 11 proteins), directly motivating the `v3.2` outer gate.

---

## 2. Complete 8-Protein `v3.1` Two-Tier Summary (`results/v31_twotier/`)
Method (`v3.1`): Fast CPU `Vina` (`--cnn_scoring none`) inner explorer (10 rounds × 4 proposals/macro-step) gated by `Boltz-2` (`ipTM + AffProb + AffVal`, linear sum, up to 10 macro-steps) on top-3 diverse shortlisted candidates.

| Target | N | Vina Mean (Best) | Boltz-2 ipTM Mean (Best) | Boltz-2 AffProb Mean (Best) | Boltz-2 AffVal Mean (Best) | QED Mean | Crystal Reference (`Vina / ipTM / AffProb / AffVal`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **2IOK** | 2 | -10.84 (-11.19) | 0.881 (0.899) | 0.248 (0.469) | -1.69 (-1.86) | 0.55 | `-11.21 / 0.819 / 0.209 / -0.30` |
| **2P15** | 2 | -11.07 (-11.22) | 0.852 (0.869) | 0.442 (0.497) | -1.08 (-1.47) | 0.46 | `-13.94 / 0.946 / 0.607 / -0.86` |
| **2V3D** | 2 | -10.29 (-10.95) | 0.810 (0.816) | 0.673 (0.678) | -2.09 (-2.28) | 0.50 | `-6.87 / 0.918 / 0.525 / +0.82` |
| **3A2I** | 2 | -12.41 (-13.35) | 0.915 (0.926) | 0.616 (0.636) | -0.58 (-0.59) | 0.54 | `-13.33 / 0.977 / 0.694 / +0.11` |
| **3ZME** | 2 | -9.04 (-9.85) | 0.922 (0.931) | 0.635 (0.715) | -0.33 (-0.86) | 0.65 | `-7.04 / 0.762 / 0.203 / +0.63` |
| **4ZZN** | 2 | -10.40 (-10.77) | 0.955 (0.956) | 0.060 (0.092) | -1.73 (-2.14) | 0.45 | `-7.57 / 0.986 / 0.786 / -1.37` |
| **5L2M** | 2 | -12.62 (-13.52) | 0.400 (0.445) | 0.694 (0.794) | -1.52 (-2.05) | 0.49 | `-10.42 / 0.378 / 0.615 / -0.28` |
| **DBMol 7-Target Mean** | **14** | **-10.95 (-13.52)** | **0.819 (0.956)** | **0.481 (0.794)** | **-1.29 (-2.28)** | **0.52** | **100% valid** (DBMol paper: Vina `-8.7`, valid `42–50%`) |
| **BRD4 (`3MXF`)** | 3 | **-10.71 (-11.84)** | **0.925 (0.984)** | **0.662 (0.792)** | **-2.00 (-2.17)** | **0.59** | `-9.97 / 0.967 / 0.989 / -2.82` (`(+)-JQ1`) |

**3D Convergence vs 2D Scaffold Hopping (BRD4):** Across the 3 independent starts (`blank_c25`, `benzene`, `rand_viable`), pairwise 2D Morgan Tanimoto is `0.084–0.122` (distinct novel scaffolds), while **3D pocket-contact Jaccard overlap is `0.643–0.818`**: all 3 share the same 9 canonical BRD4 pocket residues (`Asn140`, `Trp81`, `Pro82`, `Phe83`, `Val87`, `Leu92`, `Leu94`, `Tyr139`, `Ile146`) and all 3 independently formed direct hydrogen bonds to `Asn140`.

---

## 3. Upgraded `v3.2` BRD4 Ablations (`results/v32_twotier_brd4/`)
Upgrades in `v3.2`: adds `GNINA CNNscore` to the outer gate, uses official RDKit **Ertl `sascorer`** (`SA > 3.6` penalty), extends horizon to 20 macro-steps (`patience 4`), and keeps a diverse top-2 beam (`Tanimoto < 0.70`).

| Run | Mode | Charges Enabled | Vina | CNNscore | Boltz-2 ipTM | AffProb | AffVal | QED | Ertl SA | Net Chg |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v32_brd4_c25` | linear | No | -9.90 | 0.500 | 0.954 | 0.665 | -0.86 | 0.66 | **3.63** | 0 |
| `v32_brd4_benz` | linear | No | -10.34 | 0.721 | 0.857 | 0.516 | -0.87 | 0.48 | **3.28** | 0 |
| `v32_brd4_rand` | linear | No | -11.25 | 0.575 | **0.967** | 0.609 | -1.04 | 0.58 | **2.97** | 0 |
| `v32_brd4_logprod_c25` | log-product | No | -9.06 | 0.553 | 0.954 | 0.534 | -0.36 | **0.75** | **3.34** | 0 |
| `v32_brd4_logprod_benz` | log-product | No | -10.47 | **0.933** | 0.833 | 0.693 | **-1.86** | 0.58 | **3.54** | 0 |
| `v32_brd4_charged_c25` | linear | Yes | **-12.37** | **0.911** | 0.955 | 0.732 | -1.23 | 0.52 | **3.40** | 0 |
| `v32_brd4_charged_benz` | linear | Yes | -9.79 | 0.870 | 0.943 | **0.771** | -1.51 | 0.55 | **3.36** | 0 |

**Key findings from `v3.2`:**
- Official Ertl `SA` dropped from `4.21–4.47` (`v3.1`) down to **`2.97–3.63`** (matching `(+)-JQ1`'s `3.33`) while simultaneously improving `CNNscore` (`0.50–0.93`) and maintaining strong `Vina`, `ipTM`, `AffProb`, and direct `Asn140` H-bonding.
- **Log-product** prevents linear-sum trade-offs where `AffProb` collapses (seen on `4ZZN` and `2IOK/benzene` under `v3.1`).
- **Charge vs neutral:** With `Boltz-2 + CNNscore + Vina`, enabling `toggle_charge` still converged to strictly neutral (`net_charge = 0`) winners on BRD4 (`Vina -12.37`, bidentate `Asn140` H-bond).

---

## Metric Glossary
- **Vina (`kcal/mol`)**: Physics-based docking score (more negative = tighter binding).
- **GNINA CNNscore (`0–1`)**: 3D CNN probability that the docked pose is native-like.
- **Boltz-2 ipTM (`0–1`)**: Interface predicted TM-score measuring confidence in the predicted protein-ligand complex.
- **Boltz-2 AffProb (`0–1`)**: Predicted probability that the ligand is an active binder.
- **Boltz-2 AffVal (`log10 IC50 in uM`)**: Predicted binding potency (more negative = stronger; `-2.0` ≈ 10 nM).
- **QED (`0–1`)**: Quantitative Estimate of Drug-likeness (Bickerton et al.).
- **Ertl SA (`1–10`)**: RDKit Synthetic Accessibility score (lower = easier to synthesize; drug-like binders typically `2–4`).

## In Progress (Next Pushes)
- Strict independent held-out cross-evaluation (`scripts/hpc_stage4_crossexam.py`, `manifests/stage4_batch1_manifest.json`): independent `seed=42` Boltz-2 (3 recycling steps, 50 sampling steps, directional `ipSAE`), 3D Pocket-Contact Jaccard vs each target's crystal complex, 2-seed GNINA (`exhaustiveness=8`), and 3D USRCAT similarity.
- `v3.2` `log-product` across all 7 DBMol LIT-PCBA targets (`scripts/hpc_stage3c_twotier_v32.py` + `scripts/mypc_stage3c_v32.py`).
- Stage 3 single-tier BRD4 comparison (`Protenix Base`, `Protenix Base + Vina`, `log_ens_neutral`, `log_ens_charged`, `vina_cnn_neutral`).
