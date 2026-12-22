# `graph_search_v4`: Oracle-Agnostic Folding-First Graph Search

Clean, parsimonious, black-box ligand optimization driven directly by modern all-atom co-folding models (`Boltz-2`, `Protenix`), with zero rigid-docking dependency during search so improvements in future folding models translate directly into better ligands.

## What Changed Over Legacy `v3`
1. **Eliminated Vina inner-loop bottleneck:** Searches directly over the folding oracle using an exact gray-box Tanimoto Gaussian Process (`TanimotoGP`) coupled with in-silico Graph GA crossover + clean mutation and Kriging Believer diverse batching.
2. **Fixed chemistry & reward-hacking leaks:** Restored unified `medchem_multiplier` across all scripts (fixing the silent QED/LogP/ring deletion in `v3` Stages 11–14), blocked fused 3/4-membered strained aromatic rings (`[r3,r4;R2]`, aromatic rings `<5` atoms), ketene dithioacetals, and 7-membered unsaturated thiepine/thiazepine artifacts, and added deterministic ETKDG conformer seeding (`boltz_seeded_cli.py`).
3. **Strict anti-self-deception audit:** Every arm and crystal ligand is evaluated identically on 2-seed unconstrained blind high-fidelity Boltz-2 (`3 rec / 50 steps`, pocket constraints stripped), completely unseen `Protenix Base v1.0.0`, completely unseen 2-seed `GNINA` (`Vina` + `CNNscore`), PoseBusters-grade 3D geometry checks, and cross-target selectivity.

## Phase 1 Controlled Pilot (`N = 60` Boltz-2 calls/arm, ZERO Vina in search)
Source: [phase1_pilot_2seed_3oracle_final.json](results/phase1_pilot/phase1_pilot_2seed_3oracle_final.json) (top-3 diverse mean per arm).

### BRD4 (127 aa bromodomain)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | Ertl SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal `(+)-JQ1` | 0.910 | 0.988 | -2.71 | 0.97 | 0.227 | -8.81 | 0.973 | 0.49 | 3.33 | 1.00 |
| `MolPAL-GP` (Graff 2021) | 0.517 | 0.585 | -1.14 | 0.93 | 0.157 | -5.75 | 0.721 | 0.80 | 2.41 | 1.00 |
| `Graph GA` (Jensen 2019) | 0.497 | 0.555 | -1.28 | 0.97 | 0.148 | -6.05 | 0.653 | 0.76 | 3.15 | 1.00 |
| `GPBO-GraphGA (pkt)` | **0.768** | 0.786 | -1.10 | 1.00 | 0.142 | -6.07 | 0.944 | 0.76 | 3.20 | 0.83 |
| **`GPBO-GraphGA (blind)`** | 0.499 | **0.824** | -1.78 | **1.00** | **0.173** | **-7.59** | **0.956** | 0.70 | 3.27 | **1.00** |
| `GPBO-GraphGA (ab initio benz)` | 0.492 | 0.556 | **-1.86** | 0.99 | 0.124 | -7.36 | 0.656 | 0.68 | 3.30 | 1.00 |

### 4ZZN (338 aa kinase)
| Arm | Blind ipSAE | Blind AffP | Blind AffV | inPkt | Unseen Protenix C | Unseen Vina | Unseen CNN | QED | Ertl SA | PB 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crystal (`4ZZN`) | 0.737 | 0.786 | -1.38 | 1.00 | 0.075 | -7.36 | 0.952 | 0.76 | 2.39 | 1.00 |
| `MolPAL-GP` (Graff 2021) | 0.564 | **0.540** | +0.08 | 1.00 | 0.089 | -6.49 | 0.725 | 0.75 | 2.03 | 1.00 |
| `Graph GA` (Jensen 2019) | 0.474 | 0.206 | +0.06 | 1.00 | 0.083 | -7.38 | 0.682 | 0.71 | 2.97 | 0.83 |
| `GPBO-GraphGA (pkt)` | 0.587 | 0.220 | +0.03 | 0.98 | 0.090 | -7.18 | 0.610 | 0.84 | 2.89 | 1.00 |
| `GPBO-GraphGA (blind)` | 0.434 | 0.430 | **-0.61** | **1.00** | 0.090 | -7.12 | 0.763 | 0.69 | 2.96 | **1.00** |
| **`GPBO-GraphGA (ab initio benz)`** | **0.629** | 0.494 | -0.43 | **1.00** | **0.230** | **-8.07** | **0.871** | 0.67 | 3.04 | **1.00** |

## `v4.1` Upgrades (Running in Phase 2A & 2B)
- **Surrogate:** Exact MinMax Count-Tanimoto (3-level unary thermometer BLAS SGEMM) + physicochemical RBF (`w = 0.25`) + exact GLS constant prior mean (prospective Wave 0–2 -> Wave 3–4 Spearman `+0.254 -> +0.309`, LOO-$R^2$ `+0.461 -> +0.525` on Phase 1 data).
- **Search physics:** `write_pae=True` during search so true `pocket_ipSAE` replaces flat saturated `ipTM` (`0.95–0.98`), paired with blind 3D `in_pocket_atom_frac` gating (eliminates pocket-constraint affinity overfitting).
- **Unified search (`GPBO-Union`):** Competes ~1,000 *de novo* Graph GA offspring head-to-head against top-UCB unseen library scaffolds under one GP + Kriging Believer.
- **Phase 2A (`postcutoff_v41`):** 2026-12-16 post-cutoff PDBs (`9O0Z` TEAD1-YBD, `21ER` Hsp90α) + `4ZZN` head-to-head against `MolPAL-GP` and `Graph GA`.
- **Phase 2B (`oracle_ladder`):** Exact same `v4.1` optimizer across `Vina-only -> Protenix-Tiny v0.5.0 -> Protenix-Base v1.0.0 -> Boltz-2 Blind` on `BRD4`, `9O0Z`, and `21ER`.
