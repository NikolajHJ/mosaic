# `graph_search_v4`: Oracle-Agnostic Folding-First Graph Search

Clean, parsimonious, black-box ligand optimization driven directly by modern all-atom co-folding models (`Boltz-2`, `Protenix`), with zero rigid-docking dependency during search so improvements in future folding models translate directly into better ligands.

## Evolution Summary
- **`v4.0` (Phase 1):** Replaced legacy `v3` Vina hill-climbing with an exact gray-box `TanimotoGP` + in-silico Graph GA crossover/mutation + Kriging Believer diverse batching; fixed silent QED/SA deletion, strained fused 3/4-membered aromatic rings, and unseeded ETKDG conformers.
- **`v4.1` (Phase 2A & 2B):** Replaced flat saturated `ipTM` (`0.95–0.98`) with PAE-derived `pocket_ipSAE` (`write_pae=True`, zero extra GPU cost), upgraded `TanimotoGP` to exact MinMax Count-Tanimoto (3-level unary thermometer BLAS SGEMM) + physicochemical RBF (`w = 0.25`) + exact GLS constant prior mean (`+21%` prospective Spearman lift), added `GPBO-Union` (Graph GA + global library jumps under one GP), and added anti-artifact guards for ketene dithioacetals and unsaturated 7-membered thiazepines.
- **`v4.2` (Phase 3 – Active):** Clustered Wave-0 anchor initialization (`4 diverse ZINC anchors × 3 local variants`), calibrated two-stage soft-pocket warm-start -> blind refinement (`delta_pkt` estimated empirically on top-3 elites at Wave 2), smooth `soft_pocket_ipsae` fallback (eliminating the `10 Å` zero cliff on buried pockets), and `N = 60 -> 120 -> 180` budget scaling vs classical pharma `Vina-500 -> Top-60 Boltz-2` virtual screening.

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
