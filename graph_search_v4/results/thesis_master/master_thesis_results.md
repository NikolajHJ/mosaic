# Master Thesis Benchmark Summary (`Clean-v5.3` 5-Seed `40` Runs vs `GS-1hZUL63` `40` Runs & External Comparators)

All methods evaluated on the exact same 8 byte-for-byte aligned targets (`21er, 9o0z, 9tht, 36en` strict post-cutoff; `2p15, 3zme, 4zzn, 2iok` DBMol/LIT-PCBA resolved sequences), identical pocket definitions, identical `.a3m` / `.aligned.pqt` MSAs, 3-seed Boltz-2 `[42, 43, 44]`, Protenix-Base, OpenFold3, mutually unseen Chai-1, 2-seed GNINA, PoseBusters PB75, MMFF94 strain, and DBMol-C.7 `BCov_3.5A`.

## All 8 Aligned Targets

| Method | Setup | `BZ` | `PX` | `OF3` | `Chai` | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Co-Crystal Ref** | Experimental ligand (upper bound) | 0.738 | 0.613 | 0.573 | 0.722 | **0.662** | 0.88 | 18.1 | – | – | – | 0.60 | 2.87 | 0.32 |
| **GradStitching GS-1hZUL63 (Top-5, 5s)** | 40 runs, 1500 pre-anchors | 0.692 | 0.517 | 0.452 | 0.566 | **0.557** | 0.99 | 23.4 | -9.14 | – | 0.880 | 0.66 | 2.92 | 0.30 |
| **Clean-v5.3 3-AF3 (Top-5 parity, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.594 | 0.554 | 0.472 | 0.558 | **0.544** | 0.94 | 32.7 | -7.64 | 0.727 | 0.815 | 0.76 | 2.97 | 0.27 |
| **Clean-v5.3 3-AF3 (Top-3, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.603 | 0.562 | 0.506 | 0.563 | **0.558** | 0.94 | 19.9 | -7.60 | 0.720 | 0.816 | 0.75 | 3.01 | 0.27 |
| **SynFormer (Ref-Ligand #1)** | DBMol Table 1 upper bound (16/tgt) | 0.473 | 0.415 | 0.341 | 0.396 | **0.406** | 0.65 | 51.3 | -9.19 | 0.303 | – | 0.38 | 3.31 | 0.30 |
| **DiffSBDD (3D Pocket)** | 3D pocket diffusion (16/tgt) | 0.322 | 0.360 | 0.238 | 0.343 | **0.316** | 0.62 | 80.2 | -8.27 | 0.377 | – | 0.51 | 4.69 | 0.24 |
| **DeFoG (Uncond)** | Unconditional graph flow (16/tgt) | 0.316 | 0.304 | 0.213 | 0.285 | **0.279** | 0.74 | 50.1 | -8.68 | 0.344 | – | 0.64 | 2.64 | 0.25 |
| **DBMol Fixed-MSA Guided (8/8t)** | MSA=ON, rec=1, 50 steps, Eq.8 | 0.305 | 0.277 | 0.194 | 0.276 | **0.261** | 0.79 | 38.1 | -8.74 | 0.293 | – | 0.64 | 2.54 | 0.25 |
| **DBMol Fixed-MSA Zero (8/8t)** | Step-0 unoptimized DeFoG proj | 0.323 | 0.288 | 0.201 | 0.288 | **0.275** | 0.78 | 38.8 | -8.73 | 0.335 | – | 0.65 | 2.66 | 0.23 |

## Strict Post-Cutoff 4 Targets (`21er, 9o0z, 9tht, 36en`)

| Method | Setup | `BZ` | `PX` | `OF3` | `Chai` | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Co-Crystal Ref** | Experimental ligand (upper bound) | 0.717 | 0.615 | 0.614 | 0.718 | **0.666** | 1.00 | 24.0 | – | – | – | 0.58 | 2.87 | 0.31 |
| **GradStitching GS-1hZUL63 (Top-5, 5s)** | 40 runs, 1500 pre-anchors | 0.656 | 0.414 | 0.386 | 0.569 | **0.506** | 0.99 | 25.3 | -8.83 | – | 0.850 | 0.63 | 2.90 | 0.32 |
| **Clean-v5.3 3-AF3 (Top-5 parity, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.539 | 0.466 | 0.403 | 0.571 | **0.494** | 0.91 | 47.3 | -8.01 | 0.701 | 0.734 | 0.74 | 2.93 | 0.29 |
| **Clean-v5.3 3-AF3 (Top-3, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.550 | 0.469 | 0.435 | 0.578 | **0.508** | 0.91 | 21.6 | -7.98 | 0.695 | 0.747 | 0.73 | 2.99 | 0.30 |
| **SynFormer (Ref-Ligand #1)** | DBMol Table 1 upper bound (16/tgt) | 0.427 | 0.393 | 0.348 | 0.429 | **0.399** | 0.68 | 41.4 | -9.14 | 0.334 | – | 0.42 | 3.14 | 0.27 |
| **DiffSBDD (3D Pocket)** | 3D pocket diffusion (16/tgt) | 0.280 | 0.306 | 0.208 | 0.358 | **0.288** | 0.69 | 68.1 | -8.73 | 0.392 | – | 0.49 | 4.74 | 0.21 |
| **DeFoG (Uncond)** | Unconditional graph flow (16/tgt) | 0.297 | 0.295 | 0.240 | 0.312 | **0.286** | 0.80 | 59.8 | -9.22 | 0.378 | – | 0.60 | 2.71 | 0.20 |
| **DBMol Fixed-MSA Guided (8/8t)** | MSA=ON, rec=1, 50 steps, Eq.8 | 0.298 | 0.267 | 0.218 | 0.309 | **0.270** | 0.87 | 38.5 | -9.23 | 0.317 | – | 0.61 | 2.67 | 0.18 |
| **DBMol Fixed-MSA Zero (8/8t)** | Step-0 unoptimized DeFoG proj | 0.310 | 0.274 | 0.236 | 0.354 | **0.294** | 0.82 | 39.5 | -9.30 | 0.356 | – | 0.62 | 2.74 | 0.17 |

## DBMol / LIT-PCBA 4 Targets (`2p15, 3zme, 4zzn, 2iok`)

| Method | Setup | `BZ` | `PX` | `OF3` | `Chai` | **`m4_pkt`** | `PB75` | `ΔE` | `Vina` | `CNN` | `cfCNN` | `QED` | `SA` | `BCov` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Co-Crystal Ref** | Experimental ligand (upper bound) | 0.760 | 0.610 | 0.533 | 0.726 | **0.657** | 0.75 | 12.1 | – | – | – | 0.61 | 2.87 | 0.33 |
| **GradStitching GS-1hZUL63 (Top-5, 5s)** | 40 runs, 1500 pre-anchors | 0.728 | 0.620 | 0.518 | 0.564 | **0.608** | 0.99 | 21.5 | -9.45 | – | 0.909 | 0.69 | 2.93 | 0.27 |
| **Clean-v5.3 3-AF3 (Top-5 parity, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.648 | 0.642 | 0.542 | 0.545 | **0.594** | 0.96 | 18.1 | -7.27 | 0.753 | 0.895 | 0.78 | 3.02 | 0.25 |
| **Clean-v5.3 3-AF3 (Top-3, 5s)** | 40 runs, 0 pre-anchors, N=108 | 0.656 | 0.654 | 0.577 | 0.548 | **0.609** | 0.97 | 18.3 | -7.23 | 0.745 | 0.885 | 0.78 | 3.02 | 0.24 |
| **SynFormer (Ref-Ligand #1)** | DBMol Table 1 upper bound (16/tgt) | 0.519 | 0.436 | 0.335 | 0.364 | **0.413** | 0.62 | 61.2 | -9.24 | 0.273 | – | 0.34 | 3.49 | 0.33 |
| **DiffSBDD (3D Pocket)** | 3D pocket diffusion (16/tgt) | 0.363 | 0.413 | 0.267 | 0.329 | **0.343** | 0.56 | 92.3 | -7.82 | 0.363 | – | 0.52 | 4.64 | 0.28 |
| **DeFoG (Uncond)** | Unconditional graph flow (16/tgt) | 0.333 | 0.312 | 0.185 | 0.257 | **0.272** | 0.68 | 40.5 | -8.13 | 0.310 | – | 0.68 | 2.58 | 0.30 |
| **DBMol Fixed-MSA Guided (8/8t)** | MSA=ON, rec=1, 50 steps, Eq.8 | 0.311 | 0.287 | 0.170 | 0.243 | **0.253** | 0.70 | 37.6 | -8.25 | 0.270 | – | 0.66 | 2.41 | 0.32 |
| **DBMol Fixed-MSA Zero (8/8t)** | Step-0 unoptimized DeFoG proj | 0.335 | 0.302 | 0.166 | 0.223 | **0.256** | 0.74 | 38.2 | -8.16 | 0.314 | – | 0.68 | 2.58 | 0.29 |

## Paired Statistical Comparisons (Exact Sign-Flip Permutation + 95% Paired Bootstrap CI)

| Comparison | `n` | Mean A | Mean B | `Δ (A − B)` | 95% Bootstrap CI | W–T–L | 2-sided `p` |
|---|---:|---:|---:|---:|---|---:|---:|
| `clean_t5_vs_synformer_8t` | 8 | 0.544 | 0.406 | +0.138 | [+0.053, +0.218] | 6–0–2 | 0.0469 |
| `clean_t5_vs_diffsbdd_8t` | 8 | 0.544 | 0.316 | +0.229 | [+0.151, +0.311] | 8–0–0 | 0.0078 |
| `clean_t5_vs_defog_8t` | 8 | 0.544 | 0.279 | +0.265 | [+0.181, +0.343] | 8–0–0 | 0.0078 |
| `clean_t5_vs_gs_ul63_8t` | 8 | 0.544 | 0.557 | -0.013 | [-0.050, +0.021] | 4–0–4 | 0.5547 |
| `clean_t3_vs_gs_ul63_8t` | 8 | 0.558 | 0.557 | +0.002 | [-0.036, +0.036] | 5–0–3 | 0.9141 |
| `clean_t5_vs_crystal_8t` | 8 | 0.544 | 0.661 | -0.117 | [-0.198, -0.024] | 1–0–7 | 0.0625 |
| `clean_t5_vs_dbmol_fixed_guided_8t` | 8 | 0.544 | 0.261 | +0.283 | [+0.206, +0.355] | 8–0–0 | 0.0078 |
| `dbmol_fixed_guided_vs_zero_8t` | 8 | 0.261 | 0.275 | -0.014 | [-0.034, +0.006] | 2–0–6 | 0.2422 |
| `clean_t5_vs_gs_ul63_40blocks` | 40 | 0.544 | 0.557 | -0.013 | [-0.052, +0.027] | 18–0–22 | 0.5435 |

## Per-Target `m4_pkt` Head-to-Head Matrix (All 8 Aligned Targets)

| Target | Split | Crystal | `GS-1hZUL63` (T5) | **`Clean-v5.3` (T5)** | **`Clean-v5.3` (T3)** | `SynFormer` | `DiffSBDD` | `DeFoG` | `DBMol-MSA (G)` | `DBMol-MSA (Z)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `21er` | Post-4 | 0.837 | 0.692 | **0.721** | **0.732** | 0.468 | 0.339 | 0.309 | 0.314 | 0.293 |
| `9o0z` | Post-4 | 0.533 | 0.584 | **0.490** | **0.506** | 0.496 | 0.392 | 0.288 | 0.293 | 0.360 |
| `9tht` | Post-4 | 0.669 | 0.396 | **0.414** | **0.437** | 0.222 | 0.189 | 0.223 | 0.200 | 0.224 |
| `36en` | Post-4 | 0.624 | 0.352 | **0.352** | **0.357** | 0.411 | 0.233 | 0.326 | 0.271 | 0.298 |
| `2p15` | DBMol-4 | 0.832 | 0.603 | **0.634** | **0.651** | 0.585 | 0.440 | 0.360 | 0.319 | 0.322 |
| `3zme` | DBMol-4 | 0.514 | 0.620 | **0.669** | **0.685** | 0.470 | 0.289 | 0.294 | 0.272 | 0.283 |
| `4zzn` | DBMol-4 | 0.648 | 0.594 | **0.551** | **0.561** | 0.244 | 0.203 | 0.167 | 0.155 | 0.186 |
| `2iok` | DBMol-4 | 0.634 | 0.614 | **0.523** | **0.539** | 0.354 | 0.441 | 0.266 | 0.266 | 0.234 |

## Verbatim Published DBMol Paper Table 1 Reference (`arXiv:2607.19237v1`, 7 LIT-PCBA Targets, 100 Valid Mols, Zero Post-Selection)

| Method (Published Table 1) | Conditioning | `BCov` | `AF3 Succ` | `iPAE` | `Dist (Å)` | `Div` | `Vina` | `Boltz Succ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeFoG | Unconditional graph flow | 0.37 | 0.75 | 16.5 | 6.2 | 0.89 | -8.0 | 0.14 |
| DiffSBDD | 3D pocket diffusion | 0.50 | 0.94 | 13.3 | 4.4 | 0.85 | -8.3 | 0.26 |
| CGFlow-ZS | 3D pocket synth flow (ICML '25) | 0.35 | 0.80 | 15.3 | 5.5 | 0.92 | -8.2 | 0.22 |
| ShEPhERD | 3D pharmacophore/shape | 0.37 | 0.88 | 13.4 | 5.2 | 0.90 | -8.5 | 0.27 |
| SynCoGen | 3D synth co-generation | 0.41 | 0.84 | 15.2 | 5.0 | 0.90 | -8.4 | 0.20 |
| SynFormer | Reference-ligand analog (#1) | 0.55 | 0.93 | 11.5 | 4.3 | 0.53 | -9.0 | 0.57 |
| DBMol | Boltz-2 grad + DeFoG proj | 0.51 | 0.92 | 11.8 | 4.6 | 0.89 | -8.7 | 0.47 |

*Calibration note:* Our re-evaluation on the 4 DBMol/LIT-PCBA overlap targets closely reproduces published Table 1 metrics for both `DiffSBDD` (`BCov_35 = 0.477, Succ = 0.95` vs published `0.50 / 0.94`) and `SynFormer` (`BCov_35 = 0.523, Succ = 0.98, RefSim = 0.44` vs published `0.55 / 0.93` & Table 5 `0.447`). `CGFlow-ZS` public weights (`3dsynthflow_tacogfn.ckpt`) hard-code `n_type = 430` from the authors' unreleased `stock-2504-druglike` Enamine catalog index without storing the key map, so we report its verbatim published Table 1 row rather than misaligning weights.

## Unconfounded Frozen `Clean-v5.3` `1/2/3-AF3` Goodhart Frontier (`21er, 9o0z, 9tht, 36en × S0–S2`, `n = 12`/arm)

### Top-5 Diverse (Parity)

| Arm | `n` | `BZ` | `PX` | `OF3` | **Unseen `Chai`** | **`m4_pkt`** | `BZ−Chai` Gap | `PB75` | `Vina` | `cfCNN` | `QED` | `SA` | `BZ↔Chai (Å)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-v5.3 1-AF3 (`N=108`, 108 folds)** | 12 | 0.617 | 0.307 | 0.315 | **0.467** | **0.427** | +0.150 | 0.91 | -7.66 | 0.742 | 0.75 | 2.97 | 5.85 |
| **Clean-v5.3 2-AF3 (`N=108`, 216 folds)** | 12 | 0.503 | 0.417 | 0.228 | **0.445** | **0.398** | +0.059 | 0.89 | -7.43 | 0.639 | 0.76 | 2.75 | 6.57 |
| **Clean-v5.3 3-AF3 (`N=108`, 324 folds = eq-compute)** | 12 | 0.524 | 0.457 | 0.362 | **0.542** | **0.471** | -0.018 | 0.91 | -8.10 | 0.732 | 0.75 | 2.95 | 4.81 |
| **Clean-v5.3 1-AF3 (`N=324`, 324 folds = eq-compute)** | 12 | 0.718 | 0.420 | 0.445 | **0.504** | **0.522** | +0.213 | 0.94 | -8.22 | 0.835 | 0.71 | 3.12 | 6.23 |
| **Clean-v5.3 2-AF3 (`N=168`, 336 folds ≈ eq-compute)** | 12 | 0.506 | 0.407 | 0.269 | **0.469** | **0.412** | +0.037 | 0.94 | -7.85 | 0.663 | 0.76 | 2.77 | 6.05 |

### Top-3 Diverse

| Arm | `n` | `BZ` | `PX` | `OF3` | **Unseen `Chai`** | **`m4_pkt`** | `BZ−Chai` Gap | `PB75` | `Vina` | `cfCNN` | `QED` | `SA` | `BZ↔Chai (Å)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-v5.3 1-AF3 (`N=108`, 108 folds)** | 12 | 0.632 | 0.317 | 0.332 | **0.452** | **0.433** | +0.180 | 0.93 | -7.89 | 0.760 | 0.74 | 2.96 | 5.91 |
| **Clean-v5.3 2-AF3 (`N=108`, 216 folds)** | 12 | 0.502 | 0.416 | 0.229 | **0.438** | **0.396** | +0.064 | 0.92 | -7.49 | 0.653 | 0.75 | 2.74 | 6.62 |
| **Clean-v5.3 3-AF3 (`N=108`, 324 folds = eq-compute)** | 12 | 0.541 | 0.461 | 0.395 | **0.559** | **0.489** | -0.017 | 0.90 | -8.03 | 0.752 | 0.74 | 3.02 | 5.09 |
| **Clean-v5.3 1-AF3 (`N=324`, 324 folds = eq-compute)** | 12 | 0.734 | 0.434 | 0.478 | **0.513** | **0.540** | +0.221 | 0.94 | -8.19 | 0.859 | 0.71 | 3.12 | 5.80 |
| **Clean-v5.3 2-AF3 (`N=168`, 336 folds ≈ eq-compute)** | 12 | 0.520 | 0.407 | 0.274 | **0.510** | **0.428** | +0.010 | 0.96 | -7.89 | 0.719 | 0.76 | 2.76 | 5.53 |

### Frontier Paired Block Tests (`n = 12` Target × Seed Blocks, Top-5 Parity)

| Pair | Metric | Mean A | Mean B | `Δ (A − B)` | 95% CI | W–T–L | 2-sided `p` |
|---|---|---:|---:|---:|---|---:|---:|
| `3af3_N108_vs_1af3_N108_same_N` | Unseen `Chai` | 0.542 | 0.467 | +0.075 | [-0.014, +0.161] | 10–0–2 | 0.1328 |
| `3af3_N108_vs_1af3_N108_same_N` | `m4_pkt` | 0.471 | 0.427 | +0.045 | [-0.023, +0.104] | 9–0–3 | 0.2070 |
| `3af3_N108_vs_1af3_N108_same_N` | `BZ−Chai` Gap | -0.018 | 0.150 | -0.168 | [-0.281, -0.057] | 1–0–11 | 0.0190 |
| `3af3_N108_vs_1af3_N108_same_N` | `PB75` | 0.906 | 0.911 | -0.006 | [-0.067, +0.055] | 3–6–3 | 0.9062 |
| `3af3_N108_vs_1af3_N324_eq_compute` | Unseen `Chai` | 0.542 | 0.504 | +0.038 | [-0.059, +0.146] | 5–0–7 | 0.5176 |
| `3af3_N108_vs_1af3_N324_eq_compute` | `m4_pkt` | 0.471 | 0.522 | -0.051 | [-0.127, +0.018] | 6–0–6 | 0.2236 |
| `3af3_N108_vs_1af3_N324_eq_compute` | `BZ−Chai` Gap | -0.018 | 0.213 | -0.231 | [-0.371, -0.105] | 2–0–10 | 0.0049 |
| `3af3_N108_vs_1af3_N324_eq_compute` | `PB75` | 0.906 | 0.939 | -0.033 | [-0.105, +0.033] | 3–5–4 | 0.4531 |
| `3af3_N108_vs_2af3_N108_same_N` | Unseen `Chai` | 0.542 | 0.445 | +0.098 | [+0.008, +0.184] | 8–0–4 | 0.0674 |
| `3af3_N108_vs_2af3_N108_same_N` | `m4_pkt` | 0.471 | 0.398 | +0.073 | [+0.023, +0.125] | 9–0–3 | 0.0200 |
| `3af3_N108_vs_2af3_N108_same_N` | `BZ−Chai` Gap | -0.018 | 0.059 | -0.076 | [-0.170, +0.013] | 5–0–7 | 0.1479 |
| `3af3_N108_vs_2af3_N108_same_N` | `PB75` | 0.906 | 0.889 | +0.017 | [-0.022, +0.071] | 3–5–4 | 0.7500 |
| `3af3_N108_vs_2af3_N168_eq_compute` | Unseen `Chai` | 0.542 | 0.469 | +0.073 | [-0.019, +0.164] | 8–0–4 | 0.1562 |
| `3af3_N108_vs_2af3_N168_eq_compute` | `m4_pkt` | 0.471 | 0.412 | +0.059 | [+0.005, +0.113] | 7–0–5 | 0.0703 |
| `3af3_N108_vs_2af3_N168_eq_compute` | `BZ−Chai` Gap | -0.018 | 0.037 | -0.055 | [-0.159, +0.048] | 7–0–5 | 0.3423 |
| `3af3_N108_vs_2af3_N168_eq_compute` | `PB75` | 0.906 | 0.939 | -0.033 | [-0.105, +0.028] | 2–7–3 | 0.5000 |
| `2af3_N168_vs_1af3_N324_eq_compute` | Unseen `Chai` | 0.469 | 0.504 | -0.036 | [-0.159, +0.092] | 4–0–8 | 0.5981 |
| `2af3_N168_vs_1af3_N324_eq_compute` | `m4_pkt` | 0.412 | 0.522 | -0.109 | [-0.193, -0.024] | 3–0–9 | 0.0405 |
| `2af3_N168_vs_1af3_N324_eq_compute` | `BZ−Chai` Gap | 0.037 | 0.213 | -0.176 | [-0.333, -0.017] | 5–0–7 | 0.0644 |
| `2af3_N168_vs_1af3_N324_eq_compute` | `PB75` | 0.939 | 0.939 | +0.000 | [-0.055, +0.050] | 3–7–2 | 1.0000 |
| `2af3_N108_vs_1af3_N108_same_N` | Unseen `Chai` | 0.445 | 0.467 | -0.023 | [-0.126, +0.077] | 6–0–6 | 0.6763 |
| `2af3_N108_vs_1af3_N108_same_N` | `m4_pkt` | 0.398 | 0.427 | -0.029 | [-0.082, +0.029] | 3–0–9 | 0.3413 |
| `2af3_N108_vs_1af3_N108_same_N` | `BZ−Chai` Gap | 0.059 | 0.150 | -0.091 | [-0.230, +0.057] | 4–0–8 | 0.2564 |
| `2af3_N108_vs_1af3_N108_same_N` | `PB75` | 0.889 | 0.911 | -0.022 | [-0.077, +0.034] | 3–5–4 | 0.5469 |
