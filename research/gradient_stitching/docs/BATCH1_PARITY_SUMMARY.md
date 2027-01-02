# Apples-to-Apples 40/40 (5-Seed) Thesis Parity Summary — Unified `GS-1hZUL63` (2027-01-02)

Auto-generated directly from `data_dumps/results_master_20270101.json` and `data_dumps/results_ml_simplification_and_causal_proofs_20270102.json` (zero hand-copying; corrected 3-seed Boltz-2+MSA `m4_pkt`, pocket-filtered `PX_pkt`/`Chai_pkt`/`OF3_pkt`, 40/40 co-folded GNINA, exact 40/40 `Clean-v5.3`, exact 8/8 `Fixed-DBMol`, exact DBMol Sec C.7 metrics).

## 1. Headline 8-Target Strict `m4_pkt` Comparison (Top-5 Diverse `T < 0.65`)

| Method | Scope | ALL-8 `m4_pkt` (`m4_glob`) | DBMol-4 / Post-4 | BZ3s | `PX_pkt` | `Chai_pkt`* | `OF3_pkt` | PB75 | MMFF94 | cfCNN / Vina | `BCov_3.5A` | QED / SA | Exact `p` vs UL63 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Co-Crystal Ref* | 8t | 0.662 (0.720) | 0.657 / 0.666 | 0.738 | 0.613 | 0.722 | 0.573 | 87.5% | 18.1 med | — | 0.318 | 0.60 / 2.87 | — |
| **`GS-1hZUL63` (Locked, 1-OF)** | **40/40 (5s)** | **0.557** (0.616) | **0.608 / 0.506** | **0.692** | 0.517 | **0.566** | 0.452 | **99.0%** | 21.9 med / 23.4 mn | **0.880 / -9.14** | **0.296** | 0.66 / 2.92 | (ref) |
| `Clean-v5.3` (3-OF, 0 anc) | **40/40 (5s)** | 0.544 | 0.594 / 0.494 | 0.594 | **0.554** | 0.558 | **0.472** | 93.7% | 32.7 mn (DB4 18.1) | 0.815 / -7.64 | 0.271 | 0.76 / 2.97 | 0.555 (4/4)** |
| `SynFormer` (ref lig) | 8t (`n=16`) | 0.406 | 0.413 / 0.399 | 0.473 | 0.415 | 0.396 | 0.341 | 65.4% | 51.3 mn | 0.329 / -9.34 | 0.299 | 0.38 / 3.31 | **0.0234** (7/1) |
| `DiffSBDD` (holo 3D) | 8t (`n=16`) | 0.316 | 0.343 / 0.288 | 0.322 | 0.360 | 0.343 | 0.238 | 62.5% | 80.2 mn | 0.377 / -8.27 | 0.245 | 0.51 / 4.69 | **0.0078** (8/0) |
| `DeFoG_Uncond` | 8t (`n=16`) | 0.279 | 0.272 / 0.286 | 0.316 | 0.304 | 0.285 | 0.213 | 74.0% | 50.1 mn | 0.337 / -8.67 | 0.250 | 0.64 / 2.64 | **0.0078** (8/0) |
| `Fixed-DBMol` Guided (Sec C.1) | **8/8** (`n=16`) | 0.261 | 0.253 / 0.270 | 0.305 | 0.277 | 0.276 | 0.194 | 78.7% | 38.1 mn | 0.293 / -8.74 | 0.249 | 0.64 / 2.54 | **0.0078** (8/0) |

\*`Chai_pkt` is mutually unseen by both `GS-1hZUL63` and `Clean-v5.3`. \*\*Exact `S0–S4` 40/40 paired Top-5 comparison (`0.557 vs 0.544`, $\Delta = +0.012$, 95% CI `[-0.022, +0.050]`, `4/4` targets [`4ZZN, 2IOK, 9O0Z, 36EN`], `22/40` blocks, 8t $p = 0.5547$ / 40-block $p = 0.5429$ — honest statistical parity).

## 2. Per-Target 5-Seed (`S0–S4`) Breakdown — `GS-1hZUL63` vs `Clean-v5.3` (5s) vs `Fixed-DBMol` vs `Co-Crystal`

| Target | Group | `GS-1hZUL63 m4_pkt` (S0, S1, S2, S3, S4) | `Clean-v5.3 (5s)` | `Fixed-DBMol` | `Co-Crystal` | PB75 | MMFF (med/mn) | CentA | cfCNN | Div |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4ZZN` | DBMol-4 | **0.594 ± 0.094** (0.667, 0.687, 0.595, 0.448, 0.574) | 0.551 | 0.155 | 0.648 | 100% | 20.4 / 21.5 | 0.84 Å | 0.963 | 0.664 |
| `2IOK` | DBMol-4 | **0.614 ± 0.116** (0.660, 0.748, 0.475, 0.676, 0.512) | 0.523 | 0.266 | 0.635 | 100% | 19.1 / 20.0 | 0.83 Å | 0.928 | 0.626 |
| `3ZME` | DBMol-4 | **0.620 ± 0.095** (0.701, 0.479, 0.679, 0.562, 0.677) | 0.669 | 0.272 | 0.514 | 96% | 19.0 / 19.6 | 1.31 Å | 0.785 | 0.560 |
| `2P15` | DBMol-4 | **0.603 ± 0.112** (0.590, 0.622, 0.426, 0.733, 0.644) | 0.634 | 0.319 | 0.832 | 100% | 23.8 / 24.9 | 0.50 Å | 0.961 | 0.625 |
| `21ER` | Post-4 | **0.692 ± 0.095** (0.762, 0.550, 0.665, 0.686, 0.795) | 0.721 | 0.314 | 0.837 | 100% | 19.0 / 22.2 | 1.62 Å | 0.952 | 0.603 |
| `9O0Z` | Post-4 | **0.584 ± 0.056** (0.663, 0.571, 0.572, 0.604, 0.511) | 0.490 | 0.293 | 0.533 | 100% | 22.5 / 23.1 | 3.78 Å | 0.947 | 0.651 |
| `9THT` | Post-4 | **0.396 ± 0.099** (0.536, 0.326, 0.374, 0.454, 0.290) | 0.414 | 0.200 | 0.669 | 96% | 29.2 / 29.9 | 2.95 Å | 0.770 | 0.591 |
| `36EN` | Post-4 | **0.353 ± 0.083** (0.310, 0.247, 0.404, 0.460, 0.340) | 0.352 | 0.271 | 0.624 | 100% | 22.6 / 25.8 | 10.69 Å | 0.732 | 0.643 |

## 3. Live 5-Oracle ML Simplification Audit Matrix (Matched `s=0`, `N = 1,500`, 17 Rounds)

| Ablation | Description | `21ER` | `9O0Z` | `3ZME` | `36EN` | `2P15` | Core-3 `{21,9O,3Z}` vs Locked `0.709` | Verdict |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`GS-1hZUL63`** | Locked unified method | 0.762 | 0.663 | 0.701 | 0.310 | 0.590 | **0.709** (5t `0.605`) | **LOCKED** |
| `A1 ZeroGrad` | No Stage 1 gradient | 0.674 | 0.478 | 0.681 | — | — | 0.611 (**`-0.097`**, 0/3) | Rejected |
| `A2b ConstMeanG` | Constant mean head grad | 0.712 | 0.575 | 0.629 | — | — | 0.639 (**`-0.070`**, 0/3) | Rejected |
| `A5 SimpleStage2` | 1-scalar `L63` ridge | 0.779 | 0.474 | 0.673 | 0.401 | — | 0.642 (**`-0.067`**, `9O0Z -0.189`) | Rejected |
| `A3 Scalar1Grad` | 0 hooks, 1 scalar ridge | 0.776 | 0.573 | 0.618 | 0.401 | — | 0.656 (**`-0.053`**, `9O/3Z -.09`) | Rejected |
| `A2 Scalar4CompGrad` | 0 hooks, 4 scalar ridges | 0.659 | 0.585 | 0.723 | 0.424 | 0.573 | 0.656 (5t **`0.593 vs 0.605`**, `98%`) | **0-Hook Fallback** |
| `A4 SimpleSampler` | Single fixed step `0.45` | 0.804 | 0.568 | 0.613 | — | — | 0.661 (**`-0.047`**, `9O/3Z -.09`) | Rejected |
| `A6 OnlineStage1` | Online `W_z->G` refit | 0.727 | 0.539 | 0.722 | — | — | 0.663 (**`-0.046`**, `9O0Z -0.124`) | Rejected |

## 4. Direct Full-Model & Unseen-Protenix Live Causal Proofs (`N = 1,007` BZ + `N = 1,005` PX)

| Proof | Scope | Key Statistic (Within-Anchor Residualized Controlling Anchor & `\|Δz\|`) | Exact `p` |
| --- | --- | --- | :---: |
| `P1` 3D Pocket Topography | 8/8 targets | 3D C$\alpha$ distance vs. residue pullback cosine: 8/8 negative, mean $\rho = -0.419$ | **0.0078** |
| `P1` Block Disentanglement | 28 protein pairs | Cross-protein off-diag cosine: `ip` (`z_conf`) `+0.095` vs. `aff` (`g1/g2`) `+0.814` | — |
| `P2` Full Boltz-2 Finite Diff | `N = 1,007` (4 targets) | `dJ r = +0.301`, `d_ip +0.109`, `d_ap +0.212`, `d_-av +0.354` (4/4 targets) | **0.0001** |
| `P2` Paired Sign-Flip | `n = 105–107` pairs | `pos_1hZ_5s - neg_1hZ: +0.556` (60%); `vs orth_rand: +0.505` | **0.0011 / 0.0009** |
| `P2` Unseen Protenix+MSA | `N = 1,005` (4 targets) | Pooled all `r = +0.122`, mid `+0.114`, **elites `r = +0.235`** (4/4 targets sig.) | **0.0004 / 0.0001** |

## 5. Cross-Protein `XProt` Reuse (`N_T = 200` & `N_T = 500`) and Anchor Convergence

| Target | `RawDual N=200` | `XProt N=200` | `RawDual N=500` | `XProt N=500` | `RawDual N=1,500` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `21ER` | 0.637 | **0.671** | 0.724 | 0.670 | 0.762 (`N=3k` 2s: `0.703 vs 0.656`) |
| `9O0Z` | 0.465 | **0.561** | 0.545 | 0.527 | 0.663 |
| `9THT` | 0.468 | **0.558** | 0.427 | 0.478 | 0.536 |
| `36EN` | 0.332 | **0.477** (`Cent 4.66 Å`) | 0.326 | 0.349 | 0.310 |
| **4-Target Mean** | 0.475 | **0.567** (`+0.091`, 4/4, **99.8%**) | 0.506 | 0.506 (`2/4`) | 0.568 |
