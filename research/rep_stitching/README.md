# Representation Stitching & Embedding-Space Hallucination for De Novo Ligand Design

Dedicated research branch (`experiments/rep-stitching`) investigating closed-form latent-space representation stitching (building on `irp_keyswap` – conformer noise whitening, combined whitening, `BlockRidge`, `LocalWIP`, task-specific pocket anchors, and gallery-denoised decoding) to bridge frozen protein-pocket structure predictors (**Protenix Base v1.0.0**, **Protenix Tiny**, and **Boltz-2**) directly into a smooth, 100%-valid molecular latent space (**`ChemMetricSelfiesVAE-v2`**).

## Strict Zero-Leakage Protocol
- All VAE training molecules (`61,403` neutral drug-like ZINC250k SELFIES), unlabeled 16k decoding gallery molecules, and `2,048` scaffold-disjoint Pilot 1 molecules (`1,536` anchors / `512` held-out test) exclude any molecule with Morgan-r2 Tanimoto `>= 0.60` to any of the 11 reference crystal ligands (`brd4`, `2p15`, `3zme`, `2iok`, `3a2i`, `4zzn`, `2v3d`, `5l2m`, `t4l`, `flua`, `male`).
- Every VAE is trained with zero protein or target information.
- All independent held-out Boltz-2 evaluations (`ipSAE`, `ipTM`, `AffP`, `AffV`) score molecules generated with **zero Boltz-2 supervision**.

---

## 1. Decoder Architecture Ladder (BRD4, `Protenix Base -> Decoder`, 512 Unseen Scaffolds)

| Decoder Latent Space | R@1 | R@10 | Cosine | FVE | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| DTU `CausalVAE` (`gru-42071`, sparse action latent `mu`) | `8.2%` | `32.6%` | `0.260` | `+0.072` | Per-step graph-edit spikes rather than holistic molecular structure |
| DTU `CausalVAE` (`gru-42071`, pooled GRU hidden `h_mean`, 64-d) | `14.6%` | `48.0%` | `0.799` | `+0.754` | Non-decodable low-dim summary; weak molecular identity |
| Vanilla `SelfiesVAE-z128` | `70.7%` | `96.3%` | `0.409` | `+0.115` | Holistic latent organized mainly by token order |
| Denoising `SelfiesVAE-z256` | `78.3%` | `98.2%` | `0.464` | `+0.171` | Denoising improves smoothness |
| `ChemAlignedSelfiesVAE-v1` (128-d, Morgan + physchem heads) | `91.6%` | `99.6%` | `0.531` | `+0.278` | Generic chemical heads align geometry with 3D folding models |
| `ChemMetricSelfiesVAE-v2` (160-d + Tanimoto-Isometry + `eta=0.75`) | `96.3%` (`99.2%` MM) | `100.0%` | `0.575` (`0.618` MM) | `+0.330` (`+0.382` MM) | 11.7× higher R@1 than `CausalVAE` latent |
| **`ChemMetricSelfiesVAE-v3-Broad` (192-d, 225k + polycyclic + random traversal)** | **`100.0%` (`512/512` MM)** | **`100.0%`** | **`0.654`** | **`+0.430`** | **Raw zero-gallery `DecTan = 0.278` (+60%), `p90 = 0.464`, `1.8%` atom-exact unseen reconstruction, `QED = 0.706`** |

---

## 2. Multi-Model Fusion & Cross-Structure-Model Alignment (BRD4, 512 Unseen Scaffolds)

| Source Representation (`-> ChemMetricSelfiesVAE-v2`) | R@1 | R@10 | Cosine | FVE |
| --- | ---: | ---: | ---: | ---: |
| `protenix_base` plain (`eta = 0.00`) | `94.92%` | `99.80%` | `0.536` | `+0.282` |
| `protenix_base` combined whitening (`eta = 0.75`) | `96.29%` | `100.00%` | `0.574` | `+0.327` |
| `boltz2_trunk` plain (`eta = 0.00`) | `94.73%` | `100.00%` | `0.493` | `+0.231` |
| **`boltz2_trunk` conformer noise-whitened (`eta = 1.00`)** | **`97.46%`** | **`100.00%`** | **`0.580`** | **`+0.338`** |
| `joint_px_boltz2` noise-whitened (`eta = 1.00`) | `98.24%` | `100.00%` | `0.593` | `+0.353` |
| **`BlockRidge(Protenix Base + Boltz-2, rescale=False)`** | **`99.22%`** | **`100.00%`** | **`0.618`** | **`+0.382`** |

- **Cross-structure-model isomorphism (`Protenix Base <-> Boltz-2` directly, 160-d PCA):**
  - **BRD4:** `Boltz-2 -> Protenix Base` reaches **`96.48% R@1, 100.0% R@10, cos = 0.769, FVE = +0.617`** (`Protenix -> Boltz-2`: `81.45% R@1, FVE = +0.584`).
  - **2P15:** `BlockRidge(Protenix Base + Boltz-2)` reaches **`99.41% R@1 (509/512 unseen), 100.0% R@10, cos = 0.639, FVE = +0.4083`** (`Boltz-2 -> Protenix Base`: **`99.02% R@1, 100.0% R@10, cos = 0.811, FVE = +0.6796`**; `Protenix -> Boltz-2`: `94.53% R@1, FVE = +0.6710`).
- **Anchor-count scaling (`ablation_anchor_scaling_brd4.json`):** At just `N = 512` anchors, `BlockRidge(Protenix Base + Boltz-2)` already reaches **`95.51% R@1, FVE = +0.254`** (and `88.87% R@1` at `N = 256` anchors), while conformer noise whitening eliminates the `N = 512` plain-Ridge double-descent dip (`45.1% -> 85.9% R@1`, `FVE -1.564 -> +0.189`).

---

## 2b. Bottleneck Diagnostics (VAE Decoder Ceiling + Nonlinear Mapping & Decoding)

- **Diagnostic 1 (`diag1_vae_decoder_ceiling.json`) – Direct `encode -> decode` round-trip (bypassing the stitcher completely):**
  - **Crystal references (`n=4`, mean max ZINC Tanimoto `0.40`):** `ChemMetric-v2` greedy `RT Tan = 0.580` (exact `1.00` on `2IOK`), `Vina -10.49 -> -9.22` (`-9.43` with `LC32`).
  - **Graph-search top hits (`stage3c_v32` `n=7`, `stage3b_twotier` `n=9`):** Tokenization is clean (`OOV = 0/7` and `1/9`, `>72 tok = 0/16`), yet **OOD fused/polycyclic distribution shift (`mean max ZINC Tan = 0.22–0.25`)** causes greedy round-trips to drop to `RT Tan = 0.235 / 0.209` and lose `~2.2 kcal/mol` Vina (`-10.45 -> -8.23` and `-10.48 -> -8.05`).
  - **Zero-oracle test-time Latent-Consistency Decoding (`LC32`: sample 32 decodes, pick `argmin ||E(x) - z||`)** immediately recovers `+0.34–0.47 kcal/mol` Vina (`-8.57 / -8.52`) and raises `RT Tan` (`0.235 -> 0.277`).
  - *Upgrade proven (`diag12_vae_v3_broad_eval.json`):* `ChemMetricSelfiesVAE-v3-Broad` (`hid=512, z=192, max_len=80`, 224,889 zero-leakage mols + 31,722 generic polycyclics + 2 randomized SMILES->SELFIES graph traversals/mol; `val_exact = 85.2%, val_tan = 0.918, noisy035_tan = 0.888` in 27 min on 1 V100) raised `LC32 RT Tan` on `stage3c_v32` (`0.277 -> 0.315`) and crystal refs (`0.489 -> 0.644`), and achieved **`R@1 = 100.00% (512/512 unseen)` with `BlockRidge` (`FVE = +0.407`)** and **`FVE = +0.4296, cos = 0.654, raw zero-gallery greedy DecTan = 0.2784 (p90 = 0.464, 1.8% atom-exact unseen reconstruction!), QED = 0.706, SA = 3.56`** with noise-whitened multi-model RBF Kernel Ridge!
- **Diagnostic 2 (`diag2_mapping_fve_norm_brd4.json`) – Mapping, Norm Shrinkage, Nonlinear Stitchers & Zero-Gallery `LC16` (BRD4, 512 unseen):**
  - **Exact-LOO RBF Kernel Ridge on noise-whitened `(Protenix Base + Boltz-2)`** broke the `0.40` FVE barrier: **`FVE = +0.4051, cos = 0.634, DecTan = 0.187`** (vs linear `BlockRidge` `+0.382 / 0.174`; a 2-layer conformer-noise-augmented Residual MLP overfit at `+0.153 / 0.168`).
  - **Norm shrinkage is NOT the main bottleneck:** Scaling predicted norms from `0.71 -> 1.17` barely changed greedy `DecTan` (`0.185 -> 0.178`) while lowering QED (`0.61 -> 0.53`).
  - **Zero-gallery `LC16` decoding** lifted raw stitched `DecTan` by **+25% for free** (`0.185 -> 0.231, p90 = 0.361, QED 0.612 -> 0.648`; ensemble `ens_scale1.30`: **`DecTan = 0.2364, p90 = 0.394`**).
- **Direction 3A (`pilot4a_nonlinear_gp_embed_{brd4,2p15}.json`) – Nonlinear RBF-GP-UCB Optimization Directly in `(Protenix Base + Boltz-2 Trunk)` Space (Zero Boltz-2 Diffusion):**
  - Exact-LOO RBF GP accuracy directly from protein-pocket embeddings: **BRD4** (`-Vina R² = +0.652`, `LE +0.828`, `PxC_res +0.788`, `BzC_res +0.831`, `QED +0.708`, `-SA +0.780`); **2P15** (`-Vina +0.515`, `LE +0.712`, `PxC_res +0.831`, `BzC_res +0.946`, `QED +0.741`, `-SA +0.789`).
  - **BRD4 (`100%` de novo):** `nonlin_gp_pareto_gal45_lc8` reached **`Vina = -9.308 (-11.228)`** avg (best), `SA = 3.04`, beating linear (`-8.984 (-11.107)`); **zero-gallery** `nonlin_gp_pareto_lc16_nogal` hit **`Vina = -9.072 (-9.517)`** avg (`QED = 0.655`) and compact `nonlin_gp_le_lc16_nogal` hit `HA = 21.8, Vina = -8.277 (-10.567), LE = 0.379 (0.459), QED = 0.699`.
  - **2P15 (`100%` de novo):** `nonlin_gp_pareto_gal45_lc8` hit **`Vina = -9.777 (-11.000), QED = 0.852, LE = 0.407 (0.479)`**; **zero-gallery** `nonlin_gp_pareto_lc16_nogal` hit **`Vina = -9.756 (-11.022), LE = 0.415 (0.472), 75% unique`**.
- **Direct Boltz-2 Trunk & Multi-Model Full Boltz-2 Verification (`boltz2_brd4_mm.json`, `n=14`):**
  - Zero-Vina, zero-diffusion `bz_B1_resContact_gal50` (steered solely by Boltz-2 trunk residualized contact) achieved **`ipSAE = 0.752 (0.873), ipTM = 0.923 (0.961), AffP = 0.408 (0.507), AffV = -0.078 (-0.319), held-out Vina = -9.05, QED = 0.802`**. Zero-gallery `bz_B3_pareto_w00` hit `ipSAE = 0.668, Vina = -9.92, QED = 0.904`.
- **Direction 3 Pilot 4 (`boltz2_p4_brd4_r1_v2.json`, `n=24` full Boltz-2 head-to-head using 64 zero-leakage Boltz-2 seed anchors):**
  - `A_linear_trunk_gal45_lc8` (trunk-only baseline): `ipSAE = 0.600 (0.737)`, `AffP = 0.316 (0.624)`, `AffV = -0.169 (-0.906)`, `Vina = -9.766 (-10.314)`.
  - **`B_linear_boltz2_gal45_lc8` (Boltz-2-guided linear):** **`AffP = 0.500 (0.622)`** (+58% over Arm A), **`AffV = -0.251 (-1.068)`**, `ipSAE = 0.592 (0.753)`, `Vina = -9.219 (-9.405)`.
  - `C_nonlin_gp_ucb_lc16_nogal` (**zero gallery**): `ipSAE = 0.611 (0.789)`, `AffP = 0.355 (0.518)`, `AffV = -0.148 (-0.428)`, `Vina = -9.604 (-10.107)`.
  - **`D_nonlin_gp_ucb_gal45_lc8` (nonlinear GP-UCB):** **`ipSAE = 0.736 (0.817)`** (`+0.136` avg over Arm A), **`ipTM = 0.922 (0.945)`**, **`Vina = -9.999 (-10.751)`**.
  - **Upgrading Pilot 4 to `ChemMetricSelfiesVAE-v3-Broad` (`boltz2_p4_brd4_r1_v3.json`, `23/24` ok full Boltz-2 head-to-head):**
    - `A_linear_trunk_gal45_lc8` (trunk-only baseline): `ipSAE = 0.528 (0.664)`, `ipTM = 0.854 (0.904)`, `AffP = 0.281 (0.539)`, `AffV = -0.098 (-0.733)`, `Vina = -9.726 (-10.160)`.
    - **`B_linear_boltz2_gal45_lc8` (Boltz-2-guided linear):** **`ipSAE = 0.679 (0.862)`** (`+0.151` avg / `+0.198` peak over `A`), **`ipTM = 0.899 (0.957)`**, **`AffP = 0.489 (0.642)`** (`+74%`), **`AffV = -0.422 (-0.733)`** (`-0.324` avg gain over `A`), **`Vina = -10.011 (-10.520)`**.
    - **`C_nonlin_gp_ucb_lc16_nogal` (ZERO GALLERY!):** **`ipSAE = 0.695 (0.844)`** (highest average `ipSAE` of all 4 arms with zero gallery, `+0.167` over `A`!), **`ipTM = 0.906 (0.954)`**, `AffP = 0.414 (0.637)`, `AffV = +0.041 (-0.661)`, `Vina = -9.828 (-10.114)`, top hits at **`QED = 0.880–0.885`**.
    - **`D_nonlin_gp_ucb_gal45_lc8` (nonlinear GP-UCB):** `ipSAE = 0.689 (0.843)`, `ipTM = 0.902 (0.955)`, **`AffP = 0.406 (0.768)`**, **`AffV = -0.296 (-0.872)`**, **`Vina = -9.837 (-10.984)`**; single joint champion hit achieves **`AffV = -0.872, AffP = 0.768, ipSAE = 0.843, ipTM = 0.955, Vina = -10.98, QED = 0.757`**.
  - **Pilot 4 Round 2 Active Closed-Loop Refinement (`boltz2_p4_brd4_r2_v3.json`, `23/24` ok, `N = 110` Boltz-2 seeds + elite-densified stitcher + `AffV`-prioritized GP-UCB + decoded-latent GP pre-ranking):**
    - **`R2_A_linear_boltz111_gal45`:** **`ipSAE = 0.812 (0.877)`** (`+0.284` avg over trunk-only `A`!), **`ipTM = 0.944 (0.965)`**, **`AffP = 0.591 (0.742)`** (`2.1×` trunk-only), `AffV = +0.024 (-0.599)`, **`Vina = -9.972 (-10.866)`**.
    - **`R2_B_gp_ucb111_nogal_lc16` (ZERO GALLERY!):** **`ipSAE = 0.725 (0.806)`**, **`ipTM = 0.915 (0.942)`**, **`AffP = 0.515 (0.655)`**, **`AffV = -0.334 (-0.834)`** (`-0.375` avg `AffV` gain over Round-1 zero-gallery!), `Vina = -9.525 (-10.273)`, top hit at **`QED = 0.863`**.
    - **`R2_C_gp_ucb111_gal35_lc12`:** **`ipSAE = 0.747 (0.913)`** (`ipTM = 0.974` peak at `QED = 0.923`, approaching crystal JQ1's `0.943 / 0.984`!), `AffP = 0.536 (0.693)`, `Vina = -9.340 (-9.834)`.
    - **`R2_D_hybrid_elite_gp_rerank` (Champion):** **`ipSAE = 0.724 (0.902)`**, **`ipTM = 0.916 (0.970)`**, **`AffP = 0.571 (0.771)`**, **`AffV = -0.385 (-0.885)`** (4/6 hits `AffV <= -0.573`, 5/6 hits `AffV <= -0.159`, all with **`QED = 0.800–0.896`**!), **`Vina = -9.763 (-10.124)`** (standout joint hit: **`ipSAE = 0.902, ipTM = 0.970, AffV = -0.597, AffP = 0.572, Vina = -9.91, QED = 0.880`**).
  - **Pilot 4 Round 3 Active Closed-Loop Refinement (`boltz2_p4_brd4_r3_v3.json`, `24/24` ok, `N = 133` Boltz-2 seeds + Reverse-Stitched Protein-Space GP Acquisition, `M_rev` unseen cos = `0.536`, `AffP LOO-R² = +0.457`):**
    - **`R3_A_hybrid_nogal_lc16` (ZERO GALLERY Champion!):** **`AffV = -0.760 (-1.603)`** (nearly 2× Round 2's `-0.385` and approaching crystal JQ1's `-1.885`; all 6 hits stronger than `-0.32`), **`AffP = 0.631 (0.806)`** (`2.25×` trunk-only), **`ipSAE = 0.733 (0.851)`**, **`ipTM = 0.919 (0.955)`**, **`Vina = -9.596 (-10.307)`**, `QED = 0.746–0.913` (standout hit: **`AffV = -1.210, AffP = 0.714, ipSAE = 0.851, ipTM = 0.955, Vina = -10.31, QED = 0.805`**; peak `AffV` hit: **`AffV = -1.603, AffP = 0.806, Vina = -9.80, QED = 0.746`**).
    - `R3_B_hybrid_gal20_lc16` (`w=0.20` gallery): `ipSAE = 0.739 (0.862)`, `AffP = 0.508 (0.702)`, `AffV = -0.119 (-0.987)`, `Vina = -9.452 (-9.931)` — removing the gallery (`R3_A` vs `R3_B`) boosted avg `AffV` by `-0.641` and `AffP` by `+0.123`!
    - **`R3_C_affv_basin_hunter_lc24` (ZERO GALLERY):** **`ipSAE = 0.779 (0.917)`**, **`ipTM = 0.932 (0.975)`**, **`AffP = 0.556 (0.828)`**, `AffV = -0.117 (-0.486)` (includes **`ipSAE = 0.917, ipTM = 0.975, AffV = -0.486, QED = 0.828`** and **`ipSAE = 0.889, AffP = 0.828, QED = 0.942`**).
    - **`R3_D_rev_stitch_gp_acq` (ZERO GALLERY, Reverse-Stitched `Y_vae -> U_mm -> gp_U`):** **`AffV = -0.430 (-1.323)`** (two hits `< -1.26`: **`-1.323` at `QED = 0.815`** and **`-1.262` at `AffP = 0.758`**), `AffP = 0.513 (0.758)`, `Vina = -9.369 (-9.803)`.
    - **Round 4 Convergence Check (`boltz2_p4_brd4_r4_v3.json`, `N = 157` seeds, `AffP LOO-R² = +0.515, -AffV = +0.409, ipSAE = +0.292`):** `R3_A`/`R3_D` locked onto the Round-3 optimum (`-1.603`, `-1.323`, `-1.210`), proving convergence in **3 rounds (`133` Boltz-2 calls)**; `R3_C` novel analogs averaged **`AffV = -0.757 (-1.210)`** (adding `-1.210`, `-1.097`, `-1.071` plus `R3_B` `-1.152`).
  - **Direction 3 Multi-Target Replication on `2P15` (`boltz2_p4_2p15_{r1,r2,r3}_v3.json`, 3 full rounds; crystal ref `ipSAE = 0.685, ipTM = 0.936, AffP = 0.621, AffV = -0.159`):**
    - `R1_A` (trunk-only, 0 seeds): `ipSAE = 0.350 (0.663)`, `AffP = 0.280 (0.414)`, `AffV = +0.616 (+0.064)`, `Vina = -11.33 (-11.74)`.
    - `R1_B` / `R1_C` (`N = 64` seeds): `R1_B` hit **`AffV = -0.037 (-0.853)`**, `AffP = 0.421`; zero-gallery `R1_C` hit **`ipSAE = 0.597 (0.815)`, `ipTM = 0.908 (0.963)`**, `Vina = -10.78 (-11.46)`, `QED = 0.793–0.902`.
    - **`R2_A` (`N = 88` seeds active loop):** **`ipSAE = 0.630 (0.770)`** (`+0.280` over trunk-only!), **`ipTM = 0.922 (0.955)`**, **`AffV = -0.237 (-1.101)`** (peak ~9× tighter IC50 than crystal!), **`Vina = -11.418 (-11.955)`**.
    - **`R3_D_rev_stitch_gp_acq` (ZERO GALLERY, `N = 112` seeds, `-AffV LOO-R² = +0.477`, Reverse-Stitch `Y_vae -> U_mm -> gp_U`):** **`AffV = -0.564 (-0.606)`** (ALL 4 hits `< -0.52`, averaging `-1.180` log-IC50 tighter than trunk-only and 3.5× tighter than crystal `-0.159`!), **`AffP = 0.470 (0.609)`**, **`Vina = -10.404 (-10.840)`** (joint hit: `AffV = -0.596, AffP = 0.609, ipSAE = 0.654, Vina = -10.84, QED = 0.735`). Zero-gallery `R3_C` (`-0.196`) and `R3_A` (`-0.132`) also beat gallery `R3_B` (`+0.165`) on `AffV`; 11/22 Round-3 hits beat crystal `AffV`.
- **Diagnostic 2B (`diag2b_anchor_selection_fve_vs_binders.json`) – Anchor Selection & Does Higher `FVE` Improve Binders? (`BRD4` + `2P15`, `VAE-v3-Broad`):**
  - **Anchor selection (`N = 128..1024`):** Binding-stratified anchors (`stratified_vina`) win at low budgets (`N = 256`: `94.14% / +0.186` on BRD4, `96.48% / +0.195` on 2P15 vs `contact_top` `87.5% / 86.7%`); `maxmin_diverse` reaches `100.00% R@1` at `N = 1,024` on both targets.
  - **Controlled `FVE` ladder -> downstream de novo binders:** Raising `FVE` (`+0.25 -> +0.43` on BRD4; `+0.27 -> +0.45` on 2P15) via multi-model `BlockRidge` + RBF Kernel Ridge **5–6× increases atom-exact unseen reconstruction** (`0.20–0.39% -> 1.76–1.95%`) and strongly improves **multi-objective chemical fidelity** (`QED` jumps `0.374 -> 0.656` on BRD4 and `0.696 -> 0.895` on 2P15 while keeping strong `-9.9 to -10.7` Vina), whereas raw single-metric Vina saturates early (`FVE ~ 0.30`).
  - **Overall 3-direction bottleneck ranking:** (1) **Direction 3 (closed-loop Boltz-2 embedding optimization)** is the largest driver of peak `ipSAE` & `AffV` (`+0.25–0.28` avg `ipSAE`, `-0.38 to -0.65` avg `AffV` across both BRD4 and 2P15); (2) **Direction 1 (`VAE-v3-Broad` + `LC16`)** drives chemical quality, `+50–60%` zero-gallery `DecTan`, and eliminates gallery dependence; (3) **Direction 2 (multi-model `FVE` + stratified anchors)** preserves multi-objective trade-offs (`QED`, `LE`) and cuts anchor count (`N = 256 -> 94–96.5% R@1`).

---

## 3. Multi-Target Replication (Pilot 1 Alignment on 512 Unseen Scaffolds)

| Target | `VAE-v2` (`PX-Champ`) R@1 / FVE / DecTan | `VAE-v3-Broad` (`PX-Champ`) R@1 / FVE / DecTan / Exact | `VAE-v3-Broad` (`MM-Champ`: Protenix+Boltz2) |
| --- | ---: | ---: | ---: |
| **BRD4 (`3MXF`)** | `96.09% / +0.339 / 0.168` | **`99.02% / +0.366 / 0.253` (`9/512` exact)** | **`100.00% (512/512) / +0.420 / 0.282` (`10/512` exact)** |
| **2P15** | `98.83% / +0.351 / 0.176` | **`99.41% / +0.379 / 0.243` (`2/512` exact)** | **`100.00% (512/512) / +0.444 / 0.287` (`p90=0.500`, `6/512` exact)** |
| **3ZME** | `96.29% / +0.342 / 0.173` | **`98.83% / +0.367 / 0.254` (`4/512` exact)** | – |
| **2IOK** | `97.27% / +0.348 / 0.176` | **`99.22% / +0.376 / 0.251` (`2/512` exact)** | – |
| **3A2I** | `97.85% / +0.344 / 0.167` | **`99.41% / +0.372 / 0.248` (`5/512` exact)** | – |
| **2V3D** (`n_cycle=2`) | `97.46% / +0.356 / 0.176` | **`98.83% / +0.386 / 0.256` (`6/512` exact)** | – |
| **5L2M** (`n_cycle=2`) | `97.46% / +0.356 / 0.177` | **`98.83% / +0.383 / 0.252` (`4/512` exact)** | – |
| **4ZZN** (`n_cycle=2`) | `98.44% / +0.348 / 0.169` | **`99.02% / +0.376 / 0.249` (`5/512` exact)** | – |

- Upgrading from `VAE-v2` to `ChemMetricSelfiesVAE-v3-Broad` (`pilot1_multitarget_v3_broad.json`) improves **all 8/8 DBMol targets** monotonically: **`98.83%–99.41%` single-model R@1**, **`100.00%` multi-model R@1 on both BRD4 and 2P15**, **+45% to +56%** raw zero-gallery greedy `DecTan`, `QED 0.62 -> 0.71`, and `2–10/512` atom-exact unseen scaffold reconstructions across all 8 protein families.
- **Unified Zero-Gallery `VAE-v3-Broad` De Novo Benchmark (`pilot2_v3_unified_*.json`, `100%` de novo, zero Boltz-2, 8/8 DBMol targets):** With `VAE-v3-Broad` + zero-oracle `LC16`, zero-gallery decoding beats light-gallery (`w=0.35`) across all 8 targets on Vina, SA, and uniqueness: **BRD4** `B2_nogal` `-9.51 (-9.97), LE 0.385 (0.506), QED 0.747, SA 2.82`; **2P15** zero-Vina `B1_nogal` `-9.65 (-12.01)` & `B3_gp_nogal` `-9.62, LE 0.481, QED 0.873, SA 2.41`; **3ZME** `B2_nogal` `-8.42 (-9.38), SA 2.67`; **2IOK** `B2_nogal` `-11.15 (-13.25)`; **3A2I** `B2_nogal` `-12.10 (-14.59), LE 0.441, QED 0.701, SA 3.03`; **2V3D** `B2_nogal` `-9.08 (-9.68), LE 0.361, QED 0.836, SA 2.40`; **5L2M** `B2_nogal` **`-12.87 (-14.06)`** (`-4.31` kcal/mol avg over prior `-8.56`!, Protenix-space `-Vina GP LOO-R² = +0.905`); **4ZZN** zero-Vina `B1_nogal` `-8.76 (-9.95)` & `B2_nogal` `-9.12 (-10.08), SA 2.46` (`B3_pareto_direct` `-10.96`, `LE_local_wip` `LE = 0.405 (0.584)`).

- **`3A2I` Pilot 2 De Novo Highlights (`100%` de novo, zero leakage):**
  - Zero-Vina `B1_px_only_direct_w00`: **`Vina = -9.467 (-12.274)`** (`+3.34` avg / `+3.70` best over prior `-6.132 (-8.571)`).
  - Compact `LE_pocket_gal_w45_k1` / `LE_local_wip_w00` / `LE_global_direct_w00`: **`Vina = -11.129 (-11.738), QED = 0.844`**; **`Vina = -10.255 (-12.544), LE = 0.468 (0.594), 100% unique`**; and **`-12.685` peak Vina**.

- **`2IOK` Pilot 2 De Novo Highlights (zero leakage, `100%` de novo):**
  - Zero-Vina `B1_px_only_direct_w00` / `B1_px_only_gal_w45_k1`: **`Vina = -9.141 (-11.627)` / `-9.671 (-11.337)`** (+3.55 to +4.08 kcal/mol over `ctrl_vae_prior` `-5.590 (-8.464)`!).
  - Pocket-anchor `B3_pareto_pocket_w45_k1`: **`Vina = -10.263 (-11.763)`** (`100%` de novo, beating 16k library retrieval `-8.687 (-10.418)` by `+1.58` avg / `+1.35` best).
  - Compact `LE_local_wip_w00` / `LE_global_gal_w50_k4`: **`LE = 0.475 (0.699)`** at `19.0` heavy atoms (`Vina -8.749 (-11.472)`) and **`Vina = -9.546 (-11.312)`, `QED = 0.763`**.

---

## 4. Independent Held-Out Boltz-2 Verification Across ALL 8/8 DBMol Targets (`avg (best)`, Zero Boltz-2 Supervision)

### BRD4 (67 candidates across Wave 1 + LE-Compact Wave 2)
| Method (Zero Boltz-2 Supervision) | n | Boltz-2 ipSAE | Boltz-2 ipTM | Boltz-2 AffP | Boltz-2 AffV (lower = tighter) | Vina (kcal/mol) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_crystal_jq1` (reference) | 1 | `0.943 (0.943)` | `0.984 (0.984)` | `0.989 (0.989)` | `-1.885 (-1.885)` | – |
| **`tiny_arm_A1_pairformer_halluc_pocket`** (zero Vina) | 3 | `0.647 (0.831)` | `0.886 (0.950)` | `0.449 (0.576)` | **`-0.364 (-1.467)`** | `-7.308 (-7.366)` |
| **`le_LE_local_wip_w00`** (`LocalWIP` + LE) | 3 | `0.549 (0.778)` | `0.847 (0.932)` | `0.397 (0.522)` | **`-0.413 (-1.346)`** | **`-10.381 (-10.810)`** |
| **`v2_B1_px_only_gal_w45_k1`** (zero Vina) | 1 | `0.743 (0.743)` | `0.925 (0.925)` | `0.645 (0.645)` | **`-0.757 (-0.757)`** | `-9.230 (-9.230)` |
| `v2_B3_pareto_gal_w50_k4` | 2 | `0.552 (0.646)` | `0.863 (0.890)` | `0.461 (0.513)` | `-0.538 (-0.670)` | `-10.594 (-11.516)` |
| `v2_B3_pareto_gal_w65_k1` | 2 | **`0.862 (0.901)`** | **`0.960 (0.972)`** | `0.491 (0.686)` | `-0.028 (-0.159)` | `-10.172 (-10.363)` |
| `le_LE_global_gal_w50_k4` | 3 | `0.721 (0.838)` | `0.912 (0.949)` | `0.319 (0.479)` | `+0.530 (+0.462)` | `-8.736 (-9.172)` |
| `base_ctrl_vae_prior` (control) | 3 | `0.704 (0.954)` | `0.904 (0.986)` | `0.562 (0.852)` | `+0.158 (-0.007)` | `-7.463 (-7.513)` |
| `base_ctrl_shuffled_stitch` (null stitch) | 2 | `0.805 (0.812)` | `0.941 (0.943)` | `0.256 (0.299)` | `+0.233 (+0.231)` | `-7.130 (-7.220)` |

### 2P15 (22 candidates)
- Crystal reference `ref_crystal_2p15`: `ipSAE = 0.685`, `ipTM = 0.936`, `AffP = 0.621`, `AffV = -0.159`.
- `p3_elite_pareto_2p15`: **`AffV = +0.296 (-0.626)`**, **`Vina = -11.636 (-12.415)`**, `QED = 0.69–0.70` (two de novo hits beat crystal `AffV`).
- `v2_B1_px_only_direct_w00` (**zero Vina, zero Boltz-2**): **`AffV = +0.489 (-0.217)`** (beats crystal!), `ipSAE = 0.558 (0.658)`, `Vina = -10.584 (-11.487)`.
- `v2_B3_pareto_gal_w50_k4`: **`ipSAE = 0.524 (0.696)`, `ipTM = 0.886 (0.938)`** (beats crystal!), `Vina = -11.142 (-11.537)`, `QED = 0.703`.
- Controls (`ctrl_vae_prior`, `ctrl_shuffled`): `AffV >= +0.264`.

### 3ZME (21 candidates)
- Crystal reference `ref_crystal_3zme`: `ipSAE = 0.593`, `ipTM = 0.914`, `AffP = 0.219`, `AffV = +1.028`.
- `v2_B3_pareto_gal_w50_k4`: **`AffV = +0.257 (-0.094)`** (1.12 log-IC50 tighter than crystal), plus a joint hit beating crystal on every metric (`ipSAE = 0.659`, `ipTM = 0.929`, `AffP = 0.516`, `AffV = +0.590`, `Vina = -8.67`, `QED = 0.737`).
- `le_LE_local_wip_w00`: **`ipSAE = 0.624 (0.731)`, `ipTM = 0.923 (0.945)`** (beats crystal on both average and best).

### 2IOK (19 candidates)
- Crystal reference `ref_crystal_2iok`: `ipSAE = 0.188`, `ipTM = 0.733`, `AffP = 0.200`, `AffV = +0.521`.
- `v2_B3_pareto_gal_w50_k4`: **`AffV = +0.001 (-0.146)`** (`0.67` log-IC50 tighter than crystal), `ipSAE = 0.326`, `ipTM = 0.828`, `AffP = 0.337`, `Vina = -10.96`, `QED = 0.799` (beats crystal on every metric).
- `le_LE_local_wip_w00`: **`ipSAE = 0.506 (0.749)`, `ipTM = 0.869 (0.948)`, `AffP = 0.389 (0.456)`, `Vina = -10.325 (-11.472)`** (4× crystal `ipSAE`).
- Zero-Vina `v2_B1_px_only_direct_w00`: **`AffV = +0.515 (+0.247)`** (beats crystal on both avg and best with zero Vina and zero Boltz-2!), `Vina = -10.722 (-11.627)`. Controls: `AffV = +0.980–1.017`.

### 3A2I (19 candidates, 18 ok)
- Crystal reference `ref_crystal_3a2i`: `ipSAE = 0.831`, `ipTM = 0.969`, `AffP = 0.696`, `AffV = +0.812`, `QED = 0.489`.
- Zero-Vina `v2_B1_px_only_direct_w00`: **`ipSAE = 0.681 (0.783)`, `ipTM = 0.935 (0.959)`, `AffP = 0.607 (0.740)`** (beats crystal!), **`AffV = +0.692 (+0.456)`** (beats crystal!), **`Vina = -11.854 (-12.274)`**.
- `v2_B3_pareto_gal_w50_k4`: **`AffV = +0.340 (+0.180)`** (`0.63` log-IC50 tighter than crystal), `ipSAE = 0.542 (0.701)`, **`Vina = -12.253 (-12.338)`**.
- `le_LE_local_wip_w00`: `ipSAE = 0.666 (0.726)`, `ipTM = 0.931 (0.945)`, `Vina = -11.184 (-12.544)`.
- Controls note (transparent): `v2_ctrl_vae_prior` had two sulfur-containing hits with strong Boltz-2 `AffV = -0.072 / -0.052` (though weak Vina `-8.44 / -8.48` vs `-12.34` for stitched hits, and lower `AffP` than zero-Vina `B1`).

### 5L2M (26 candidates, 24 ok)
- Crystal reference `ref_crystal_5l2m` (493 residues, single-sequence `msa: empty`): `ipSAE = 0.022`, `ipTM = 0.362`, `AffP = 0.546`, `AffV = +0.643`.
- **Zero-gallery `v3_B3_gp_ucb_nogal_lc16` (`VAE-v3-Broad`):** **`AffV = -0.725 (-0.880)`** (`1.52` log-IC50 tighter than crystal!), **`AffP = 0.676 (0.702)`**, `ipSAE = 0.025 (0.026)`, `ipTM = 0.397 (0.399)`, **`Vina = -13.666 (-13.816)`**.
- `le_LE_local_wip_w00`: **`AffV = +0.175 (-0.802)`**, **`AffP = 0.697 (0.738)`**, `ipSAE = 0.024 (0.034)`, `Vina = -10.749 (-10.895)`.
- `v2_B3_pareto_gal_w50_k4`: **`AffV = -0.170 (-0.282)`**, **`ipSAE = 0.030 (0.045)`** (2× crystal), **`ipTM = 0.415 (0.517)`**, `Vina = -11.508 (-11.784)`, `QED = 0.634–0.767`.
- Zero-Vina `v2_B1_px_only_direct` / `gal_w45`: **`AffV = +0.211 (-0.304)`**, **`ipSAE = 0.031 (0.044)`** (beats both crystal and controls `+0.673 / +0.522` with zero Vina and zero Boltz-2).

### 2V3D (20 candidates, 20 ok)
- Crystal reference `ref_crystal_2v3d`: `ipSAE = 0.110`, `ipTM = 0.830`, `AffP = 0.485`, `AffV = +1.106`, `QED = 0.465`.
- **Zero-gallery `v3_B3_gp_ucb_nogal_lc16` (`VAE-v3-Broad`):** **`ipSAE = 0.159`**, **`ipTM = 0.859`** (beats crystal on both interface metrics!), **`AffV = +1.018`** (beats crystal!), `Vina = -9.498`, **`QED = 0.778`**.
- `le_LE_global_gal_w50_k4`: **`AffV = -0.085 (-0.695)`** (`1.80` log-IC50 tighter than crystal, beating both controls `+0.791 / +0.325`), **`AffP = 0.412 (0.535)`**, `Vina = -8.821 (-9.509)`, **`QED = 0.881`**.
- `v2_B3_pareto_gal_w50_k4`: **`AffV = +0.114 (-0.114)`**, `AffP = 0.370 (0.518)`, `Vina = -9.365 (-9.996)`, `QED = 0.775–0.806`. Zero-Vina `v2_B1_px_only_gal_w45`: **`AffV = +0.301 (+0.106)`**.

### 4ZZN (23 candidates, 23 ok)
- Crystal reference `ref_crystal_4zzn`: `ipSAE = 0.861`, `ipTM = 0.980`, `AffP = 0.792`, `AffV = -0.719`, `QED = 0.761`. Controls: `ctrl_prior` `AffP = 0.091, AffV = +0.894 (+0.616)`, `ctrl_shuffled` `AffP = 0.180, AffV = +0.396`.
- **Zero-gallery `v3_B2_linear_pareto_nogal_lc16` (`VAE-v3-Broad`):** **`AffP = 0.317 (0.514)`** (`3.5×` prior), **`AffV = +0.639 (-0.557)`** (peak within `0.16` log units of crystal `-0.719` at `QED = 0.790`), `Vina = -9.950 (-10.075)`.
- **Zero-gallery `v3_B3_gp_ucb_nogal_lc16` (`VAE-v3-Broad`):** **`ipSAE = 0.395 (0.600)`, `ipTM = 0.867 (0.930)`** (best de novo interface), `AffP = 0.212 (0.290)`, `Vina = -8.910 (-9.183)`.
- Zero-Vina `v2_B1_px_only_direct_w00`: **`AffV = +0.164 (-0.322)`** (`-0.73` avg / `-0.94` peak tighter than prior with zero Vina and zero Boltz-2), `Vina = -9.383 (-9.579)`.

---

## 5. Starting-Point Convergence (`C25` vs Random Starts), Cross-Pocket Specificity & Objective Sensitivity

- **5-Target Unified Convergence Study (`reachability_convergence_v3_all5.json`, `VAE-v3-Broad`, zero gallery):** Starting from the **exact same 21 weak molecules (`C25` linear carbon chain + 20 unrelated unseen random molecules, `latCos = -0.05, pwTan = 0.137`)**:
  - **Starting-point independence:** Across all 5 targets and all 4 BRD4 objectives, latent cosine converges from **`-0.05 -> +1.000`** (`C25 <-> Random` latent cosine = **`+1.000`** on every run; `C25` converges into the same aromatic functionalized scaffold family as random drug-like starts, with `C25 <-> Random` Tanimoto `0.681` on BRD4, `0.505` on 2P15, `0.494` on 3ZME, `0.364` on 2IOK).
  - **Cross-pocket pharmacophore specificity (`2.88×` ratio):** Mean within-pocket pairwise Tanimoto is **`0.454`** vs between-pocket Tanimoto **`0.157`** across 5 targets from identical starts: **BRD4** (`100%` arom, `0%` het, `100%` amide, `71%` halo, `Vina -8.64 (-9.83)`), **2P15** (`100%` arom, `0%` het, `86%` amide, `100%` halo, `Vina -9.60 (-9.72)`), **3ZME** (`100%` arom, `86%` het, `95%` amide, `100%` halo, `Vina -8.30 (-8.93)`), **2IOK** (`100%` arom, `0%` het, `100%` amide, `0%` halo, `Vina -11.13 (-12.89)`), **3A2I** (`100%` arom, `0%` het, `90%` amide, `90%` halo, `Vina -12.55 (-13.67)`).
  - **Objective sensitivity inside BRD4:** Changing only the objective on the same pocket & starts shifts the converged distribution dramatically (`cross-objective Tanimoto = 0.102–0.156`): `px_contact_only` (`57%` het, `Vina -7.69 (-8.96)`), `vina_only` (`5%` halo, `Vina -10.13 (-10.13)`), `le_qed_compact` (`pwTan = 1.000`, collapses to small high-LE fragment at `Vina -4.92`), vs balanced `joint_pareto` (`Vina -8.64 (-9.83)`).

---

## Directory Layout
- `scripts/` – Corpus preparation, VAE training, Protenix/Boltz-2 trunk extraction, stitching ablations, Pilot 2/3 generation, and independent Boltz-2 evaluation scripts.
- `results/` – Machine-readable JSON outputs from all completed DTU HPC runs (lightweight metadata & metrics only; large `.npz` / `.pt` artifacts remain on DTU HPC `/work3/s224177/stitching_mol_20261219/`).
