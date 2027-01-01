# Gradient Stitching — Final Unified Method Lock-Down Specification (2027-01-01)

**Status:** **LOCKED — SINGLE UNIFIED METHOD (`GS-1hZUL63`)** across all 8 aligned thesis targets (**`40/40` 5-seed runs `S0–S4` complete + `40/40` co-folded GNINA**, audited independently by `Unification & XProt Mechanism Theorist` and `Adversarial Oral Exam Examiner & Statistical Auditor`).  
**Codebase:** Branch `gradient-stitching`, primary runner [`grad_stitch_m2_lab.py`](scripts/grad_stitch_m2_lab.py), DBMol/GraphSearch parity evaluator [`eval_dbmol_parity.py`](scripts/eval_dbmol_parity.py), zero-hand-copy aggregator [`compile_master_results.py`](scripts/compile_master_results.py).

---

## 1. Final Locked Single Unified Architecture — `GS-1hZUL63`

Canonical arm: **`M2_1hZUL63_RawDual_1s_small_preOnly`** (`--rounds 17 --per-round 10 --n-cold 30 --propose-mode screen --n-cands-screen 40`).  
Replaces the earlier two-method split (`GS-1hZ` vs. `GS-1hZScr`) with **one single, hook-free, PCA-free pipeline** combining two cleanly separated stages:

### Stage 1: Frozen `preOnly` 1-Hop Gradient Pullback (`W_z2g`, `1s`) + Voronoi Decoding ($K = 40$)
- **Latent space:** Raw generative molecular latent $z \in \mathbb{R}^{d_z}$ (`COATI` 256-D default; verified unchanged on `CDDD` 512-D GRU & `LOL-BO` 256-D SELFIES VAE). **Zero PCA, zero whitening, zero CCA.**
- **Bridge fit (frozen `preOnly`):** Closed-form blockwise dual ridge regression $W_{z \to G} = [W_1^\top,\dots,W_5^\top]^\top$ mapping $N \le 1{,}500$ pre-folded random drug-like anchors directly into Boltz-2's 5 post-diffusion readout blocks (`z_conf_pl`, `z_conf_lp`, `s_conf_lig`, `g1_pre`, `g2_pre`), selecting per-block $\lambda_b^\star$ by exact analytical LOOCV subject to the **$N$-invariant spectral condition-number floor**:
  $$\lambda_b \;\ge\; \lambda_{\mathrm{floor}} := \max\!\big(1.0\,\mathrm{tr}_m,\; 0.01\,\mu_{\max}(K)\big) \qquad \Longrightarrow \qquad \kappa(K + \lambda_b I) \le 101.$$
  This cuts dead-subspace adjoint noise $41\times$ overall (`26.9% -> 0.66%`) and $48\times$ on `g2_pre` (`94.7% -> 1.96%`) with zero forward accuracy loss (`0.6402 -> 0.6401`) and bit-for-bit invariance on well-conditioned decoders (`CDDD`, `LOL-BO`).
- **Single-step exact-anchor pullback (`1s`):** At each round, evaluate Boltz-2's frozen differentiable readout heads directly at the **true** folded readout $G_{\mathrm{true}}(c_a)$ of up to $K_{\mathrm{anc}} = 8$ diverse top molecules ($T \le 0.65$) and pull back in one step:
  $$g_z(c_a) = W_{z \to G}^\top \nabla_G L_{\mathrm{head}}\!\big(G_{\mathrm{true}}(c_a)\big).$$
  Keeping $W_{z \to G}$ frozen (`preOnly`) preserves full-rank isotropic conditioning ($\kappa \le 101$) and zero-refit multi-objective switching (`balanced`, `affinity`, `interface`).
- **Voronoi decoding ($K = 40$):** Multi-scale proposals along `"small"` steps $\alpha \in \{0.20, 0.45, 0.75\}$ (`s_z = 0.25 E[||z||]`, clamped to 5th–95th percentile latent norm shell) decoded via covariance-matched perturbations ($\Sigma_{\mathrm{bank}}^{1/2}$) to $K = 40$ valid, PAINS/Brenk-clean, novel, diverse ($T \le 0.85$) candidates.

### Stage 2: Online 4-Component Dual Ridge Evaluator on Native Pairformer Final Layer (`L63`)
- **Zero intermediate hooks, zero $W_{U \to G}$, zero readout-head screen call, zero diffusion during screening:** Extracts only Boltz-2's native final Pairformer layer (`L63`, `recycling_steps=0`, `skip_run_structure=True`, `max_msa_seqs=1024`), pooling pocket-ligand pair mean/max, pocket single, ligand single mean/max, and distogram contact mean into 4 RMS-standardized views ($u^{(63)} \in \mathbb{R}^{640P + 769}$).
- **Online dual-ridge refit (`<20 ms` CPU):** Pools pre-anchors and online folded molecules $\mathcal{T}_r = \mathcal{D}_{\mathrm{pre}} \cup \mathcal{D}_{\mathrm{online}}^{(<r)}$, forms double-centered linear Gram matrix $K_c = H U_{\mathrm{tr}} U_{\mathrm{tr}}^\top H$, and fits **4 exact downstream 3D log-components** (`ipSAE_pkt`, `aff_prob`, sigmoid-scaled `-aff_val`, and `pkt_occ/0.50`) with per-component analytical LOOCV penalties $\lambda_c^\star$, plus analytical RDKit `QED`/`SA` terms.
- **Selection:** Picks the top $m = 10$ diverse ($T \le 0.80$) candidates for full 3D Boltz-2 folding (`rec=3, steps=25`), extracts their `L63` trunks, and appends them to $\mathcal{D}_{\mathrm{online}}$ (curing local elite-basin covariate shift while keeping Stage 1's $W_{z \to G}$ stationary).
- **Optional low-budget prior (`XProt`, `M2_1hZUL63_XProt_1s_small_preOnly`):** Two-regime Empirical-Bayes transfer in Stage 1 from already-folded unrelated proteins — Regime A spectrally adaptive residual-prior ridge ($W_b = \gamma_b^\star W_{\mathrm{prior}}^{(b)} + \Delta W_b$) on coordinate-aligned blocks 3–5, and Regime B anisotropic covariance preconditioner ($P_\alpha = ((1-\alpha)I + \alpha \Sigma_{\mathrm{prior}})^{1/2}$) on pocket-specific blocks 1–2. Reduces target-specific pre-anchors $7.5\times$ (`N_T = 200` vs. `1,500`, `400` total target folds).
- **Black-box zero-trunk fallback:** If a future co-folder exposes no final trunk representation, `1hZKRR` (same online 4-component dual ridge on ligand-only RBF-$z$ + Tanimoto-FP kernel) or `GS-1hZ` (frozen $W_{z\to G}$ linear head screen) runs completely trunk-free.

---

## 2. Exact Canonical CLI Invocation

```bash
# Locked unified method (GS-1hZUL63) — standard N=1,500 target bank:
python grad_stitch_m2_lab.py \
  --target <target> \
  --trunks-pt <l63_trunks_1500.pt> \
  --post-anchors-dir <anchors_1500_dir> \
  --max-pre-anchors 1500 \
  --objective balanced \
  --rounds 17 --per-round 10 --n-cold 30 \
  --seed <0|1|2|3|4> \
  --propose-mode screen --n-cands-screen 40 \
  --arms M2_1hZUL63_RawDual_1s_small_preOnly

# Optional low-budget cross-protein prior mode (7.5x fewer target pre-anchors):
# Add --max-pre-anchors 200 --xprot-source-dirs <other_protein_anchor_dirs...> \
#     --arms M2_1hZUL63_XProt_1s_small_preOnly
```

---

## 3. Verified 40/40 Five-Seed Benchmark & Paired Unification Evidence (`results_master_20270101.json`)

All parity scores use **corrected 3-seed Boltz-2+MSA** (`bz3s_ipsae`) averaged with pocket-filtered **Protenix (`PX_pkt`)**, **Chai-1 (`Chai_pkt`)**, and **OpenFold-3 (`OF3_pkt`)** (`m4_pkt`; global `m4_global` co-reported) on **Top-5 diverse (`T < 0.65`)** molecules across all 8 aligned targets (`2P15, 3ZME, 4ZZN, 2IOK` DBMol resolved + `21ER, 9O0Z, 9THT, 36EN` post-cutoff) $\times$ 5 seeds (`S0–S4`, `200` molecules):

- **40/40 `GS-1hZUL63`:** **`m4_pkt = 0.557`** (40-block CI `[0.513, 0.599]`, `m4_global = 0.616`; DBMol-4 `0.608`, Post-4 `0.506`; Top-3 `0.560`), `BZ3s = 0.692`, `PX_pkt = 0.517`, `Chai_pkt = 0.566`, `OF3_pkt = 0.452`, **`PB75 = 99.0%`** (`198/200`), `MMFF94 = 21.9` median (`23.4` mean), `cfCNN = 0.880`, `Vina = -9.14` (`40/40` GNINA), `CentA = 2.81 Å` (`0.87 Å` DBMol-4), `BCov_3.5A = 0.296`, `AF3 Succ = 99.0%`, `QED = 0.66`, `SA = 2.92`, `Div = 0.621`.
- **vs. External Baselines (8 targets, exact `m4_pkt` parity, two-sided sign-flip permutation $p$):**
  - **Co-Crystal Ref (`0.662`):** `GS-1hZUL63` recovers `84.2%` overall (`92.5%` on DBMol-4) and exceeds co-crystal on `9O0Z` (`0.584 vs 0.533`) and `3ZME` (`0.620 vs 0.514`).
  - **`Clean-v5.3` (`GraphSearchV2`, 32/32 4-seed `S0–S3`, `0` pre-anchors, 3 co-folders online `BZ+PX+OF3`):** `0.557` (5s) vs `0.540` (4s); exact `S0–S3` 32/32 paired parity `0.560 vs 0.540` ($\Delta = +0.020$, 95% CI `[-0.026, +0.068]`, `18/32` blocks, `5/8` targets, $p = 0.445$ — **honest parity**, with `GS-1hZUL63` leading mutually unseen `Chai_pkt` `0.566 vs 0.548`, `PB75` `99.0% vs 93.2%`, `cfCNN` `0.880 vs 0.819`, `BCov_3.5A` `0.296 vs 0.267`, while `Clean-v5.3` requires `0` pre-anchors and leads `QED` `0.77 vs 0.66`).
  - **`SynFormer` (`0.406`, #1 DBMol Table 1 baseline, given crystal ligand `ref_sim = 0.474`):** `GS-1hZUL63` wins **`7/8`** (`+0.151`, **`p = 0.0234`**).
  - **`DiffSBDD` (`0.316`, 3D holo-pocket diffusion):** `GS-1hZUL63` wins **`8/8`** (`+0.241`, **`p = 0.0078`**).
  - **`DeFoG_Uncond` (`0.279`, unconditional 2D graph diffusion):** `GS-1hZUL63` wins **`8/8`** (`+0.278`, **`p = 0.0078`**).
- **Paired Candidate-Evaluator Unification Ablations:**
  - **`1hZUL63` vs. `1hZKRR` (ligand-only nonlinear KRR):** On deep steric DBMol-4 pockets (`6` paired blocks across `4` targets), `1hZUL63` wins `5/6` by **`+0.136` `m4_pkt`** (`0.634 vs 0.498`, 95% CI `[+0.032, +0.236]`, `p = 0.125`; `m4_global +0.139`, `p = 0.0625`), with unseen `PX_pkt` (`+0.145`) and `OF3_pkt` (`+0.187`) gaps $1.8\times$–$2.3\times$ larger than Boltz-2 (`+0.081`) — textbook ligand-only Goodharting. Pooled across all 14 blocks (`8` targets), `0.563 vs 0.523` (`+0.040`, `p = 0.378`; `8`-target macro `0.581 vs 0.520`, `p = 0.219`) because `1hZKRR` matches/edges on open/bimodal Post-4 (`36EN s=1`).
  - **`1hZUL63` (online) vs. `1hZUL63Pre` (frozen `L63`, 11 blocks, 7 targets, no `4ZZN`):** Asymmetric OOD tail-risk protection (`m4_global 0.608 vs 0.559`, `+0.049`, 95% CI `[+0.002, +0.099]`, `p = 0.0869`; `m4_pkt 0.548 vs 0.506`, `+0.042`, `p = 0.194`, `PB75 +7.3%`): tiny `-0.01` to `-0.03` losses on well-covered runs versus `+0.08` to `+0.21` rescues on `9THT/9O0Z/2IOK/3ZME`.
- **4-Target `XProt` Reuse (`N_T = 200` and `N_T = 500`, `GS-1hZUL63` Post-4 `s=0`):**
  - At **`N_T = 200` (`7.5×` fewer target pre-anchors):** Sweeps **`4/4`** targets over `N_T = 200 RawDual` (`0.475 -> 0.567` `m4_pkt`, **`+0.091`**; `21ER +0.034`, `9O0Z +0.096`, `9THT +0.090`, `36EN +0.145`), matching **`99.8%`** of full `N_T = 1,500` target-only (`0.568`) and curing `36EN`'s decoy collapse (`0.310 -> 0.477`, `CentA 15.74 -> 4.66 Å`, `pxOcc 15% -> 69%`).
  - At **`N_T = 500` (`3×` fewer target pre-anchors):** Exact Empirical-Bayes bias–variance crossover (`4`-target tie `0.506 vs 0.506`): clean unimodal targets favor target-only `RawDual` (`21ER 0.724 vs 0.670`, `9O0Z 0.545 vs 0.527`), whereas `XProt` still wins `2/2` bimodal targets (`9THT 0.478 vs 0.427`, `36EN 0.349 vs 0.326`).
- **Live 5-Oracle Anchor Convergence Past `1,500`:** Bimodal targets (`9THT N=3,000: 0.529`, `36EN N=3,000/4,500: 0.499/0.422`) and trunk-free `21ER GS-1hZ` (2-seed `0.772 -> 0.748`) saturate by `N = 1,500`. On unified `21ER GS-1hZUL63`, doubling `1,500 -> 3,000` yields a modest 2-seed lift (`m4_pkt 0.656 -> 0.703`, `m4_global 0.719 -> 0.758`, halving seed SD via `s1 0.550 -> 0.668` vs `s0 0.762 -> 0.738`), confirming `N = 1,500` captures `~93–95%` of `N = 3,000` at half the pre-anchor cost.

---

## 4. Explicitly Eliminated Components (Falsified Empirically & Theoretically)

1. **Old two-method split (`GS-1hZScr`: `ML3` hooks `L21/L42/L63` + `W_u2g` + readout-head screen):** Eliminated — high-D `W_u2g` estimation variance, second-order Jensen distortion through nonlinear heads, model-specific intermediate hooks, missing `pkt_occ`, and open-pocket regression (`21ER 0.667`, `9O0Z 0.611`).
2. **24-step inner ascent (`msSat` / `msBS` / `msMP` / `msDM`):** Eliminated (`5` inner hyperparameters cut). Post-cliff-fix, `ms_active_end = 1.000` on `100%` of runs (saturation gate never fires), CPU `B4` `dir_spearman` degrades (`0.518 -> 0.489`, `p = 0.029`), live `1s` wins `17/23` cliff-fixed paired runs (`p_W = 0.035`), and `1s` with Pairformer screening beats `msSat` `11/14` (`p = 0.031`).
3. **2-Hop gradient pullback (`raw2hZ` / `raw2h`):** Eliminated by Data Processing Inequality (Theorem 3A: `1hZ_fix > raw2hZ_fix` on all 3 objectives; live zero-screen `3ZME direct` `0.660 vs 0.596`) and hidden `26.5%–41.6%` cliff leak in `W_z2u_raw`.
4. **Pairformer backpropagation (`bpL21` / `bpML3`):** Eliminated (`0.579` vs. `GS-1hZ 0.624` across 5p; collapses on `9THT` `0.316–0.365`).
5. **PCA / CCA / `SplitMRCCA` / `FixedMRCCA` / `Links102`:** Eliminated (`FixedMRCCA 1s`: `0/4`, `p = 0.020`; `Links102 1s`: `0/5`, `p = 0.006`; `SplitMRCCA` overfits Boltz-2).
6. **Learned neural bridges (`NNLin` / `NNMLP`):** Eliminated by Sobolev $H^1$ Jacobian roughness at $N = 1{,}500 \ll d_{\mathrm{active}}^2 / \mathrm{SNR}_g \approx 15\text{k–}30\text{k}$ (`RawDual_fix` beats de-handicapped `NNMLP_fair` `4/4` CPU `p = 0.002` at `~150×` speed and `4/4` live 3D `p = 0.048`).
7. **Bimodal anchor filtering / reweighting / `3×` in-pocket mining (`4,500 -> 1,500`):** Double-falsified on `36EN` (`0.448 vs 0.478`) and `9THT` (`0.536 vs 0.578`) — filtering destroys pocket-entry contrast and induces covariate shift.

---

## 5. Honest Failure Boundaries & Transparent Compute Accounting

- **Three Diagnosed Failure Modes Across 40/40 Runs (Within-Target 5-Seed SD = 0.094):**
  1. *Intrinsic multimodal decoy cavities (`36EN` `0.353 ± 0.083`, `CentA 10.7 Å`; `9THT` `0.396 ± 0.099`):* `66.9%` / `52.5%` off-pocket anchors dilute global linear slopes (Theorem 6A); even the `36EN` experimental co-crystal shows `15.07 Å` Boltz-to-Protenix drift (`Clean-v5.3` also scores `0.336`). Shrinking toward unimodal source priors (`XProt N_T=200`) offers a promising mitigation (`0.477` at `4.66 Å`).
  2. *Single-oracle strain/overfit capture (`2P15 s=2` `0.426`, `4ZZN s=3` `0.448`):* All 5 ligands sit squarely in-pocket (`<1.0 Å`, `100% PB75`) yet carry either high MMFF94 strain (`34.7 kcal/mol` on `2P15 s=2`) or an unseen OpenFold-3 drop (`0.17` on `4ZZN s=3`).
  3. *Cold-seed local-basin variance (`3ZME s=1` `0.479`, `2IOK s=2` `0.475`):* Premature convergence to low-diversity or mediocre cold-start scaffolds (`Div = 0.428` on `3ZME s=1`).
- **Transparent Compute Comparison:**
  - *Single cold-start run (unamortized):* Standard `GS-1hZUL63` requires `1,500` one-time Boltz-2 pre-anchors + `200` online folds (`1,700` Boltz-2 + `2,210` fast `rec=0` `L63` trunks) vs. `Clean-v5.3`'s `324` multi-oracle folds (`0` pre-anchors). `GS-1hZUL63 + XProt (N_T=200)` reduces cold-start cost to **`400` target Boltz-2 folds** (`+ 910` `L63`).
  - *Amortized multi-campaign regime:* One frozen `1,500`-anchor bank serves unlimited seeds, unseen objectives (`interface`, `affinity`), and latent decoders (`COATI`, `CDDD`, `LOL-BO`) at **`200` single-oracle Boltz-2 folds/run** (`< Clean-v5.3`'s `324` multi-oracle folds/run, with zero Protenix/OF3 search compute).
- **Readout-Modularity Scope:** Only Boltz-2 readout heads and `L63` trunks were used during search (`Protenix`, `Chai-1`, `OpenFold-3` are 100% unseen auditors); training directly on Protenix/Chai readout heads and validating `CDDD`/`LOL-BO`/unseen-objectives directly on `GS-1hZUL63` (previously validated on `GS-1hZ`/`GS-1hZScr`) remain future work.
