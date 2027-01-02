# Gradient Stitching — Final Unified Method Lock-Down Specification (2027-01-02)

**Status:** **LOCKED — SINGLE UNIFIED METHOD (`GS-1hZUL63`)** across all 8 aligned thesis targets (**`40/40` 5-seed runs `S0–S4` complete + `40/40` co-folded GNINA + exact `40/40` `Clean-v5.3` & `8/8` `Fixed-DBMol` parity + direct 4-protein live full-model & unseen-Protenix causal proofs + 7-ablation live ML simplification audit**).  
**Codebase:** Branch `gradient-stitching`, primary runner [`grad_stitch_m2_lab.py`](scripts/grad_stitch_m2_lab.py), DBMol/GraphSearch parity evaluator [`eval_dbmol_parity.py`](scripts/eval_dbmol_parity.py), zero-hand-copy aggregators [`compile_master_results.py`](scripts/compile_master_results.py) and [`compile_ml_simplification_and_causal_proofs.py`](scripts/compile_ml_simplification_and_causal_proofs.py).

---

## 1. Final Locked Single Unified Architecture — `GS-1hZUL63`

Canonical arm: **`M2_1hZUL63_RawDual_1s_small_preOnly`** (`--rounds 17 --per-round 10 --n-cold 30 --propose-mode screen --n-cands-screen 40`).  
Replaces the earlier two-method split (`GS-1hZ` vs. `GS-1hZScr`) with **one single, PCA-free, diffusion-backprop-free pipeline** combining two cleanly separated stages (plus 3 verified zero-loss ML hygiene cleanups):

### Stage 1: Frozen `preOnly` 1-Hop Gradient Pullback (`W_z2g`, `1s`) + Voronoi Decoding ($K = 40$)
- **Latent space:** Raw generative molecular latent $z \in \mathbb{R}^{d_z}$ (`COATI` 256-D default; 62 active dims near-Gaussian: excess kurtosis `+0.035`, `|skew| = 0.093`, `norm_cv = 0.0242`; verified unchanged on `CDDD` 512-D GRU & `LOL-BO` 256-D SELFIES VAE). **Zero PCA, zero whitening, zero CCA.**
- **Bridge fit (frozen `preOnly`):** Closed-form blockwise dual ridge regression $W_{z \to G} = [W_1^\top,\dots,W_4^\top]^\top$ mapping $N \le 1{,}500$ pre-folded random drug-like anchors directly into Boltz-2's **4 active post-diffusion readout blocks** (from 3 readout pre-activations `z_conf`, `g1_pre`, `g2_pre`; dead zero-gradient `s_conf_lig` dropped with exact `0.0000` math change), selecting per-block $\lambda_b^\star$ by exact analytical LOOCV subject to the **$N$-invariant spectral condition-number floor**:
  $$\lambda_b \;\ge\; \lambda_{\mathrm{floor}} := \max\!\big(1.0\,\mathrm{tr}_m,\; 0.01\,\mu_{\max}(K)\big) \qquad \Longrightarrow \qquad \kappa(K + \lambda_b I) \le 101.$$
  This cuts dead-subspace adjoint noise $41\times$ overall (`26.9% -> 0.66%`) and $48\times$ on `g2_pre` (`94.7% -> 1.96%`) with zero forward accuracy loss (`0.6402 -> 0.6401`) and bit-for-bit invariance on well-conditioned decoders (`CDDD`, `LOL-BO`).
- **Single-step exact-anchor pullback (`1s`):** At each round, evaluate Boltz-2's frozen differentiable readout heads directly at the **true** folded readout $G_{\mathrm{true}}(c_a)$ of up to $K_{\mathrm{anc}} = 8$ diverse top molecules ($T \le 0.65$) and pull back in one step:
  $$g_z(c_a) = W_{z \to G}^\top \nabla_G L_{\mathrm{head}}\!\big(G_{\mathrm{true}}(c_a)\big).$$
  Keeping $W_{z \to G}$ frozen (`preOnly`) preserves full-rank isotropic conditioning ($\kappa \le 101$), prevents online Jacobian Goodharting (`-0.046` drop when refit online), and enables zero-refit multi-objective switching (`balanced`, `affinity`, `interface`).
- **Voronoi decoding ($K = 40$):** Multi-scale proposals along `"small"` steps $\alpha \in \{0.20, 0.45, 0.75\}$ (`s_z = 0.25 E[||z||]`, clamped to 5th–95th percentile latent norm shell) decoded via covariance-matched perturbations ($\Sigma_{\mathrm{bank}}^{1/2}$) to $K = 40$ valid, PAINS/Brenk-clean, novel, diverse ($T \le 0.85$) candidates.
- **Verified zero-hook, 100% model-agnostic Stage 1 fallback (`Scalar4CompGrad` / `M2_s4UL63`):** For black-box co-folders that expose zero internal readout pre-activations, fitting 4 scalar dual ridges directly from $z$ to scalar 3D outputs (`ipSAE_pkt`, `aff_prob`, `-aff_val`, `pkt_occ`) retains **`98%`** of locked live 5-oracle performance (`0.593 vs 0.605` across 5 targets).

### Stage 2: Online 4-Component Dual Ridge Evaluator on Native Pairformer Final Layer (`L63`)
- **Zero intermediate hooks, zero $W_{U \to G}$, zero readout-head screen call, zero diffusion during screening:** Extracts only Boltz-2's native final Pairformer layer (`L63`, `recycling_steps=0`, `skip_run_structure=True`, `max_msa_seqs=1024`), pooling **3 clean RMS-standardized views** (dead `c_mean` scalar + magic `4.0` multiplier dropped via `--clean-l63`, verified identical across 8/8 targets: `0.6223 vs 0.6222` OOF $\rho_J$).
- **Online dual-ridge refit (`<20 ms` CPU):** Pools pre-anchors and online folded molecules $\mathcal{T}_r = \mathcal{D}_{\mathrm{pre}} \cup \mathcal{D}_{\mathrm{online}}^{(<r)}$, forms double-centered linear Gram matrix $K_c = H U_{\mathrm{tr}} U_{\mathrm{tr}}^\top H$, and fits **4 exact downstream 3D log-components** (`ipSAE_pkt`, `aff_prob`, sigmoid-scaled `-aff_val` with `c_aff` estimated from all $N$ pre-anchors via `--c-aff-from-pre`, and `pkt_occ/0.50`) with per-component analytical LOOCV penalties $\lambda_c^\star$, plus analytical RDKit `QED`/`SA` terms.
- **Selection:** Picks the top $m = 10$ diverse ($T \le 0.80$) candidates for full 3D Boltz-2 folding (`rec=3, steps=25`), extracts their `L63` trunks, and appends them to $\mathcal{D}_{\mathrm{online}}$ (curing local elite-basin covariate shift while keeping Stage 1's $W_{z \to G}$ stationary).
- **Optional low-budget prior (`XProt`, `M2_1hZUL63_XProt_1s_small_preOnly`):** Two-regime Empirical-Bayes transfer in Stage 1 from already-folded unrelated proteins — Regime A spectrally adaptive residual-prior ridge ($W_b = \gamma_b^\star W_{\mathrm{prior}}^{(b)} + \Delta W_b$) on coordinate-aligned affinity blocks (`g1_pre`, `g2_pre`; cross-protein pullback $\cos = +0.814$), and Regime B anisotropic covariance preconditioner ($P_\alpha = ((1-\alpha)I + \alpha \Sigma_{\mathrm{prior}})^{1/2}$) on pocket-specific blocks (`z_conf_pl/lp`; $\cos = +0.095$). Reduces target-specific pre-anchors $7.5\times$ (`N_T = 200` vs. `1,500`, `400` total target folds).
- **Zero-trunk fallback (`1hZKRR`):** If a future co-folder exposes no final trunk representation, `1hZKRR` (same online 4-component dual ridge on ligand-only RBF-$z$ + Tanimoto-FP kernel) runs completely trunk-free.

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
  --clean-l63 --c-aff-from-pre \
  --arms M2_1hZUL63_RawDual_1s_small_preOnly

# Optional 0-hook black-box Stage 1 fallback: --arms M2_s4UL63_RawDual_1s_small_preOnly
# Optional low-budget cross-protein prior mode (7.5x fewer target pre-anchors):
#   --max-pre-anchors 200 --xprot-source-dirs <other_protein_anchor_dirs...> \
#   --arms M2_1hZUL63_XProt_1s_small_preOnly
```

---

## 3. Verified 40/40 Five-Seed Benchmark & External Parity (`results_master_20270101.json`)

All parity scores use **corrected 3-seed Boltz-2+MSA** (`bz3s_ipsae`) averaged with pocket-filtered **Protenix (`PX_pkt`)**, **Chai-1 (`Chai_pkt`)**, and **OpenFold-3 (`OF3_pkt`)** (`m4_pkt`; global `m4_global` co-reported) on **Top-5 diverse (`T < 0.65`)** molecules across all 8 aligned targets (`2P15, 3ZME, 4ZZN, 2IOK` DBMol resolved + `21ER, 9O0Z, 9THT, 36EN` post-cutoff) $\times$ 5 seeds (`S0–S4`, `200` molecules):

- **40/40 `GS-1hZUL63`:** **`m4_pkt = 0.557`** (40-block CI `[0.513, 0.599]`, `m4_global = 0.616`; DBMol-4 `0.608`, Post-4 `0.506`; Top-3 `0.560`), `BZ3s = 0.692`, `PX_pkt = 0.517`, `Chai_pkt = 0.566`, `OF3_pkt = 0.452`, **`PB75 = 99.0%`** (`198/200`), `MMFF94 = 21.9` median (`23.4` mean), `cfCNN = 0.880`, `Vina = -9.14` (`40/40` GNINA), `CentA = 2.81 Å` (`0.87 Å` DBMol-4), `BCov_3.5A = 0.296`, `AF3 Succ = 99.0%`, `QED = 0.66`, `SA = 2.92`, `Div = 0.621`.
- **vs. External Baselines (8 targets, exact `m4_pkt` parity, two-sided sign-flip permutation $p$):**
  - **Co-Crystal Ref (`0.662`):** `GS-1hZUL63` recovers `84.2%` overall (`92.5%` on DBMol-4) and exceeds co-crystal on `9O0Z` (`0.584 vs 0.533`) and `3ZME` (`0.620 vs 0.514`).
  - **`Clean-v5.3` (`GraphSearchV2`, EXACT 40/40 5-seed `S0–S4`, `0` pre-anchors, 3 co-folders online `BZ+PX+OF3`):** `0.557 vs 0.544` ($\Delta = +0.012$, 95% CI `[-0.022, +0.050]`, `4/4` targets [`4ZZN, 2IOK, 9O0Z, 36EN`], `22/40` blocks, exact 8t $p = 0.5547$ / 40-block $p = 0.5429$ — **honest statistical parity**, with `GS-1hZUL63` leading mutually unseen `Chai_pkt` `0.566 vs 0.558`, `PB75` `99.0% vs 93.7%`, `cfCNN` `0.880 vs 0.815`, `Vina` `-9.14 vs -7.64`, `BCov_3.5A` `0.296 vs 0.271`, while `Clean-v5.3` uses `0` pre-anchors and leads `QED` `0.76 vs 0.66`).
  - **`SynFormer` (`0.406`, #1 DBMol Table 1 baseline, given crystal ligand `ref_sim = 0.474`):** `GS-1hZUL63` wins **`7/8`** (`+0.151`, **`p = 0.0234`**).
  - **`DiffSBDD` (`0.316`, 3D holo-pocket diffusion):** `GS-1hZUL63` wins **`8/8`** (`+0.241`, **`p = 0.0078`**).
  - **`DeFoG_Uncond` (`0.279`, unconditional 2D graph diffusion):** `GS-1hZUL63` wins **`8/8`** (`+0.278`, **`p = 0.0078`**).
  - **`Fixed-DBMol` Guided (`0.261`, MSA-ON + `rec=1`, ALL 8/8 targets `n=16`):** `GS-1hZUL63` wins **`8/8`** (`+0.296`, **`p = 0.0078`**).

---

## 4. Direct Mechanistic Causal Proofs & 7-Ablation Live ML Simplification Audit (`results_ml_simplification_and_causal_proofs_20270102.json`)

- **Proof P1 (8-Protein Gradient Anatomy & 3D Pocket Topography):**
  - *Stein Gaussianity:* COATI 62 active dims have `excess kurtosis = +0.035`, `|skew| = 0.093`, `norm_cv = 0.0242`.
  - *3D C$\alpha$ Distance vs. Residue Pullback Cosine:* Negative Spearman correlation on **8/8 targets** (`mean = -0.419`, `p = 0.0078`), while the global pocket-fit mode carries `92.5–99.4%` variance (`eff_rank = 1.05–1.41`).
  - *Cross-Protein Block Disentanglement (28 pairs):* `ip` (`z_conf_pl/lp`) mean off-diag cosine **`+0.095`** (pocket-specific geometry) vs. `aff` (`g1/g2`) **`+0.814`** (shared affinity manifold, explaining `XProt` Regime A transfer).
  - *Automatic Bottleneck Adaptation (8/8):* Per-molecule readout-head backprop shifts `ipSAE` $z$-space gradient share `1.3×–2.6×` between `hi_ip_lo_ap` and `lo_ip_hi_ap` molecules.
- **Proof P2 + P3 (End-to-End Full Boltz-2 Finite Differences, $N = 1{,}007$ folds across `21ER, 9O0Z, 2P15, 3ZME`):**
  - *Term (d) Single-Seed Diffusion Noise:* `cos(1-seed g_z, 5-seed g_z) = 0.9973–0.9996` across 4/4 targets.
  - *Within-Anchor Residualized Permutation (controlling BOTH anchor fixed effects & realized $|\Delta z|$):* Pooled **`dJ r = +0.301 (p = 0.0001)`**, `d_ip +0.109 (p = 0.0049)`, `d_ap +0.212 (p = 0.0001)`, `d_-av +0.354 (p = 0.0001)` — replicating on 4/4 targets.
  - *Matched-Pair Sign-Flip (`n = 105–107` `(target, anchor, radius)` pairs):* `pos_1hZ_5seed - neg_1hZ = +0.556 (p = 0.0011, 60% wins)`; `pos_1hZ_5seed - orth_rand = +0.505 (p = 0.0009)`; `pos_1hZ - neg_1hZ = +0.380 (p = 0.0150)`.
- **4-for-4 Unseen Protenix-Base + MSA Causal Transfer ($N = 1{,}005$ folds, ZERO Protenix weights ever touched):**
  - *Within-Anchor Residualized Permutation:* Pooled all **`r = +0.122 (p = 0.0004)`**, mid `+0.114 (p = 0.0083)`, **elites `r = +0.235 (p = 0.0001)`** — independently significant on **4/4 targets** (`21ER` elites `+0.312 p=.0020`, `9O0Z` elites `+0.278 p=.0059`, `2P15` all `+0.151 p=.0113`, `3ZME` elites `+0.292 p=.0003`).
  - *Physical Head Selectivity (`21ER+9O0Z` mid):* PAE-only `head_ipSAE = +0.083` (#1 of 8 directions) vs. `head_aff = 0.000` vs. `orth_rand = -0.008`.
- **7-Ablation Live 5-Oracle ML Simplification Audit (matched `s=0`, Core-3 `{21ER, 9O0Z, 3ZME}` locked `= 0.709`, 5-target locked `= 0.605`):**
  1. `ZeroGrad` (no Stage 1 grad): `0.611` (**`-0.097`**, `0/3` wins; `9O0Z -0.185`) -> **REJECTED.**
  2. `ConstMeanG` (constant mean head grad): `0.639` (**`-0.070`**, `0/3` wins) -> **REJECTED.**
  3. `SimpleStage2` (1-scalar `L63`): `0.642` (**`-0.067`**; `9O0Z -0.189`, `3ZME` Goodharts `BZ 0.845 -> PX 0.496`) -> **REJECTED.**
  4. `Scalar1Grad` (0 hooks, 1 ridge): `0.656` (**`-0.053`**; `9O0Z -0.090`, `3ZME -0.083`) -> **REJECTED.**
  5. `Scalar4CompGrad` (0 hooks, 4 scalar ridges): `0.656` core3; **5-target `0.593 vs 0.605` (`-0.012`, `98%`)** -> **VERIFIED 0-HOOK FALLBACK.**
  6. `SimpleSampler` (single fixed step `0.45`): `0.661` (**`-0.047`**; `9O0Z -0.095`, `3ZME -0.088`) -> **REJECTED.**
  7. `OnlineStage1` (online `W_z->G` refit): `0.663` (**`-0.046`**; `9O0Z -0.124`, `MMFF 40.1`) -> **REJECTED.**

---

## 5. Paired Unification, `XProt`, Anchor Convergence & Eliminated Components

- **Stage 2 Unification:** `1hZUL63` beats `1hZKRR` on DBMol-4 `5/6` by `+0.136 m4_pkt` (`0.634 vs 0.498`, CI `[+0.032, +0.236]`, `p = 0.125`; unseen `PX +0.145`, `OF3 +0.187` vs `BZ +0.081`; pooled 14-blk `0.563 vs 0.523`, `p = 0.378`) and beats frozen `1hZUL63Pre` on OOD rescues (`m4_global +0.049`, CI `[+0.002, +0.099]`, `p = 0.0869`; `PB75 +7.3%`).
- **4-Target `XProt` Reuse (`GS-1hZUL63` Post-4 `s=0`):** At `N_T = 200` (`7.5×` less), `XProt` sweeps `4/4` over `RawDual` (`0.475 -> 0.567`, `+0.091`, matching `99.8%` of `N_T = 1,500` `0.568` and curing `36EN` `0.310 -> 0.477`, `CentA 15.74 -> 4.66 Å`). At `N_T = 500`, clean unimodal targets favor `RawDual` (`21ER 0.724 vs 0.670`, `9O0Z 0.545 vs 0.527`) while `XProt` wins `2/2` bimodal targets (`9THT 0.478 vs 0.427`, `36EN 0.349 vs 0.326`; 4t tie `0.506`).
- **Eliminated Components:** Old `GS-1hZScr` (`L21/L42` hooks + `W_u2g`), dead `s_conf_lig` & `c_mean`/`4.0`, 24-step `msSat` (`1s` wins `17/23`, `p_W = 0.035`), 2-Hop pullback (DPI), Pairformer backprop, PCA/CCA/`Links102`, neural MLPs (Sobolev $H^1$: ridge beats `NNMLP_fair` `4/4` CPU `p = 0.002`, `4/4` live `p = 0.048`), and `3×` anchor filtering (double-falsified on `36EN` and `9THT`).
