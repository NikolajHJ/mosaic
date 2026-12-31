# Gradient Stitching — Formal Method Lock-Down Specification (2026-12-31)

**Status:** **LOCKED** (30+ hours ahead of Oscar's `2027-01-01 18:00 CET` deadline; audited independently by `Final Statistical & Lock-Down Auditor` and `Adversarial Lock-Down Defense Reviewer`).  
**Codebase:** Branch `gradient-stitching`, primary runner `research/gradient_stitching/scripts/grad_stitch_m2_lab.py`, DBMol/GraphSearch parity evaluator `research/gradient_stitching/scripts/eval_dbmol_parity.py`.

---

## 1. Locked Paired Architecture (One Gradient Transport, Two Screening Modes)

### Primary Core Method — `GS-1hZ` (Pure Trunk-Free 1-Hop Gradient Stitching)
- **Latent space:** Raw generative molecular latent $z \in \mathbb{R}^{d_z}$ (`COATI` 256-D default; verified unchanged on `CDDD` 512-D GRU & `LOL-BO` 256-D SELFIES VAE). **Zero PCA, zero whitening, zero CCA.**
- **Bridge fit (frozen `preOnly`):** Closed-form blockwise dual ridge regression $W_{z \to G} = [W_1^\top,\dots,W_5^\top]^\top$ mapping $N = 1{,}500$ pre-folded random drug-like anchors directly into Boltz-2's 5 post-diffusion readout blocks (`z_conf_pl`, `z_conf_lp`, `s_conf_lig`, `g1_pre`, `g2_pre`), with per-block analytical LOOCV penalty $\lambda_b$ subject to the **exact spectral condition-number floor**:
  $$\lambda_b \;\ge\; \lambda_{\mathrm{floor}} := \max\!\big(1.0\,\mathrm{tr}_m,\; 0.01\,\lambda_{\max}(K)\big) \qquad \Longrightarrow \qquad \kappa(K + \lambda_b I) \le 101.$$
  *Zero Pairformer trunks required; works directly on black-box / zero-trunk targets (e.g., `2IOK`).*
- **Gradient transport (`1s`):** Exact **single-step** adjoint pullback $g_z = W_{z \to G}^\top \nabla_G L(G_{\mathrm{true}}(z_a))$ evaluated at each parent anchor's true folded readout $G_{\mathrm{true}}(z_a)$ through Boltz-2's frozen nonlinear confidence and affinity heads (`balanced`, or zero-shot unseen `affinity`/`interface` with zero refitting). **Zero 24-step inner ascent.**
- **Candidate generation & screening (`K = 40 -> 10`):** Covariance-matched local Voronoi neighborhood decoding around `step_mults = (0.20, 0.45, 0.75)` to $K = 40$ distinct valid drug-like candidates per round, ranked to top `10` for 3D Boltz-2 folding via frozen nonlinear head readout $L(\bar{G} + W_{z \to G}(z - \bar{z}))$ (`<5 ms` CPU, matching `Base_GP_Full`'s exact 40-candidate decode budget).

### Paired Main Variant — `GS-1hZScr` (+ Nonlinear Pairformer Screener)
- **Identical 1-Hop gradient transport (`0` change to gradient pullback, zero `W_z2u_raw`, zero Pairformer backprop!).**
- Swaps **only** the `K = 40 -> 10` candidate ranker from linear $W_{z \to G}$ to frozen Pairformer forward features $U = \Psi_{\mathrm{PF}}(c) \to W_{U \to G} \to L(\hat{G}(U))$ (forward-only, zero diffusion, matching `Base_GP_Full`'s exact 40-candidate Pairformer budget).
- **Mechanistic diagnostic (Theorem 3B, continuous — not a hardcoded switch):** Zero-cost CPU pre-check $\Delta\rho_{\mathrm{OOF}} = \rho_{2\mathrm{hZ\text{-}trunk}} - \rho_{1\mathrm{hZ}}$ correlates at $r = +0.666$ ($\rho = +0.643$; live full-$J$ $\Delta\rho_J$: $r = +0.670$, $\rho = +0.714$) with live `GS-1hZScr − GS-1hZ` gain (while $\rho_{1\mathrm{hZ}}$ alone has $r = -0.170$). Deep steric pockets with large $\Delta\rho_{\mathrm{OOF}}$ (`2P15 +0.138`, `4ZZN +0.114`, `3ZME +0.113`) gain `+0.074` to `+0.179` (`5/5` runs), whereas open/bimodal pockets (`21ER`, `9O0Z`, `36EN`, `9THT`) require zero Pairformer trunks (`GS-1hZ` leads `21ER` 3-seed `0.753 vs 0.667` and `9O0Z` 3-seed `0.649 vs 0.611`).

---

## 2. Exact Canonical CLI Invocation

```bash
# Core trunk-free mode (GS-1hZ) + paired screener variant (GS-1hZScr):
python grad_stitch_m2_lab.py \
  --target <target> \
  --trunks-pt <wide_trunks_1500.pt> \          # omit or any dummy only for pure GS-1hZ zero-trunk targets (e.g. 2iok)
  --post-anchors-dir <anchors_1500_dir> \
  --max-pre-anchors 1500 \
  --objective balanced \                       # or zero-shot unseen: affinity | interface
  --rounds 17 --per-round 10 --n-cold 30 \
  --seed <0|1|2> \
  --hop2-cap 512 \                             # active only for GS-1hZScr forward screener
  --propose-mode screen --n-cands-screen 40 \
  --arms M2_1hZ_RawDual_1s_small_preOnly M2_1hZScr_RawDual_1s_small_preOnly
```

---

## 3. Explicitly Eliminated Components (Falsified Empirically & Theoretically)

1. **24-step inner ascent (`msSat` / `msBS` / `msMP` / `msDM`):** Eliminated (`5` inner hyperparameters cut). Post-cliff-fix, `ms_active_end = 1.000` on `100%` of runs (saturation gate literally never fires), CPU `B4` `dir_spearman` degrades monotonically (`0.518 -> 0.489`, $p = 0.029$) and `lift_elite` drops on `6/7` proteins (`1.142 -> 1.043`; `4ZZN` sole outlier), live `1s` wins `13/18` pure balanced runs (`17/23` pooled cliff-fixed runs, exact Wilcoxon $p_W = 0.035$) with cleaner `CentA`/`PB75`/`MMFF`, and `GS-1hZScr (1s)` beats `1hZ msSat` on `11/14` paired runs ($p = 0.031$).
2. **2-Hop gradient pullback (`raw2hZ` / `raw2h`):** Eliminated by Data Processing Inequality (Theorem 3A: `1hZ_fix > raw2hZ_fix` on CPU `B3` across all 3 objectives; live zero-screening `3ZME direct` `0.660 vs 0.596`), hidden `26.5%–41.6%` cliff leak in `W_z2u_raw` (`B2`), and empirical dominance once pullback (`GS-1hZ`) and screening (`GS-1hZScr`) are separated (`6/7` proteins, `11/15` runs).
3. **Pairformer backprop (`bpL21` / `bpML3`):** Eliminated (`0.579` vs `GS-1hZ 0.624` across 5p, collapses on `9THT` `0.316–0.365`, massive VRAM/code cost).
4. **PCA / CCA / `SplitMRCCA` / `FixedMRCCA` / `Links102`:** Eliminated (`FixedMRCCA 1s`: `0/4` wins, $p = 0.020$; `Links102 1s`: `0/5` wins, $p = 0.006$; `SplitMRCCA` overfits Boltz-2 on `21ER`).
5. **Neural bridges (`NNLin` / `NNMLP`):** Eliminated (Theorem 5 Sobolev $H^1$ Jacobian roughness at $N = 1{,}500 \ll d_{\mathrm{active}}^2 / \mathrm{SNR}_g \approx 15\text{k–}30\text{k}$: `RawDual_fix` beats de-handicapped `NNMLP_fair` by `+0.208` `dir_spearman` on `4/4` targets [$p = 0.002$, `~150×` faster] and sweeps live 3D `4/4` [$p = 0.048$]).
6. **Bimodal anchor filtering / reweighting / `3×` in-pocket mining (`soft20`, `w_off=0.10`, `4,500 -> 1,500`):** Eliminated — double falsification on `36EN` (2-seed `0.448 vs 0.478`) and `9THT` (`s=0`: `0.536 vs 0.578`) proves filtering destroys pocket-entry contrast and induces covariate shift.

---

## 4. Honest Failure Boundaries & Budget Regimes
- **Severely bimodal off-pocket cavities (`36EN`, `66.9%` off-pocket):** Global linear stitching drifts off-pocket (`3s` `GS-1hZ 0.414`, `CentA 6.5–15.6 Å`), where locally adaptive RBF GPs (`Base_GP_Full 0.523`) retain an advantage.
- **Oracle-budget accounting (3 distinct regimes):** Always report total Boltz-2 folds (`1,500` pre + `200` online = `1,700`) transparently alongside: (i) equal-total-budget `Base_GP_Pre1500` (`1,700` folds), (ii) zero-refit multi-objective/multi-decoder amortization (`21ER interface`: `GS-1hZ atR8 0.700 vs GP 0.598`, `GS-1hZScr R17 0.737`; `9THT affinity`: `0.496`; `CDDD 0.856`, `LOL-BO 0.626`), and (iii) low-budget cross-protein prior `XProt` (`N_T = 200`, `400` total folds: `21ER 0.836 vs GP 0.619`, `+0.217`).
- **Apples-to-apples thesis parity (`GraphSearchV2 Clean-v5.3`):** Aligned byte-for-byte on 8 core targets (`2p15`, `3zme`, `4zzn`, `2iok` DBMol resolved + `21er`, `9o0z`, `9tht`, `36en` post-cutoff), 3-seed Boltz-2+MSA (`--seeds 42 43 44`), Protenix/Chai-1/OpenFold-3+MSA, Pose/PB75/MMFF94, GNINA, exact DBMol Sec C.7 `BCov_3.5A`/`Dist`/`AF3_Succ`/`Div`/`QED`/`SA`, Top-3 & Top-5 diverse (`T < 0.65`), Batch 1 (`S0–S1`) -> Batch 2 (`S0–S2`).
