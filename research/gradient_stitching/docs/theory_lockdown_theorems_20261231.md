# Theoretical Defense of Gradient Stitching (Post-Cliff-Fix Lock-Down Edition)

*Prepared for Oscar's DTU Bachelor Thesis defense (lock-down 2027-01-01 18:00 CET; formatted for direct condensation into a 3-page LaTeX defense PDF). All empirical figures are verified directly against `results/post_cliff_audit_7p/post_cliff_*.json` ($N=1{,}500$/protein across 7 proteins = $10{,}500$ folded anchors), `results/signal_anatomy_7p/anatomy_*.json`, `results/mechanistic_probes_7p/`, `scripts/grad_stitch_m2_lab.py`, and `RESULTS.md`.*

---

## Unified Notation (Shared Across All 6 Theorems & 3-Page LaTeX PDF)

| Symbol | Dimension / Domain | Exact Meaning & Code Mapping (`grad_stitch_m2_lab.py`) |
| --- | --- | --- |
| $z \in \mathcal{Z}$ | $\mathbb{R}^{d_z}$ | Raw generative molecular latent ($d_z = 256$ COATI/LOL-BO; $512$ CDDD), with mean $\mu_z$, covariance $\Sigma_z$, and centered anchor matrix $X_c \in \mathbb{R}^{N \times d_z}$. |
| $U = \Psi_{\mathrm{PF}}(z)$ | $\mathbb{R}^{D_U}$ | Boltz-2 Pairformer trunk features (`ML3`: L21/L42/L63 + `c_mean`), $D_U \in [29{,}184,\, 71{,}424]$ across the 7 targets. |
| $G = \Phi_P(z, \xi)$ | $\mathbb{R}^{D_G}$ | Post-diffusion readout inputs concatenated across $B=5$ blocks $(z_{\mathrm{conf,pl}}, z_{\mathrm{conf,lp}}, s_{\mathrm{conf,lig}}, g_{1,\mathrm{pre}}, g_{2,\mathrm{pre}})$, $D_G = 256 P + 640 \in [4{,}224,\, 9{,}856]$ ($P \in [14, 36]$ pocket residues). Centered anchor matrix $Y_c = [Y_c^{(1)},\dots,Y_c^{(5)}] \in \mathbb{R}^{N \times D_G}$. |
| $\bar{\Phi}_P(z)$ | $\mathbb{R}^{D_G}$ | Noise-averaged readout map $\mathbb{E}_\xi[\Phi_P(z,\xi)]$ with zero-mean diffusion/MSA residual $\varepsilon = \Phi_P(z,\xi) - \bar{\Phi}_P(z)$ and Jacobian $J_{\bar{\Phi}_P}(z) = \partial \bar{\Phi}_P / \partial z \in \mathbb{R}^{D_G \times d_z}$. |
| $L(G; \mathbf{w})$ | $\mathbb{R}$ | Frozen differentiable Boltz-2 readout head objective (`balanced`, `affinity`, or `interface`); $g_G := \nabla_G L(G) \in \mathbb{R}^{D_G}$. Full folded scalar objective including `g3`, `pkt_occ`, and QED/SA is denoted $J$. |
| $W \in \mathbb{R}^{D_G \times d_z}$ | Linear map $\mathcal{Z} \to \mathcal{G}_{\mathrm{post}}$ | Column-vector bridge $\hat{G}(z) = \bar{G} + W(z - \bar{z})$ with block partition $W = [W_1^\top,\dots,W_5^\top]^\top$ and adjoint pullback $g_z = W^\top g_G \in \mathbb{R}^{d_z}$. *(Code stores the row-vector transpose `W_x2g` $= W^\top \in \mathbb{R}^{d_z \times D_G}$, so `Z @ W_x2g` $= Wz$ and `g_G @ W_x2g.T` $= W^\top g_G$.)* |
| $K = X_c X_c^\top$ | $\mathbb{R}^{N \times N}$ | Centered anchor Gram matrix with eigenvalues $\mu_k = \sigma_k^2$ ($\mu_{\max} = \lambda_{\max}(K) = \sigma_1^2$), per-sample trace $\mathrm{tr}_m := \frac{1}{N}\operatorname{tr}(K) = \operatorname{tr}(\hat{\Sigma}_z)$, and stable rank $r_{\mathrm{stable}}(\hat{\Sigma}_z) := \operatorname{tr}(\hat{\Sigma}_z)/\lambda_{\max}(\hat{\Sigma}_z)$. |
| $\gamma_b = \lambda_b / N$ | $\mathbb{R}_{>0}$ | Population-scaled ridge penalty for block $b \in \{1,\dots,5\}$ (so $X_c^\top X_c + \lambda_b I = N(\hat{\Sigma}_z + \gamma_b I)$). |

---

## Theorem 1: Why a Single Linear Map $W: \mathcal{Z} \to \mathcal{G}_{\mathrm{post}}$ Transfers 3D Gradients (Best Linear Jacobian Projection + Blockwise Direct-Sum Span Theorem)

### Assumptions
- **(A1.1)** Target protein $P$ is fixed, so Boltz-2 co-folding defines a single-variable stochastic map $G = \Phi_P(z, \xi) = \bar{\Phi}_P(z) + \varepsilon$ with $\mathbb{E}[\varepsilon \mid z] = 0$.
- **(A1.2)** Anchors $\{z_i\}_{i=1}^N$ are drawn i.i.d. from a drug-like latent prior $p(z)$ with finite covariance $\Sigma_z$. Within a coherent binding mode, $\bar{\Phi}_P$ is $C^1$ on $\operatorname{supp}(p)$.
- **(A1.3)** Blockwise `RawDual` fits each readout block $b \in \{1,\dots,5\}$ independently with LOO-selected penalty $\lambda_b > 0$:
  $$W_b = \big(Y_c^{(b)}\big)^\top A_b \in \mathbb{R}^{D_b \times d_z}, \qquad A_b := (K + \lambda_b I_N)^{-1} X_c \in \mathbb{R}^{N \times d_z}.$$

### Exact Theorem & Derivation

#### Part A (Best Linear Jacobian Projection & Diffusion Marginalization)
The population $L^2$-optimal affine map $W^\star = \arg\min_{W \in \mathbb{R}^{D_G \times d_z}} \mathbb{E}\|G - \mu_G - W(z-\mu_z)\|_2^2$ is
$$W^\star = \operatorname{Cov}(G, z)\,\Sigma_z^+ = \operatorname{Cov}(\bar{\Phi}_P(z), z)\,\Sigma_z^+,$$
since $\operatorname{Cov}(\varepsilon, z) = \mathbb{E}[\mathbb{E}[\varepsilon \mid z](z - \mu_z)^\top] = 0$. Hence linear stitching **analytically marginalizes diffusion-seed stochasticity** without backpropagating through reverse-diffusion SDE chains (avoiding DRaFT/AlignProp Jacobian explosion and Method 1's frozen-coordinate $\partial x_{\mathrm{pred}}/\partial h = 0$ bias).

If $p(z)$ is Gaussian (or elliptically contoured on $\operatorname{Im}(\Sigma_z)$; Stein 1981; Brillinger 1982; Landsman–Nešlehová 2008), integration by parts yields the exact expected-Jacobian identity:
$$\operatorname{Cov}(\bar{\Phi}_P(z), z) = \mathbb{E}\big[J_{\bar{\Phi}_P}(z)\big]\,\Sigma_z \quad\Longrightarrow\quad W^\star = \mathbb{E}\big[J_{\bar{\Phi}_P}(z)\big]\,P_{\operatorname{Im}(\Sigma_z)}.$$
For non-Gaussian generative manifolds (COATI's thin shell, effective rank $45.1$), $W^\star$ is the $\Sigma_z$-weighted **Best Linear Jacobian Projection (BLJP)**. Pulling back any readout cotangent $g_G(z) = \nabla_G L(G)$ decomposes into:
$$W^\top g_G(z) \;=\; \underbrace{P_{\operatorname{Im}(\Sigma_z)}\,\mathbb{E}[J_{\bar{\Phi}_P}]^\top g_G(z)}_{\text{preserved: mode-averaged 3D induced-fit gradient}} \;-\; \underbrace{\big(W^\star - \mathbb{E}[W]\big)^\top g_G(z)}_{\text{ridge shrinkage bias}} \;+\; \underbrace{(W - \mathbb{E}[W])^\top g_G(z)}_{\text{finite-sample variance}},$$
while omitting the zero-mean local curvature residual $\big(J_{\bar{\Phi}_P}(z) - \mathbb{E}[J_{\bar{\Phi}_P}]\big)^\top g_G(z)$.

#### Part B (Blockwise Direct-Sum Span Theorem — Correcting the Old `.tex`)
Define the **joint anchor span** $\mathcal{S}_{\mathrm{joint}} := \operatorname{row}(Y_c) \subseteq \mathbb{R}^{D_G}$ ($\dim \le N - 1$) and the **blockwise direct-sum span** $\mathcal{S}_{\oplus} := \bigoplus_{b=1}^5 \operatorname{row}(Y_c^{(b)}) \subseteq \mathbb{R}^{D_G}$. Because $\mathcal{S}_{\mathrm{joint}} \subseteq \mathcal{S}_{\oplus}$ strictly whenever $\sum_{b=1}^5 \operatorname{rank}(Y_c^{(b)}) > N - 1$, $\mathbb{R}^{D_G}$ splits orthogonally into three subspaces:
$$\mathbb{R}^{D_G} = \mathcal{S}_{\mathrm{joint}} \;\oplus\; \big(\mathcal{S}_{\oplus} \cap \mathcal{S}_{\mathrm{joint}}^\perp\big) \;\oplus\; \mathcal{S}_{\oplus}^\perp.$$
For any readout gradient $g = (g^{(1)},\dots,g^{(5)}) \in \mathbb{R}^{D_G}$:
1. **Exact nulling of $\mathcal{S}_{\oplus}^\perp$:** Since $W^\top g = \sum_{b=1}^5 A_b^\top Y_c^{(b)} g^{(b)}$, every $g \in \mathcal{S}_{\oplus}^\perp$ satisfies $Y_c^{(b)} g^{(b)} = 0$ for all $b=1,\dots,5$, hence
   $$W^\top g \equiv 0 \qquad \forall\, g \in \mathcal{S}_{\oplus}^\perp.$$
2. **Exact cross-block mismatch leak in $\mathcal{S}_{\oplus} \cap \mathcal{S}_{\mathrm{joint}}^\perp$:** For any $g \in \mathcal{S}_{\mathrm{joint}}^\perp$, $\sum_{b=1}^5 Y_c^{(b)} g^{(b)} = Y_c g = 0$. Subtracting any common matrix $\bar{A} \in \mathbb{R}^{N \times d_z}$ gives
   $$W^\top g = \sum_{b=1}^5 (A_b - \bar{A})^\top \big(Y_c^{(b)} g^{(b)}\big).$$
   Thus $W^\top g = 0$ for all $g \in \mathcal{S}_{\mathrm{joint}}^\perp$ **if and only if** $\lambda_1 = \dots = \lambda_5$ (shared penalty); heterogeneous block penalties $\lambda_b \neq \lambda_{b'}$ induce a strictly non-zero cross-block mismatch proportional to $\|A_b - \bar{A}\|_2$.

### Empirical Verification
- **What survives vs. what is discarded:** Protein conditioning collapses $G_{\mathrm{post}}$ ($D_G = 4{,}224\text{–}9{,}856$) onto a low-rank 3D manifold (`pca_erank_Gconf` $= 6.6\text{–}22.6$, `pca_erank_Gaff` $= 26.9\text{–}32.7$). Pulled-back 1-Hop gradients are `95.4%` orthogonal to 12 RDKit 2D descriptors (`4.6%` energy in 2D subspace) and exhibit strict 3D pocket specificity on a $7 \times 7$ identical-SMILES cross-protein transfer matrix (diagonal `ipSAE` $+0.221$ vs. off-diagonal $+0.006$, winning `7/7` proteins).
- **Exact span leak (`B3_signal_anatomy_post_fix`, 7 proteins):**
  - `out_of_block_span_dZ_leak_pct` $= \mathbf{0.000000\%}$ on **7/7 proteins** (exact numerical verification of Part B.1).
  - `out_of_joint_span_dZ_leak_pct` $= \mathbf{0.055\%\text{–}0.716\%}$ post-cliff-fix (`2P15: 0.055%`, `9O0Z: 0.075%`, `9THT: 0.107%`, `36EN: 0.243%`, `21ER: 0.350%`, `3ZME: 0.543%`, `4ZZN: 0.716%`; mean `0.298%`), down from `4.2%–16.7%` pre-cliff-fix when a $1{,}000\times$ inter-block mismatch ($\lambda_5 \ll \lambda_{1..3}$) inflated $\|A_5 - A_1\|_2$.
- **Honest confrontation with `ConstMeanG` and `M1_ScalarZ` (`B3`, 7-protein OOF means):**

| Method (5-fold OOF, 7p mean) | `balanced` ($\rho_{\mathrm{dir}}$ / `lift` / `elite`) | `affinity` ($\rho_{\mathrm{dir}}$ / `lift`) | `interface` ($\rho_{\mathrm{dir}}$ / `lift`) | Zero-shot obj. switch? | Nonlinear head screen? |
| --- | --- | --- | --- | --- | --- |
| `1hZ_fix` ($W^\top g_G(z_i)$) | `0.5180` / `1.1351` / `1.1418` | `0.5643` / `1.6532` | `0.2145` / `0.4131` | **Yes (0 refits)** | **Yes ($\rho=0.640$)** |
| `1hZ_ConstMeanG_fix` ($W^\top \bar{g}_G$) | `0.5322` / `1.1566` / `1.2064` | `0.5748` / `1.7140` | `0.2135` / `0.4794` | Yes (needs $\bar{g}_G$) | No |
| `M1_ScalarZ_fix` ($\nabla_z \hat{J}_{\mathrm{lin}}$) | `0.5669` / `1.2191` / `1.2259` | `0.5971` / `1.7716` | `0.2653` / `0.5140` | **No (refit/obj.)** | **No (linear hyperplane)** |

Why `ConstMeanG` and `M1_ScalarZ` edge out `1hZ_fix` on *single-step* offline Spearman: at a single folded molecule $z_i$, $g_G(z_i) = \bar{g}_G + \delta g_{\mathrm{state}}(z_i) + \delta g_{\mathrm{noise}}(\varepsilon_i)$ carries single-sample diffusion noise, whereas $\bar{g}_G$ averages out $\delta g_{\mathrm{noise}}$ by $1/\sqrt{N}$ and `M1_ScalarZ` directly regresses a 1D scalar target. What the $G_{\mathrm{post}}$ bridge uniquely unlocks is **(i)** zero-shot multi-objective switching from a single frozen matrix $W$ (`balanced`, `affinity`, `interface`, or any new differentiable readout head functional with zero refitting), **(ii)** calibrated nonlinear frozen-head candidate screening ($L(\hat{G}(z))$ incorporating MW correction, `d0(n_lig)`, log-sigmoid saturation, and PAE weighting, achieving 7p mean OOF $\rho = 0.6401$), and **(iii)** per-molecule bottleneck adaptation across multi-round trajectories (preventing single-ray collapse of constant vectors $w_{\mathrm{scalar}}$).

### Honest Limitations & Failure Boundaries
- Global linear $W$ cannot represent scaffold-conditional steric cliffs $J_{\bar{\Phi}_P}(z) - \mathbb{E}[J_{\bar{\Phi}_P}]$ (local distance-weighted ridge recovers $+0.028$ OOF lift in `signal_anatomy_7p`).
- Mean-pooling ligand tokens into `z_conf_pl`/`z_conf_lp` introduces a conservative downward Jensen bias (`-0.133` in the top-10% `ipSAE` tail; Spearman `0.944–0.987`, MAE `0.059`).
- The old `.tex` claim that dual ridge "automatically nulls" all 53.1% out-of-joint-span energy is **false** under blockwise-heterogeneous $\lambda_b$; it must be replaced by Theorem 1B.

---

## Theorem 2: Forward-vs-Adjoint Risk Theorem (`lam_floor` Spectral Condition-Number Bound)

### Assumptions
- **(A2.1)** Centered latent anchors $X_c \in \mathbb{R}^{N \times d_z}$ have thin SVD $X_c = U \Sigma V^\top$ with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$, Gram eigenvalues $\mu_k = \sigma_k^2$, population-scaled eigenvalues $s_k^2 = \sigma_k^2 / N$, and $\mu_{\max} = \sigma_1^2 = N s_1^2$.
- **(A2.2)** Block $b$ obeys $Y_c^{(b)} = X_c (W_{0,b})^\top + E_b$ with isotropic readout noise $\mathbb{E}[E_b^\top E_b] = N \tau_b^2 I_{D_b}$.

### Exact Theorem & Derivation
For ridge penalty $\lambda = N\gamma > 0$, $W_\lambda = (Y_c^{(b)})^\top U\,\operatorname{diag}\!\big(\frac{\sigma_k}{\sigma_k^2+\lambda}\big) V^\top$ acts on mode $k$ through **two asymmetric spectral filters**:
$$f_{\mathrm{fwd}}(s_k; \gamma) = \frac{s_k^2}{s_k^2 + \gamma} \quad\text{(forward prediction)}, \qquad f_{\mathrm{adj}}(s_k; \gamma) = \frac{s_k}{s_k^2 + \gamma} \quad\text{(Euclidean pullback } W_\lambda^\top g\text{)}.$$

1. **Forward LOO blindness to dead latent directions:** For an out-of-sample query $z \sim (\mu_z, \Sigma_z)$, mode $k$'s variance contribution to expected forward prediction MSE $\mathbb{E}\|\hat{Y}(z) - \bar{Y}(z)\|_2^2$ is weighted by $s_k^2$:
   $$\mathrm{Var}_{\mathrm{fwd}, k}(\gamma) = \frac{D_b \tau_b^2}{N} \left(\frac{s_k^2}{s_k^2 + \gamma}\right)^2 \;\le\; \frac{D_b \tau_b^2}{N}.$$
   Because $\frac{s_k^2}{s_k^2+\gamma} \in [0, 1]$ vanishes as $s_k \to 0$ and never exceeds $1$, forward LOO MSE pays almost no penalty for choosing tiny $\gamma$ (to shave $<0.006$ bias off high-SNR blocks like `g2_pre`) even when $s_k^2 \ll s_1^2$.

2. **Adjoint pullback explosion at $s_k = \sqrt{\gamma}$ (or $\sigma_k = \sqrt{\lambda}$):** When pulling back a readout cotangent $g \in \mathbb{R}^{D_b}$ into **unweighted Euclidean latent space** $\Delta z = W_\lambda^\top g$, the noise variance injected along dead direction $v_k$ loses the $s_k^2$ factor:
   $$\mathbb{E}\!\left[\langle v_k,\; (W_\lambda - \mathbb{E}W_\lambda)^\top g \rangle^2\right] = \frac{\tau_b^2 \|g\|_2^2}{N} \left(\frac{s_k}{s_k^2 + \gamma}\right)^2 = \tau_b^2 \|g\|_2^2 \left(\frac{\sigma_k}{\sigma_k^2 + \lambda}\right)^2.$$
   By AM–GM ($s_k^2 + \gamma \ge 2 s_k \sqrt{\gamma}$, equality at $s_k = \sqrt{\gamma}$), the adjoint noise gain peaks sharply on latent directions matching the regularization scale:
   $$\max_{s > 0} \left(\frac{s}{s^2 + \gamma}\right)^2 = \frac{1}{4\gamma} \quad \text{attained at } s_k = \sqrt{\gamma} \qquad \left(\text{equivalently } \max_{\sigma > 0}\left(\frac{\sigma}{\sigma^2+\lambda}\right)^2 = \frac{1}{4\lambda} \text{ at } \sigma_k = \sqrt{\lambda}\right).$$
   Worse, the legacy scaling $\lambda = a\,\mathrm{tr}_m = a\,\operatorname{tr}(\hat{\Sigma}_z) = O(1)$ does **not** scale with $N$, so $\gamma = \lambda / N = O(1/N)$ shrinks linearly with sample size and drives $\sqrt{\gamma}$ directly into COATI's $194/256$ near-zero cliff dimensions ($62/256$ active dims with $s_k^2 > 10^{-3} s_1^2$; stable rank $r_{\mathrm{stable}}(\hat{\Sigma}_z) \approx 16.04$).

3. **Exact $N$-Invariant Condition-Number Bound (`lam_floor`):** Enforcing the spectral floor (`grad_stitch_m2_lab.py:809`) for low-D latents ($d_z \le 1024$):
   $$\lambda_b \ge \lambda_{\mathrm{floor}} := \max\!\big(1.0\,\mathrm{tr}_m,\; \kappa_{\mathrm{floor}}\,\lambda_{\max}(K)\big), \qquad \kappa_{\mathrm{floor}} = 0.01,$$
   guarantees:
   - **$N$-invariance:** $\gamma_b = \lambda_b / N \ge \kappa_{\mathrm{floor}}\,\lambda_{\max}(\hat{\Sigma}_z) = 0.01\,s_1^2$ for all $N$.
   - **Exact condition-number cap:**
     $$\kappa(K + \lambda_b I_N) = \kappa(\hat{\Sigma}_z + \gamma_b I_{d_z}) = \frac{\lambda_{\max}(K) + \lambda_b}{\lambda_{\min}(K) + \lambda_b} \;\le\; 1 + \frac{\lambda_{\max}(K)}{\lambda_b} \;\le\; 1 + \frac{1}{\kappa_{\mathrm{floor}}} = \mathbf{101}.$$
   - **Exact adjoint noise ceiling:** $\max_k f_{\mathrm{adj}}(s_k; \gamma_b)^2 \le \frac{1}{4\gamma_b} \le \frac{25}{s_1^2}$, slashing worst-case adjoint cliff amplification on `g2_pre` by $>75\times$ relative to pre-fix $a = 0.01$.

### Empirical Verification (`B1` & `B2`, 7 Proteins + 3 Decoders)
- **COATI cliff collapse (`B1_coati_kappa_sweep`, 7-protein mean):**
  - Pre-fix ($\kappa_{\mathrm{floor}}=0$): `g2_pre` places **`94.72%`** (`94.23%–95.29%`) of $\|W_5\|_F^2$ in COATI's $194$ dead cliff dims (`g1_pre` up to `95.86%` on `2P15`, `77.04%` on `9O0Z`, `76.36%` on `3ZME`); mean `cliff_W_pct = 26.86%`, $\|W_5\|_F = 7.33$, mean `cond_bound = 2,123.7` (`1,517–3,326`).
  - Post-fix ($\kappa_{\mathrm{floor}}=0.01$): `cliff_W_pct` drops $41\times$ to **`0.66%`** (`0.53%–0.85%`; `g2_pre`: `94.72% -> 1.96%`, `g1_pre`: `35.82% -> 0.36%`), $\|W_5\|_F$ drops $6.5\times$ (`7.33 -> 1.13`), mean `cond_bound` drops $69\times$ (`2,123.7 -> 30.9`, strictly $\le 101$ per block), forward `surr_oof_rho` is unchanged (`0.6402 -> 0.6401`), `g2_R2` moves only `0.4173 -> 0.4118`, and OOF `lift_all` improves (`1.1282 -> 1.1351`).
  - Live 3D impact: 3-seed `9O0Z` `1hZ 1s` jumps `+0.057` (`0.592 -> 0.649`) with $7\times$ lower seed SD (`0.133 -> 0.019`); 3-seed `9THT` `1hZ 1s` wins `3/3` seeds (`0.437 -> 0.466`, `+0.029`).
- **$10\times$ hyperparameter insensitivity ($\kappa_{\mathrm{floor}} \in [0.003, 0.03]$):** Because $r_{\mathrm{stable}}(\hat{\Sigma}_z) \approx 16.04$ gives $1.0\,\mathrm{tr}_m / \mu_{\max} = 16.04/1200 = 0.0134$ at $N_{\mathrm{tr}}=1{,}200$, `k0003` and `k001_ours` are **identical** (`dir_rho = 0.5180`, `lift = 1.1351`, `cliff = 0.66%`), and raising $10\times$ to `k003` barely moves (`dir_rho = 0.5157`, `lift = 1.1277`, `surr_rho = 0.6402`, `cliff = 0.39%`). At $N > 1{,}604$, `0.01 * ev_max` supersedes `1.0 * tr_m` to maintain $N$-invariance.
- **Zero-cost harmlessness on well-conditioned decoders (`21ER/9THT/36EN` mean):**
  - `CDDD` ($368/512$ active): `prefix_0` vs `k001_ours` is **bit-for-bit identical** (`dir_rho = 0.6557`, `lift = 0.9878`, `cliff = 1.86%`).
  - `LOL-BO` ($106/256$ active): `prefix_0` vs `k001_ours` is **bit-for-bit identical** (`dir_rho = 0.7059`, `lift = 1.3470`, `cliff = 0.00%`).
- **Hidden-asymmetry discovery in 2-Hop `W_z2u_raw` (`B2`, `grad_stitch_m2_lab.py:2278`):** Hop 1 of `raw2hZ` (`Z -> U_ML3`) scaled $\lambda = a \cdot \operatorname{tr}(K)/d_z$ with $a \ge 0.03$ and **no `lam_floor`**. Since $\operatorname{tr}(K)/(d_z \mu_{\max}) = 16.04/256 = 0.06265$, LOO selected $a=0.03 \implies \lambda/\mu_{\max} = \mathbf{0.00188}$ ($\kappa \approx 533$, $5.3\times$ weaker than `0.01`), leaking **`26.54%–38.47%`** cliff energy across all 7 proteins at $N=1{,}500$ (`9THT: 26.54%`, `36EN: 26.60%`, `4ZZN: 30.52%`, `3ZME: 31.98%`, `2P15: 32.13%`, `9O0Z: 36.35%`, `21ER: 38.47%`; single views up to `61.78%`) and **`41.61%`** (`33.99%–64.06%`) at $N=10{,}500$ on `21ER`!

### Honest Limitations & Failure Boundaries
- The spectral floor is a global Tikhonov guard; if a future decoder placed high-SNR chemical edits along directions with $\sigma_k^2 < 0.01 \sigma_1^2$, $\kappa_{\mathrm{floor}}=0.01$ would damp them (mitigated by switching to Mahalanobis-natural steps $\Sigma_z W^\top g_G$, which replaces $\frac{s_k}{s_k^2+\gamma}$ with $\frac{s_k^3}{s_k^2+\gamma}$ at the cost of collapsing onto COATI's top PCs).
- `W_z2u_raw` in `grad_stitch_m2_lab.py` still requires the identical `0.01 * ev_max` floor before any future 2-Hop production run.

---

## Theorem 3: 1-Hop vs. 2-Hop Data Processing Inequality (Deconfounding Pullback vs. Screening) & Goodhart Threshold

### Assumptions
- **(A3.1)** For fixed protein $P$ and MSA, co-folding forms the Markov chain $Z \xrightarrow{\Psi_{\mathrm{PF}}} U_{\mathrm{ML3}} \xrightarrow{\text{Diffusion}} G_{\mathrm{post}}$, where $\Psi_{\mathrm{PF}}$ is a deterministic nonlinear Pairformer map.
- **(A3.2)** For candidate screening ($K$ candidates $\to$ top $m$, selection fraction $p = m/K$), standardized true quality $Y$ and surrogate score $\hat{Y}$ are jointly Gaussian (in rank-normal scores) with correlation $\rho = \operatorname{Corr}(Y, \hat{Y}) \in [0,1]$, i.e., $\hat{Y} = \rho Y + \sqrt{1-\rho^2}\,\eta$ ($\eta \perp Y$), and unseen co-folder quality incurs a Goodhart exploitation penalty $\beta > 0$ per unit of surrogate error $\eta$: $Y_{\mathrm{unseen}} = Y - \beta \eta$.

### Exact Theorem & Derivation

#### Part A (Data Processing Inequality for Gradient Pullback)
Because $U_{\mathrm{ML3}} = \Psi_{\mathrm{PF}}(Z)$ is a function of $Z$, composing linear Hop 1 ($W_{Z\to U} \in \mathbb{R}^{D_U \times d_z}$) with linear Hop 2 ($W_{U\to G} \in \mathbb{R}^{D_G \times D_U}$) produces a **single linear map** $W_{2\mathrm{h}} = W_{U\to G} W_{Z\to U} \in \mathbb{R}^{D_G \times d_z}$.
1. **Information bottleneck:** By the Data Processing Inequality, any linear bottleneck $\hat{U}(Z) = W_{Z\to U} Z$ satisfies $I(Z; G_{\mathrm{post}}) \ge I(\hat{U}(Z); G_{\mathrm{post}})$: routing gradient pullbacks through a linear approximation of Pairformer **cannot create new molecule-update gradient information** beyond $Z$ itself.
2. **Strict population suboptimality + high-D variance:** Within the class of linear maps $\mathcal{Z} \to \mathcal{G}_{\mathrm{post}}$, $W_{1\mathrm{h}}^\star = \operatorname{Cov}(G, Z)\Sigma_Z^+$ uniquely minimizes $\mathbb{E}\|G - \mu_G - W(Z-\mu_Z)\|_2^2$. In contrast,
   $$W_{2\mathrm{h}}^\star = W_{U\to G}^\star W_{Z\to U}^\star = W_{1\mathrm{h}}^\star - \operatorname{Cov}(G - W_{U\to G}^\star U,\; Z)\,\Sigma_Z^+,$$
   which incurs non-zero **composition bias** whenever $\Psi_{\mathrm{PF}}$ is nonlinear, double ridge shrinkage across two hops, and additional finite-sample variance from fitting $W_{U\to G}$ in $D_U = 29{,}184\text{–}71{,}424$ dimensions from $N=1{,}500$ anchors.

#### Part B (Why Pairformer Helps ONLY in Nonlinear Candidate Screening + Exact Goodhart Threshold)
During `K -> m` screening, candidate SMILES $c_j$ are passed through the **exact nonlinear Pairformer** $U_j = \Psi_{\mathrm{PF}}(c_j)$ (no Hop 1 linearization!), then scored via $L(\hat{G}_{2\mathrm{h}}(U_j))$. Because $\Psi_{\mathrm{PF}}$ computes nonlinear 3D protein–ligand attention, $\rho_{2\mathrm{h}} = \operatorname{Corr}(Y, \hat{Y}_{2\mathrm{h}}) > \rho_{1\mathrm{h}} = \operatorname{Corr}(Y, \hat{Y}_{1\mathrm{h}})$.

Under **(A3.2)**, selecting the top $p = m/K$ fraction by $\hat{Y}$ yields the exact truncated-normal moments:
$$\mathbb{E}\big[Y \mid \hat{Y} > \Phi^{-1}(1-p)\big] = \rho\,\iota(p), \qquad \mathbb{E}\big[\eta \mid \hat{Y} > \Phi^{-1}(1-p)\big] = \sqrt{1-\rho^2}\,\iota(p),$$
where $\iota(p) := \frac{\phi(\Phi^{-1}(1-p))}{p}$ is the selection intensity ($\iota(10/40) = 1.271$). The expected unseen co-folder gain of `K -> m` screening over unscreened proposal (`direct`) is therefore:
$$\Delta Y_{\mathrm{unseen}}^{\mathrm{screen}}(\rho) = \iota(p)\,\big(\rho - \beta\sqrt{1-\rho^2}\big),$$
which is strictly positive **if and only if** the surrogate's OOF correlation exceeds the **Goodhart / Winner's Curse threshold**:
$$\rho \;>\; \rho_{\mathrm{crit}}(\beta) := \frac{\beta}{\sqrt{1+\beta^2}}.$$
On tight steric pockets (high $\beta$, where 2D-plausible bulges have large positive $\eta$ under linear $Z$-scoring but clash in 3D), $\rho_{1\mathrm{h}} < \rho_{\mathrm{crit}}(\beta) < \rho_{2\mathrm{h}}$: linear `1hZ` screening *degrades* unseen 3D quality below unscreened `direct`, whereas Pairformer screening (`1hZScr`) crosses $\rho_{\mathrm{crit}}$ and unlocks positive net gain!

### Empirical Verification
- **DPI on pullback gradients (`B3`, 7-protein OOF means across ALL 3 objectives):**
  - `balanced`: `1hZ_fix` beats `raw2hZ_fix` on `lift_all` (**`1.1351` vs. `1.0869`**), `lift_elite` (**`1.1418` vs. `1.0886`**), `shell_lift` (**`1.5184` vs. `1.4759`**), and `dir_rho` (`0.5180` vs. `0.5171`).
  - `affinity`: `1hZ_fix` beats `raw2hZ_fix` on `lift_all` (**`1.6532` vs. `1.6193`**), `lift_elite` (**`1.6366` vs. `1.5710`**), `shell_lift` (**`2.3163` vs. `2.2694`**).
  - `interface`: `1hZ_fix` beats `raw2hZ_fix` on `lift_all` (**`0.4131` vs. `0.3736`**), `lift_elite` (**`0.3982` vs. `0.3208`**), `shell_lift` (**`0.5979` vs. `0.5791`**).
  - **Live zero-screening proof (`3ZME s=0`, `--propose-mode direct`):** Removing `40 -> 10` screening, cliff-fixed `1hZ direct` achieves `4M = 0.660` (`13.7` MMFF), **beating `raw2hZ direct` (`0.596`, `20.4` MMFF) by `+0.064`**!
- **Pairformer screening lift (`B3`, 7/7 proteins):** `surr_oof_rho` (`L_head`) rises from `1hZ_fix` `0.6401` to `2hZ_trunk` **`0.7349`** (**`+0.054` to `+0.138`**, mean `+0.095`): `9THT +0.0538`, `36EN +0.0559`, `9O0Z +0.0926`, `21ER +0.0971`, `3ZME +0.1128`, `4ZZN +0.1135`, `2P15 +0.1378`.
- **Exact Goodhart threshold confirmed on `3ZME s=0` vs. other targets (live `m2_oof_rho` on full $J$):**
  - **`3ZME` (tight steric pocket, $\rho_J$ below threshold):** `1hZ` has the lowest live $\rho_J = \mathbf{0.387}$ (`surr_rho = 0.597`). Linear `40->10` screening collapses `1hZ 1s` to **`0.549`** (`33.2` MMFF) – **`-0.111` below zero-screening `1hZ direct` (`0.660`, `13.7` MMFF)!** Swapping only the `40->10` screen to Pairformer (`1hZScr`, lifting $\rho_J$ to **`0.535`**, `surr_rho` to `0.710`) surges to **`0.710`** (`16.9` MMFF, `100%` PB75 – all-time `3ZME` record, `+0.161` over linear-screened `1hZ`, beating 2-Hop `0.689`/`0.702`)!
  - **`21ER s=1`:** `1hZScr` ($\rho_J = 0.605$ vs. $0.497$) gains `+0.051` (`0.744` vs. `0.693`).
  - **`9O0Z s=1,2`:** `1hZ` already exceeds threshold ($\rho_J = 0.485\text{–}0.490$), so pure `1hZ 1s` (`0.666`, `0.652`) beats `1hZScr` (`0.650`, `0.613`).
  - **`9THT s=0` (bimodal):** Smallest Pairformer lift (`+0.051` on $\rho_J$: `0.457 -> 0.508`), yielding zero live gain (`1hZScr 1s = 0.573` vs. `1hZ 1s = 0.578`).

### Honest Limitations & Failure Boundaries
- `1hZScr` requires Pairformer forward passes on 40 candidates/round (zero diffusion, ~2–5 s/round GPU), so pure `1hZ 1s` is the zero-Pairformer default and `1hZScr` should be triggered automatically by a free CPU pre-check whenever 5-fold OOF $\rho_J < 0.45$.
- If $U_{\mathrm{ML3}}$ is trained on $10\times$ more unpaired trunks ($N_1 = 10{,}500$) than folded post-anchors ($N_2 = 200$), semi-supervised 2-Hop can reduce Hop 1 variance, though $D_U$-dimensional Hop 2 variance dominates at small $N_2$.

---

## Theorem 4: Why Single-Step (`1s`) Beats 24-Step (`msSat`) Post-Cliff-Fix (Trust-Region Breakdown + Pre-Fix Saturation Artifact)

### Assumptions
- **(A4.1)** Inner `msSat` ascent (`grad_stitch_m2_lab.py:1553–1590`) starts from anchor $z_0$ at exact readout $G_0 = G_{\mathrm{true}}(z_0)$ and iterates $t = 1,\dots,24$ with $\eta = 0.03\,z_{\mathrm{rms}}$, Euclidean ball cap $r_{\max} = 0.50\,z_{\mathrm{rms}}$, and saturation freeze $A_t = A_{t-1} \cap \{\max(\widehat{\mathrm{ipSAE}}_t, \widehat{\mathrm{AffP}}_t) < 0.92\}$:
  $$z_{t+1} = z_0 + \Pi_{B(0, r_{\max})}\!\left(z_t - z_0 + \eta\,\mathbf{1}_{A_t}\,\frac{W^\top \nabla_G L(G_t)}{\|W^\top \nabla_G L(G_t)\|_2}\right), \qquad G_t = G_0 + W(z_t - z_0).$$
- **(A4.2)** The true noise-averaged readout $\bar{\Phi}_P$ has $L_H$-Lipschitz Jacobian: $\|J_{\bar{\Phi}_P}(z) - J_{\bar{\Phi}_P}(z_0)\|_{\mathrm{op}} \le L_H \|z - z_0\|_2$.

### Exact Theorem & Derivation

#### Part A (Linearization Trust-Region Breakdown vs. Exact-Anchor `1s`)
Let $\delta_t := z_t - z_0$. By Taylor's theorem with remainder:
$$\bar{\Phi}_P(z_t) - G_t = \underbrace{\big(J_{\bar{\Phi}_P}(z_0) - W\big)\delta_t}_{\text{linear bias } O(\|\delta_t\|)} + \underbrace{R_2(\delta_t)}_{\text{curvature error } \le \frac{L_H}{2}\|\delta_t\|_2^2}.$$
- **At $t = 1$ (`1s`):** The gradient $g_G(z_0) = \nabla_G L(G_{\mathrm{true}}(z_0))$ is evaluated at the **exact folded readout** $G_0$ with **zero forward-extrapolation error** ($\bar{\Phi}_P(z_0) - G_0 = 0$). Step length is then explored *post-hoc* along this exact tangent ray via `step_mults` $= (0.20, 0.45, 0.75)\,z_{\mathrm{step}}$.
- **At $t = 16\text{–}24$ (`msSat`, post-cliff-fix):** With the cliff fixed, $\|W_5\|_F$ drops $6.5\times$ (`7.33 -> 1.13`), so predicted readout excursions $\|W\delta_t\|_2$ stay physically calibrated and **never reach `sat_gate = 0.92`** (`active_frac` $\approx 1.00$). Every trajectory therefore marches to the ball boundary $\|\delta_{24}\|_2 = r_{\max} = 0.50\,z_{\mathrm{rms}}$ ($16.7\times$ farther than $t=1$, magnifying quadratic linearization error $\|\delta_t\|_2^2$ by **$278\times$**!) and leaves COATI's thin hyperspherical shell (since $\mathbb{E}\|z_0 + \delta\|_2^2 = \|z_0\|_2^2 + \|\delta\|_2^2$ for tangential steps, inflating $\|z_t\|/\|z_0\| \approx \sqrt{1 + (r_{\max}/\|z_0\|)^2}$). Evaluating $\nabla_G L(G_t)$ at this extrapolated phantom readout rotates the cumulative direction $\delta_{24}$ away from the true ascent direction, hitting **elite anchors hardest** because high-scoring tight binders sit in the highest-curvature pockets (largest $L_H$).

#### Part B (Proof of the Pre-Fix Saturation Band-Aid Artifact)
Pre-cliff-fix, `W_5` (`g2_pre`) placed `94.7%` of its norm in COATI's dead cliff subspace ($\|W_5\|_F = 7.33$). Each normalized step $\Delta z_t$ therefore injected huge dead-subspace excursions, driving two coupled artifacts:
1. Active-subspace Mahalanobis norm $d_M(z_t) = \frac{1}{\sqrt{k_{50}}}\|\Sigma_{50k}^{-1/2}(z_t - \mu_{50k})\|_2$ exploded $8\times$ faster (`2.60 -> 20.97` vs. post-fix `1.03 -> 2.26`).
2. Inflated $\|W_5 \delta_t\|$ rapidly pushed $\widehat{\mathrm{AffP}}_t \ge 0.92$, saturating the broken `g2_pre` gradient ($\sigma'(u) \to 0$) and tripping `sat_gate` early (`active_frac` dropped to `0.579` overall and `0.000–0.200` on `2P15`/`3ZME`/`9O0Z`). This accidentally silenced the corrupted cliff block on `9THT`/`2P15`, creating the **illusion** that 24-step `msSat` outperformed `1s`! Once the cliff fix repaired `W_5` at $t=1$, that band-aid became obsolete and pure trust-region breakdown took over.

### Empirical Verification
- **Live 5-protein, 10-run paired reversal (`RESULTS.md`, all cliff-fixed `1hZ 1s` vs. `1hZ msSat` runs):**
  - `1s` beats `msSat` on **`8/10` runs** and **`5/5` proteins** (`9THT s=0: 0.578 vs 0.596`, `s=1: 0.443 vs 0.330`, `s=2: 0.376 vs 0.361`; `9O0Z s=0: 0.628 vs 0.538`, `s=1: 0.666 vs 0.640`, `s=2: 0.652 vs 0.521`; `36EN s=0: 0.513 vs 0.472`, `s=1: 0.443 vs 0.455`; `21ER s=1: 0.693 vs 0.675`; `3ZME s=0: 0.549 vs 0.509`).
  - Run-level mean `4M`: **`0.5541`** vs. **`0.5097`** ($\Delta = \mathbf{+0.0444}$, SD $= 0.0509$, paired $t_9 = \mathbf{2.76}$, two-sided $p = 0.0221$).
  - Protein-level mean `4M`: **`0.5669`** vs. **`0.5286`** ($\Delta = +0.0383$, `5/5` wins, $t_4 = 3.17$).
  - On ALL 5 proteins live, post-fix `ms_active_end = 1.00` (saturation gate literally never fired!).
- **`B4` 7-protein trajectory proof ($t = 1 \to 24$):**

| Step $t$ | Pre-Fix `dir_rho` | Pre-Fix `lift_elite` | Pre-Fix `active` | Pre-Fix $d_M$ | Post-Fix `dir_rho` | Post-Fix `lift_all` | Post-Fix `lift_elite` | Post-Fix `active` | Post-Fix $d_M$ | Post-Fix $\|z_t\|/\|z_0\|$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `t1` | `0.5265` | `1.1372` | `1.000` | `2.597` | **`0.5180`** | `1.1351` | `1.1418` | `1.000` | `1.033` | `1.0008` |
| `t4` | `0.5006` | `1.0985` | `0.993` | `9.186` | `0.5136` | `1.1346` | `1.1515` | `1.000` | `1.140` | `1.0072` |
| `t8` | `0.4551` | `0.9536` | `0.745` | `15.708` | `0.5078` | **`1.1492`** | **`1.1710`** | `1.000` | `1.422` | `1.0248` |
| `t16` | `0.3821` | `0.8891` | `0.593` | **`20.972`** | `0.4957` | `1.0869` | `1.1077` | `0.997` | `2.188` | `1.0879` |
| `t24` | `0.3531` | `0.8703` | `0.579` | `19.793` | **`0.4885`** | **`1.0522`** | **`1.0427`** | **`0.991`** | **`2.261`** | **`1.0975`** |

Post-fix `dir_rho` decays **strictly monotonically** (`0.5180 -> 0.4885`), and while `lift_elite` nudges up slightly at $t=8$ (`1.1418 -> 1.1710` inside $d_M \le 1.42$), checkpoints `(8, 16, 24)` spend 67% of proposals at $t=16, 24$ where `lift_elite` collapses to `1.0427` (`-0.099` vs. `t=1`) and `norm_ratio` reaches `1.0975`.

### Honest Limitations & Failure Boundaries
- Short trust-capped walks ($t \le 8$, $r_{\max} \le 0.25\,z_{\mathrm{rms}}$, projected onto COATI's norm shell) remain a plausible minor refinement for severely imbalanced objectives (e.g., `affinity`-only) where objective handoff occurs before quadratic error dominates; our claim specifically falsifies 24-step `msSat` at $r_{\max}=0.50\,z_{\mathrm{rms}}$.

---

## Theorem 5: Sample-Complexity & Jacobian-Roughness Defense of Closed-Form Linear Ridge over Nonlinear Bridges (`NNMLP`) & CCA

### Assumptions
- **(A5.1)** On COATI's active subspace of dimension $d_{\mathrm{active}}$ (`62/256`; effective ridge dimension $d_{\mathrm{eff}} = 53.4$ mean across 7p), the noise-averaged readout admits a smooth Taylor expansion $\bar{\Phi}_P(z) = \mu_G + W_1 (z-\mu_z) + \frac{1}{2}Q[z-\mu_z, z-\mu_z] + o(\|z-\mu_z\|^2)$ with local Jacobian $J_{\bar{\Phi}_P}(z) = W_1 + Q(z-\mu_z)$.
- **(A5.2)** Along a fixed readout cotangent $g$, the linear directional signal-to-noise ratio is $\mathrm{SNR}_g := \frac{\mathrm{Var}(g^\top W_1 z)}{\mathrm{Var}(g^\top \varepsilon)}$ (measured 7p mean $\mathrm{SNR}_g = 0.436$, range `0.326–0.584`).

### Exact Theorem & Derivation

#### Part A (Sobolev $H^1$ vs. $L^2$ Loss Mismatch & Crossover Scaling $N \gg d_{\mathrm{active}}^2 / \mathrm{SNR}_g$)
Training a nonlinear bridge $\hat{f}_\theta: \mathbb{R}^{d_z} \to \mathbb{R}^{D_G}$ by $L^2$ MSE minimizes function error $\mathbb{E}\|\hat{f}_\theta(z) - G\|_2^2$, whereas gradient stitching uses its **input Jacobian** $J_{\hat{f}_\theta}(z) = \partial \hat{f}_\theta / \partial z$ ($H^1$ Sobolev accuracy). A spurious learned ripple of amplitude $\epsilon$ at spatial frequency $\omega$ adds only $\epsilon^2$ to $L^2$ loss yet injects $\omega^2 \epsilon^2$ into the Jacobian pullback!

Comparing expected Jacobian MSE (normalized by linear signal power) for a linear bridge vs. any smooth nonlinear bridge estimating state-dependent Jacobian curvature $Q \in \mathbb{R}^{d_{\mathrm{active}} \times d_{\mathrm{active}}}$:
1. **Closed-form linear ridge (`RawDual`):** Estimates $d_{\mathrm{eff}}$ linear parameters per output direction. By fixed-design ridge theory (Hsu, Kakade & Zhang 2012):
   $$\mathcal{E}_{\mathrm{grad}}^{\mathrm{lin}}(N) \;\approx\; \underbrace{\beta_{\mathrm{curv}}^2}_{\text{omitted } \mathbb{E}\|Q(z-\mu_z)\|^2} \;+\; \underbrace{\frac{d_{\mathrm{eff}}}{N \cdot \mathrm{SNR}_g}}_{\text{linear variance}}, \qquad \cos^2(\hat{g}_z, g_z^\star) \approx \left(1 + \beta_{\mathrm{curv}}^2 + \frac{d_{\mathrm{eff}}}{N \cdot \mathrm{SNR}_g}\right)^{-1}.$$
2. **Smooth nonlinear bridge (quadratic lower bound / 2-layer MLP):** Learning the symmetric curvature tensor $Q$ requires estimating $\frac{1}{2} d_{\mathrm{active}}(d_{\mathrm{active}}+1) = \Theta(d_{\mathrm{active}}^2)$ independent second-order entries per readout direction (while `NNMLP_fair` carries $2.2\text{M}\text{–}4.0\text{M}$ parameters on $N_{\mathrm{tr}}=1{,}200$ anchors!). Even an information-theoretically optimal quadratic estimator incurs gradient-estimation variance:
   $$\mathrm{Var}_{\mathrm{grad}}^{\mathrm{nonlin}}(N) = \Omega\!\left(\frac{d_{\mathrm{active}}^2}{N \cdot \mathrm{SNR}_g}\right) \qquad \Big(\text{minimax nonparametric } C^2 \text{ rate: } \Omega\!\big(N^{-\frac{2}{d_{\mathrm{active}}+4}}\big)\Big).$$
3. **Exact Crossover Condition:** A nonlinear bridge overtakes closed-form linear ridge in expected Jacobian accuracy only when its curvature-estimation variance drops below linear ridge's curvature bias $\beta_{\mathrm{curv}}^2$:
   $$\frac{d_{\mathrm{active}}^2}{N \cdot \mathrm{SNR}_g} \;\lesssim\; \beta_{\mathrm{curv}}^2 \quad\Longleftrightarrow\quad N \;\gg\; \frac{d_{\mathrm{active}}^2}{\mathrm{SNR}_g \cdot \beta_{\mathrm{curv}}^2} \;\sim\; \frac{d_{\mathrm{active}}^2}{\mathrm{SNR}_g}.$$
   **Substituting our measured constants** ($d_{\mathrm{active}} = 62$, $d_{\mathrm{eff}} = 53.4$, $\mathrm{SNR}_g = 0.436$):
   - Linear ridge threshold: $d_{\mathrm{eff}}/\mathrm{SNR}_g \approx 122$ (so $N=1{,}200$ is $10\times$ above threshold: variance term $\approx 0.102$, accurately matching empirical split-half stability $0.449 \to 0.758$ across $N=100\text{–}600$).
   - Nonlinear Jacobian threshold: even for $\beta_{\mathrm{curv}}^2 = 1$, $\frac{d_{\mathrm{active}}^2/2}{\mathrm{SNR}_g} \approx 4{,}400$; for realistic fractional curvature $\beta_{\mathrm{curv}}^2 \approx 0.15\text{–}0.30$, **$N \gtrsim 15{,}000\text{–}30{,}000$ folded anchors** ($10\text{–}20\times$ above our $1{,}500$-anchor regime!).

#### Part B (Why Unwhitened `RawDual` Also Beats CCA / `MRCCA` / `SplitMRCCA`)
CCA whitens the target readout by $\hat{\Sigma}_G^{-1/2}$ to optimize whitened conditional NLL (`cond_nll`). Because $G_{\mathrm{post}}$ has effective rank only `6.6–22.6` inside `4,224–9,856` dimensions, $\hat{\Sigma}_G^{-1/2}$ amplifies noisy trailing readout modes and lets high-SNR affinity blocks (`256` D) hijack regularization from confidence blocks (`4,992–9,600` D). Since Boltz-2's frozen heads consume **raw unwhitened** $G_{\mathrm{post}}$, unwhitened blockwise Euclidean ridge matches the true downstream head geometry directly.

### Empirical Verification (`B5_nnmlp_fairness`, 4 Proteins + Live 5-Oracle Audits)
- **De-handicapped `NNMLP_fair` audit (`21ER`, `9O0Z`, `9THT`, `3ZME`):** Removing both original handicaps (replacing per-coord `1/sx` with isotropic RMS $X/x_{\mathrm{rms}}$ + separate Conf/Aff heads + `Dropout(0.3)` + cosine LR + `wd` $\in \{0.05, 0.3, 1.0\}$) raised MLP `dir_spearman` by `+0.090` (`0.2118 -> 0.3015`) and `lift_all` by `+0.341` (`0.8206 -> 1.1620`). **Yet `RawDual_fix` still dominates `NNMLP_fair` by `+0.208` `dir_spearman` on `4/4` proteins and `+0.233` `shell_spearman` on `4/4` proteins:**

| Bridge (4-Protein OOF Mean: `21ER, 9O0Z, 9THT, 3ZME`) | `dir_spearman` (per-target range) | `shell_spearman` | `lift_all` | `lift_elite` | 5-Fold CPU Fit Time |
| --- | --- | --- | --- | --- | --- |
| `NNMLP_orig` (z-score, joint MSE, `wd=0.02`) | `0.2118` (`0.180–0.249`) | `0.2296` | `0.8206` | `0.7138` | `34.1 s` |
| `NNMLP_fair` (iso-RMS, split heads, `wd=0.05`) | `0.3015` (`0.286–0.319`) | `0.3110` | `1.1308` | `1.0991` | `50.2 s` |
| `NNMLP_fair` (iso-RMS, split heads, `wd=0.30`) | `0.3014` (`0.287–0.316`) | `0.3103` | **`1.1620`** | `1.1010` | `50.5 s` |
| `NNMLP_fair` (iso-RMS, split heads, `wd=1.00`) | `0.3012` (`0.287–0.313`) | `0.3042` | `1.1237` | `1.0890` | `51.1 s` |
| **`RawDual_fix` (closed-form, $\kappa_{\mathrm{floor}}=0.01$)** | **`0.5090` (`0.468–0.534`)** | **`0.5439`** | `1.0860` | **`1.1138`** | **`~0.34 s` (`~150x` faster!)** |

*(Timing note: `~0.34 s` is 5-fold primal SVD on $1{,}200 \times 256$, `~150x` faster than `NNMLP_fair`'s `50.5 s`; unshared $N\times N$ dual `eigh` is `0.38 s`/fold = `1.9 s` for 5 folds, still `~27x` faster.)*
- **Live 5-oracle sweep (post-cliff-fix):** Cliff-fixed `1hZ RawDual 1s` now beats `NNMLP` on **`4/4` audited proteins**: `21ER` (`0.893` / `0.707` vs. `0.839` / `0.706`, and `NNMLP` collapses `-0.196` under `msSat` to `0.643`), `9THT` (`0.578` vs. `0.495`), `36EN` (`0.513` vs. `0.436`), and **`9O0Z` (`0.628` vs. `0.606`, inverting the pre-cliff-fix exception!)**.
- **CCA live comparison:** `2hRev SplitMRCCA 1s` overfits Boltz-2 on `21ER` (`BZ 0.850` vs. unseen `PX 0.430 / Chai 0.319 / OF3 0.345`, `4M = 0.486`), whereas `RawDual` generalizes uniformly across all 4 co-folders.

### Honest Limitations & Failure Boundaries
- Notice transparently in `B5`: `NNMLP_fair` (`wd=0.3`) slightly edges out `RawDual_fix` on top-1 `lift_all` (`1.1620` vs. `1.0860`), driven entirely by noisy random starts (`lift_low = 1.2231` vs. `1.0582`), whereas `RawDual_fix` wins on `lift_elite` (`1.1138` vs. `1.1010`), wins `dir_spearman` by `+0.208` across all 15 neighbors (`4/4` targets), and wins live end-to-end 3D audits on `4/4` targets.
- If a single target has $N \gg d_{\mathrm{active}}^2 / \mathrm{SNR}_g$ ($\gtrsim 15\text{k–}30\text{k}$ folded anchors, or a congeneric series with $d_{\mathrm{active}} \le 10$), a Jacobian-regularized nonlinear bridge is predicted to overtake linear ridge.

---

## Theorem 6: Bimodal Mixture-of-Modes Bias-Variance Theorem (`36EN`/`9THT`) & Voronoi-Cell Decoding / `K -> 10` Screening Theory

### Assumptions
- **(A6.1) Mixture-of-modes generative model:** Let $M \in \{0, 1\}$ indicate whether Boltz-2 places the ligand inside the target pocket (`pkt_occ >= 0.25`, $M=1$, probability $\pi$) or at an off-pocket decoy site ($M=0$, probability $1-\pi$). Within each mode $m \in \{0,1\}$, $\mathbb{E}[G \mid Z, M=m] = \mu_{G,m} + W_m(Z - \mu_{Z,m})$ with mode covariances $\Sigma_{Z,m}$ and mode difference $\Delta\mu_G := \mu_{G,1} - \mu_{G,0}$, $\Delta\mu_Z := \mu_{Z,1} - \mu_{Z,0}$.
- **(A6.2) Discrete decoder Voronoi tessellation:** Pretrained decoder $D: \mathbb{R}^{d_z} \to \mathcal{M}$ partitions latent space into discrete Voronoi cells $V_m := \{z : D(z) = m\}$. Local covariance-matched decoding around $z_{\mathrm{prop}}$ draws $K$ distinct valid molecules whose true scores have Voronoi discretization variance $\sigma_{\mathrm{dec}}^2$.

### Exact Theorem & Derivation

#### Part A (Exact Global Slope Contamination & Bias-Variance Tradeoff on Bimodal Targets)
Applying the Law of Total Covariance to $\operatorname{Cov}(Z, G) = \mathbb{E}[\operatorname{Cov}(Z, G \mid M)] + \operatorname{Cov}(\mathbb{E}[Z \mid M], \mathbb{E}[G \mid M])$ gives:
$$\operatorname{Cov}(Z, G) = \pi \Sigma_{Z,1} W_1^\top + (1-\pi)\Sigma_{Z,0} W_0^\top + \operatorname{Cov}(Z, M)\,\Delta\mu_G^\top,$$
where $\operatorname{Cov}(Z, M) = \pi(1-\pi)\Delta\mu_Z$. Multiplying by $\Sigma_Z^{-1}$ yields the **exact global slope identity** (written in row-vector map form $W_{\mathrm{global}}^\top \in \mathbb{R}^{d_z \times D_G}$, matching `W_x2g`):
$$W_{\mathrm{global}}^\top \;=\; \Sigma_Z^{-1}\!\Big(\pi \Sigma_{Z,1} W_1^\top + (1-\pi)\Sigma_{Z,0} W_0^\top + \operatorname{Cov}(Z, M)\,\Delta\mu_G^\top\Big).$$
Under equal within-mode covariance $\Sigma_{Z,1} = \Sigma_{Z,0} = \Sigma_w$ with small between-mode latent shift ($\Sigma_Z = \Sigma_w + \pi(1-\pi)\Delta\mu_Z\Delta\mu_Z^\top \approx \Sigma_w$, exact up to a rank-1 Sherman–Morrison rescaling along $\Delta\mu_Z$), this simplifies directly to:
$$W_{\mathrm{global}}^\top \;\approx\; \underbrace{\pi W_1^\top}_{\text{attenuated in-pocket slope}} \;+\; \underbrace{(1-\pi) W_0^\top}_{\text{decoy-mode contamination}} \;+\; \underbrace{\Sigma_Z^{-1}\operatorname{Cov}(Z, M)\,\Delta\mu_G^\top}_{\text{rank-1 pocket-entry LDA direction}}.$$

This single equation explains three empirical phenomena simultaneously:
1. **Unimodal vs. bimodal split:** When $\pi \approx 1$ (`5/7` proteins: $\pi \in [0.966, 1.000]$), contamination $(1-\pi)W_0^\top \approx 0$. On severely bimodal **`36EN`** ($\pi = 0.331$, `66.9%` off-pocket) and **`9THT`** ($\pi = 0.475$, `52.5%` off-pocket), **$52.5\%\text{–}66.9\%$** of the global slope points toward optimizing binding at a decoy site!
2. **Why `Base_GP_Full` wins `36EN s=0` (`0.581` vs. `0.513`) yet loses `36EN s=1` (`0.464` vs. `0.579`):** An online RBF GP uses a local kernel $k(h, h') = \exp(-\|h-h'\|^2/(2\ell^2))$ that exponentially suppresses decoy anchors once an in-pocket seed is found (avoiding $(1-\pi)W_0^\top$), at the cost of high cold-start variance when initial seeds land off-pocket.
3. **Why post-hoc filtering (`soft20`) and reweighting ($w_{\mathrm{off}}=0.10$) hit a finite-$N$ variance wall at $N=1{,}500$:**
   - Hard filtering `in_pocket_soft20` cuts squared decoy weight $(1-\pi)^2$ by $11.2\times$ (`0.448 -> 0.040`) while keeping a $20\%$ contrast margin for the rank-1 LDA entry term $\Sigma_Z^{-1}\operatorname{Cov}(Z,M)\Delta\mu_G^\top$, **but** shrinks training anchors on `36EN` to $N_{\mathrm{eff}} = 619$ (`496` in-pocket).
   - Importance weighting all $1{,}500$ anchors with $w_{\mathrm{off}} = 0.10$ has Kish effective sample size
     $$N_{\mathrm{eff}}(w) = \frac{(N_1 + w_{\mathrm{off}} N_0)^2}{N_1 + w_{\mathrm{off}}^2 N_0} = \frac{(496 + 0.10 \times 1004)^2}{496 + 0.01 \times 1004} \approx \mathbf{703}.$$
   - Both reduce $N_{\mathrm{eff}}$ by $2.1\text{–}3.0\times$, inflating gradient variance $\frac{d_{\mathrm{eff}}}{N_{\mathrm{eff}}\,\mathrm{SNR}_g}$ on `36EN` ($d_{\mathrm{eff}}=47.4$, $\mathrm{SNR}_g=0.507$).
   - **Falsifiable prediction for the in-flight $N=1{,}500$ in-pocket `36EN` experiment ($\sim 4{,}500$ total folds):** Harvesting $N_1 \approx 1{,}500$ in-pocket anchors (plus a small contrast margin) eliminates **both** the $66.9\%$ decoy contamination $(1-\pi)W_0^\top$ and the $2.5\times$ variance inflation, predicting convergence toward `Base_GP_Full` (`0.581`) with stable in-pocket occupancy (`px_pkt_occ > 70%` across seeds, vs. `10%–52%` under contaminated `1,500`-anchor fits).

#### Part B (Voronoi-Cell Decoding Geometry & the `K -> 10` Stitched Screening Tradeoff)
1. **Why COATI's discrete Voronoi cells starve 1D `direct` ray decoding:** Along a single 1D deterministic ray $z_a + \alpha s \hat{d}_a$ ($\alpha \in \{0.45, 0.75, 0.20, 1.05, 1.35\}$), short steps stay trapped inside the anchor's own Voronoi cell $V_{m_a}$ (re-decoding the excluded anchor SMILES), while longer steps in $d_{\mathrm{active}} = 62$ dimensions frequently traverse invalid SMILES, PAINS/Brenk filters, or already-visited Tanimoto neighbors (`>0.80`). Sampling a local covariance-matched ball $z_{\mathrm{prop}} + \sigma \Sigma_{\mathrm{coati}}^{1/2}\xi$ ($\sigma \in \{0.08, 0.18, 0.30\}$) probes a $d_{\mathrm{active}}$-dimensional volume around $z_{\mathrm{prop}}$, crossing adjacent Voronoi faces $\partial V_m$ to guarantee full-budget ($170/170$) novel drug-like proposals!
2. **Exact Goodhart vs. Variance-Reduction Tradeoff for `K -> m` Screening:** Given a local Voronoi pool of $K \ge m = 10$ novel decoded candidates around the gradient target (with discretization variance $\sigma_{\mathrm{dec}}^2$), ranking by stitched surrogate $\hat{Y}$ (correlation $\rho$, unseen Goodhart penalty $\beta$) yields net unseen gain over unscreened neighborhood decoding ($K = m = 10$):
   $$\Delta Y_{\mathrm{unseen}}(K \to m) \;=\; \sigma_{\mathrm{dec}} \cdot \iota\!\left(\frac{m}{K}\right) \cdot \big(\rho - \beta\sqrt{1-\rho^2}\big), \qquad \iota(p) = \frac{\phi(\Phi^{-1}(1-p))}{p} \approx \sqrt{2\ln(K/m)}.$$
   - **When $\rho > \rho_{\mathrm{crit}}(\beta)$:** Oversampling $K > m$ cancels discrete Voronoi noise $\sigma_{\mathrm{dec}}$ with logarithmic returns ($\iota(10/10)=0$, $\iota(10/20)=0.798$, $\iota(10/40)=1.271$).
   - **When $\rho < \rho_{\mathrm{crit}}(\beta)$:** Oversampling $K > m$ **amplifies Goodhart exploitation** at rate $\iota(m/K)(\beta\sqrt{1-\rho^2} - \rho) > 0$.

### Empirical Verification
- **Bimodal `36EN` & `9THT` live audits (`RESULTS.md`):**
  - `9THT` ($\pi=0.475$, milder variance hit at $N_{\mathrm{eff}}=868\text{–}888$): `in_pocket_soft20` boosted `s=0` `1hZ 1s` from `0.547 -> 0.591` (`0.96 A`, `100%` PB75) and `s=1` `1hZ msSat` to all-time record `0.494` (`1.52 A`, `18.8` MMFF).
  - `36EN` ($\pi=0.331$, severe variance hit at $N_{\mathrm{eff}}=619\text{–}703$): `s=0` cliff-fixed unfiltered `1hZ 1s` hit `0.513`, while on `s=1` both `soft20` (`0.354` `1s` / `0.440` `msSat`) and `w_off=0.10` (`0.426` `1s` / `0.314` `msSat`) suffered high variance + off-pocket drift (`px_occ 0–24.5%`), proving that $N=1{,}500$ is too small to split on `36EN` and confirming the $N_{\mathrm{eff}}$ variance bound!
- **Voronoi starvation on `9O0Z s=1` (`dse_9o0z_s1_direct_fix`):**
  - Cliff-fixed `1hZ 1s direct` yielded **`a045 = 0`** across all 17 rounds (`exact = 34`, `jit = 36` = `51.4%` jitter), starving the budget to **`70/170` folded molecules** and collapsing `4M` to **`0.381`** vs. `0.666` screened (`-0.285`)!
  - Similarly, `raw2hZ 1s direct` starved to `69/170` (`exact=20, a045=3, jit=49`, `4M = 0.601`), and `1hZ msSat direct` to `90/170` (`exact=38, a045=8, jit=52`, `4M = 0.469`).
- **Screening Goodhart vs. variance reduction (`RESULTS.md` + `signal_anatomy_7p` Block 5):**
  - 7-protein $2 \times 2$ counterfactual confirms additive synergy: gradient proposals beat random proposals **both** without screening (`Grad_Direct10` `top5_J = -2.296`, `ip = 0.569` vs. `Rand_Direct10` `-2.380`, `ip = 0.556`) **and** with $40 \to 10$ screening (`Grad_Screen40` `-2.222`, `ip = 0.583` vs. `Rand_Screen40` `-2.265`, `ip = 0.574`).
  - Live `3ZME s=0` (`\rho_J = 0.387 < \rho_{\mathrm{crit}}`) proves the negative side of the exact same formula (`1hZ` $40 \to 10$: `0.549`, `33.2` MMFF vs. `1hZ direct`: `0.660`, `13.7` MMFF vs. `1hZScr` $\rho_J=0.535$: `0.710`, `16.9` MMFF!).

### Honest Limitations & Failure Boundaries
- Achieving $N_1 = 1{,}500$ in-pocket anchors on a target with $\pi = 0.33$ requires $1/\pi \approx 3\times$ more pre-folding compute ($\sim 4{,}500$ anchors) unless guided by pocket-constrained pre-screening or online adaptive local models (GPs).
- Unscreened neighborhood decoding (`n_cands_screen = 10`) cleanly decouples Voronoi cell-crossing from surrogate ranking and should replace `--propose-mode direct` as the clean zero-screening control whenever `direct` starves $<150/170$ molecules.

---

## Mandatory Errata & Inversions vs. Old `gradient_stitching_defense_2p_1050.tex`

When condensing into the final 3-page defense PDF, **all 6 items below MUST replace the outdated Dec-30 10:50 claims**:

| # | Stale Claim in `gradient_stitching_defense_2p_1050.tex` | Verified Post-Cliff-Fix Truth (Replace With) |
| --- | --- | --- |
| 1 | *"53.1% of raw $\|\nabla_G L\|^2$ lies in this out-of-span subspace and is automatically nulled by dual ridge ($\operatorname{Im}(W) \subseteq \operatorname{span}(G)$)."* | **Corrected (Theorem 1B):** Blockwise `RawDual` nulls $\mathcal{S}_{\oplus}^\perp$ identically (**`0.000%`** leak on 7/7 proteins), while heterogeneous $\lambda_b$ leaves a **`0.055%–0.716%`** joint-span cross-block mismatch leak in $\mathcal{S}_\oplus \cap \mathcal{S}_{\mathrm{joint}}^\perp$ (down from `4.2%–16.7%` pre-fix). |
| 2 | *"24-step ascent wins 3/3 seeds on `9THT` 1-Hop and 2/2 seeds on `21ER` 2-Hop."* | **INVERTED (Theorem 4):** Post-cliff-fix, **single-step (`1s`) beats 24-step (`msSat`) on `8/10` runs and `5/5` proteins** (`0.554` vs. `0.510`, $+0.044$, $t_9 = 2.76$, $p = 0.022$). Pre-fix `msSat` won via an accidental cliff-noise early-stop artifact; post-fix `active = 0.991–1.000` causes trust-region breakdown and monotonic `dir_rho` (`0.518 -> 0.489`) and `lift_elite` (`1.142 -> 1.043`) collapse. |
| 3 | *"Only on 1-Hop `9O0Z` does `NNMLP` reproducibly outperform ridge (`0.606`/`0.591` vs. `0.464`/`0.582`)."* | **INVERTED (Theorems 2 & 5):** Pre-fix `9O0Z` `1hZ` suffered `77%`/`95%` dead-cliff explosion. Post-cliff-fix `1hZ 1s` jumps `+0.164` (`0.464 -> 0.628`), **sweeping `NNMLP` on `4/4` audited proteins** (`21ER`, `9THT`, `9O0Z`, `36EN`) and cutting `9O0Z` 3-seed SD $7\times$ (`0.133 -> 0.019`). De-handicapped `NNMLP_fair` still trails `RawDual_fix` by `-0.208` `dir_rho` on `4/4` proteins (`~150x` slower). |
| 4 | *"1-Hop Direct surged to `0.746` on `2P15`, beating GP `0.660` and all 2-Hop arms."* | **DATA INTEGRITY FLAG:** `2P15 s=0` (`0.746`) ran with **`n_pre = 0` (online-only)** due to an `anchors_2p15_300` path typo! Do NOT present it as a `1,500`-anchor `preOnly` result (valid `2P15 s=1` `n_pre=997` gave `raw2hZ msBS 0.795`, `raw2hZ 1s 0.718`, `1hZ msSat 0.715`, pre-fix `1hZ 1s 0.530`). |
| 5 | *"2-Hop Trunk leads multi-seed `9O0Z` (`s=1: 0.645`), `3ZME` (`0.702`), ..."* | **DECONFOUNDED (Theorem 3):** Post-cliff-fix `1hZ 1s` beats 2-Hop on gradient quality (`B3` across all 3 objectives, `9O0Z s=1: 0.666` vs. `0.645`, `3ZME direct: 0.660` vs. `0.596`). Pairformer helps **only** in `40 -> 10` candidate screening when 1-Hop $\rho_J < \rho_{\mathrm{crit}}$ (`3ZME`: `1hZScr = 0.710`, all-time record, `+0.161` over linear-screened `1hZ 0.549`). Plus `W_z2u_raw` had a hidden `26.5%–41.6%` cliff leak (`B2`). |
| 6 | *"All-anchor importance-weighted ridge ($w_{\mathrm{off}}=0.10$) resolves [bimodal filtering] on CPU probes."* | **UPDATED (Theorem 6A):** Live `36EN` `w_off = 0.10` (`s=1: 0.426`/`0.314`) and `soft20` (`s=1: 0.354`/`0.440`) both suffered Kish $N_{\mathrm{eff}}$ starvation (`619–703`) and trailed unfiltered `1hZ`. Resolving `36EN` requires decoupling bias from variance via $N_1 \approx 1{,}500$ in-pocket anchors (~`4,500` total folds). |