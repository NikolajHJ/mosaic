# BRD4 pilot protocols and reproduction

[Results and decisions](README.md) · [Compact data](readout.json) · [DTU execution record](jobs.json)

## Reopen the report

From the parent of this directory, run the following with Python 3.11 or newer. Open the resulting HTML file in a browser. No GPU, packages or internet connection are needed to view the stored results.

```sh
python research/render.py research/readout.json brd4-pilots.html
```

To include offline 2D molecule drawings, install RDKit and append `--draw`. Without that flag, structures are shown as SMILES. The distributed local page includes drawings. The HTML contains all the compact data. It is a frozen snapshot, separate from the changing cohort dashboard. Its six pages cover the argmax gap, optimizer steps, nearby starts, scorers, graph quality and diversity. Selecting a seed or sliding the update control does not run a model.

## Regenerate the analysis

The local input root is `C:/Users/nikol/mosaic-artifacts/brd4-optimizer-research-20261206a`. The DTU outputs are in `/work3/s234818/mosaic/runs/brd4-optimizer-research-20261206a`. The adjacent control tree, `/work3/s234818/mosaic/brd4-optimizer-research-20261206a`, holds sealed packages, LSF submission receipts, stdout and stderr. Job scripts require the historical DTU environment and immutable source archives. The general-purpose optimizer has a separate [entry point](../README.md). This study does not change its defaults or the two continuing cohorts.

Use Python with NumPy, RDKit and SciPy. The readout requires the completion receipts and checks the paired starting states. Commands below use `ROOT` as a shell variable for the local input root.

```sh
python research_neighbors.py "$ROOT"
python research_readout.py "$ROOT" research/readout.json
python research/render.py research/readout.json "$ROOT/index.html"
```

The root contains the unmodified [3MXF PDB](https://files.rcsb.org/download/3MXF.pdb), `panel.json`, `chembl/page-*.json`, copied job output folders in `results/` and historical inputs in `history/`. For the readout, history includes slots 001–012 of `brd4-optimizers-100x60-v2` directly under `history/slot-*/triplet.json.gz` and both seed folders under `20261203-vae-joint25-01`. Rebuilding the input panel also needs the four-arm `20261204-base-gap-01` run and the first dock job's `dock-101/plan.json` one directory below `history/`. The original panel is included in `readout.json` with activity IDs. Do not silently substitute a different ChEMBL release or a replacement split.

For a fresh snapshot only, use `python research/acquire.py "$ROOT"` (requires requests) and then `python research_panel.py "$ROOT"`. The original query returned 19,252 unique activity IDs. The program checks the two panel sizes. The stored labels and the new ordering must also agree before reusing a model score by ligand ID.

## Matched Base optimization

VAE checkpoint 633116 and Protenix Base 1.0.0 are frozen. Fixed BRD4 BD1 pocket from 3MXF, 25 occupied slots, temperature 1, geometry off, no repair target, no validity gate. The 256 latent coordinates are the only variables. For ligand slot `i`, take the largest predicted probability of being within 8 Å of a pocket residue. The loss is the negative average over ligand slots. Multiple ligand atoms can select the same residue. Bond order and aromaticity collapse to presence in this interface. The graph representation omits stereochemistry. These limitations apply to hard scores too.

The first pilot compared three methods side by side on an exclusive L40S per historical start (17, 18, 29). Two cheaper alternatives used separate L40S allocations with the same founder, scorer and seeds. Each path has 15 **attempts**. Rejected attempts are counted. The hard incumbent is the minimum hard loss over valid states including the founder. The main graph averages incumbents across starts. End validity and accepted moves are reported separately.

| Method | Proposal |
|---|---|
| Guarded SGD | Negative latent gradient times 60. The context and model seeds are fixed, so the gradient is deterministic in this test. |
| Damped Newton | Build an orthonormal 16-column block Krylov basis including the gradient. Estimate each Hessian-vector product by differencing two gradients at ±0.0025. Symmetrize the projected Hessian. Shift all eigenvalues until the smallest is at least the larger of 0.5 and 0.001 times the spectral radius. Divide gradient components by the shifted eigenvalues, negate, lift to the full latent and multiply by 328.47411083182. |
| Trust region | Same projection. Minimize the indefinite symmetric quadratic inside a Euclidean ball. No learning-rate multiplier. Compare predicted reduction to one realized trial. Reuse curvature on a rejection. |
| L-BFGS | At most five positive-curvature displacement/gradient-difference pairs. Skip zero or poorly aligned pairs. Scale the inverse-Hessian direction to the current gradient norm, then apply the SGD multiplier. |
| Decoder metric | Sketch the decoder Jacobian of square-root probabilities using 16 fixed random sign projections. Average over atom sites, charge sites and upper-triangle bond sites within each field. Apply the inverse Gram metric with ridge 0.1 times its top eigenvalue, condition number ≤11. Match the SGD gradient norm and multiplier. This is an approximate pullback metric with **zero protein gradient probes**. |

Guarded methods cap the proposed displacement at the current radius (initially 0.5), then try up to eight halvings. Accept the first relaxed reduction greater than 1e−7. On an exhausted search quarter the next radius. After a successful move double it up to 0.5. There is no separate gradient norm cap in these historical Base settings. The Tiny triplets have an additional raw gradient cap of 1 in both guarded arms.

For trust region, accept a reduction greater than 1e−7 if actual/predicted ≥0.1. Quarter the radius after rejection or a ratio below 0.25. Double it, up to 0.5, on a near-boundary step with ratio above 0.75. The minimum radius is 1e−6. For every trial independently score an equal-length negative-gradient proposal from the same center. It never affects selection. This conditional, one-step comparison cannot predict which trajectory wins. Counts include all scorer examples, including the diagnostic shadow and hard evaluations. The Base worker evaluates probes serially even when the RPC carries four examples. Per-arm clocks exclude shared model startup, founder scoring, and the permutation audit. Allocated time appears separately in the execution record.

## The relaxed–argmax gap

Treat two interventions separately. During search, compare the standard relaxed paths to four new paths with the same founders and 15 attempts. The new rules are implemented in [discrete_first.py](../discrete_first.py). One direction uses the relaxed gradient at LR 60. Another scores the exactly hard input and uses the decoder's soft Jacobian on the backward pass. This straight-through direction is a surrogate. The third uses the same damped block rank-16 Newton direction and multiplier as the original. It estimates curvature only for the smooth, relaxed objective. It reuses the proposal after a rejected step.

A fourth uses an adaptive blend of relaxed and hard features at each gradient center. Try hard weights 0, 0.5, 0.8, 0.95 and 1 in order. Use the first absolute center loss error ≤0.005 relative to argmax. This exploratory engineering tolerance was chosen before seeing the blend results. Freeze the forward correction and differentiate through the full temperature-1 decoder. Away from ties this rescales the usual mixture Jacobian by 1/(1 − weight), with a straight-through derivative at weight 1. Report the actual center gap separately from the unblended, temperature-1 gap. The acceptance policy is unchanged.

All four use the same cap and nine trial scales as the baseline. Decode all nine. Skip invalid trials and cache hard scores by exact slot labels. Pick the largest hard improvement exceeding 1e−7, breaking ties by the longer step. If none improves, allow the first relaxed improvement inside the exact same hard graph. Otherwise reject. Update the radius as in the guarded baseline. This compares bundled policies because validity gating, trial ordering and number of value calls change. Cost includes screening. In particular, the search is prevented from crossing a temporarily worse hard state.

For each of the six gap-study methods, select the valid winner by its original hard score, including the founder. For the **same exact slot graph**, take the occurrence with the lowest relaxed loss to stress-test optimistic predictions. Then freeze these labels and fit only the latent with the decoder cross-entropy described below, 30 Adam attempts at LR 0.015. Project onto a ball of radius 2 around that point. Retain the lowest-CE iterate with byte-identical hard labels including the original point. Compare original and fitted latents at temperatures 1 and 0.25. This terminal fit has access to the selected graph, but uses no protein score. It cannot improve the selected hard score. We evaluate contact and gradient norm afterward. Test label retention on eight signed rays, 16 draws of radius 0.10. Verify the hard graph at all four reported conditions.

The offline representation audit sums atom probability mass outside the selected element, absolute expected-charge error and absolute error in bond-presence probability. Run it from the staged historical VAE source root with the checkpoint, before regenerating the compact readout. The original `results/features.json` is already included locally.

```sh
PYTHONPATH=src python -m experiments.vae.protenix_stability.hessian.gap_features "$ROOT/results" "$CHECKPOINT"
```

Report signed optimism (hard minus relaxed loss), absolute discrepancy, best valid hard improvement over the founder, hard improvements on 12 fresh orders and label retention. For the prior Tiny subset also report selection regret, the minimum-relaxed valid state's hard loss minus the best valid hard loss on the same path. The six relaxed-control selections are the main fit comparison. The other twelve include repeated molecules and are diagnostic. A separate stress set takes the largest positive valid gap in each of the two original 30-attempt Base controls at each of three seeds. It can overlap the winning states and is not a representative random sample. The fitting procedure is identical.

The stress failures motivated one final test. At original and fitted latents, use bisection in [1e−6, 1] to find the warmest temperature satisfying `sum_i (1 − max_class p_i) ≤ b` for `b = 0.05` or `0.005`. The sum includes 25 element, 25 charge and 300 bond labels. In exact arithmetic the union bound implies that sampling categorical labels with those marginals produces a different graph with probability at most `b`, even with dependent choices. This is a property of the marginals, **not a bound on the protein model's nonlinear score**. We check the actual input residual, graph identity, score and fixed-temperature gradient norm. Report a tie or an unreachable budget as infeasible. [Implementation](../confidence_temperature.py)

## Local sensitivity, chemistry and assay controls

- **Reoptimization.** Repeat each clean start and add ±0.10 along one random unit direction per seed (NumPy seed 36100 + founder seed). Six attempts per start and method. Keep both signs even if the initial graph changes. Report latent L2, absolute relaxed difference, valid identity and fingerprint similarity. The two signs share a direction.
- **Decoder-only noise.** Test 32 signed rays at radii 0.025, 0.10 and 0.50 at three founders and the best and end points of each archived Base arm. There are 22 unique latent/mask pairs and 2,112 decodes. Summaries condition on valid centers and deduplicate within stage.
- **Reconstruction.** Fit a frozen VAE's latent to known atom, charge and bond labels for 40 Adam updates (LR 0.03). Occupancy stays fixed. Sum negative log probabilities on atoms, charges and upper-triangle bonds and divide by occupied atom count. Compare at 0, 10 and 40 steps. Graph identity ignores stereochemistry. This is a supervised capacity check. The JQ1 line and perturbation test uses 31 occupied slots. The [anchors](jq1-anchors.npz) include a mask, encoder mean, first sampled exact graph, fitted point, graph label and checkpoint digest.
- **Measured starts.** From exact slot-label encoder means in the 25-heavy-atom AlphaLisa series, choose lowest, middle and highest IC50, then optimize six steps with SGD and damped Newton. Scores used for optimization have no access to the measured labels. Chemical analogues have unknown activity. After inspecting the Newton cosines, add a diagnostic SGD arm with LR 328.47411083182 / 0.5 = 656.9482. This reproduces Newton scaling in a locally flat subspace with damping floor 0.5. Cap and backtracking are unchanged.
- **Derivatives.** At attempts 0, 6, 12 of the three damped Newton paths, repeat the center gradient and scalar score. Difference scalar scores and gradients on a fixed random ray and the steepest ray at six radii. Small scalar second differences are vulnerable to cancellation.
- **Slot sensitivity.** Move categorical assignments and both bond axes together while preserving the canonical graph. Keep the scorer's slot metadata fixed. Six permutations (seed 60625) plus the original assignment. Re-encode canonical SMILES and validate selection on six additional permutations (seed 6916). This tests the scoring interface, including its fixed context. It is not a test of network permutation equivariance with all metadata transformed. For the new 15-attempt paths and the three measured starts, fix the within-path best valid argmax by the original score. Compare it with the founder over 12 additional canonical slot permutations (seed 7102612). Count a win if the loss falls by more than 1e−7. No reselection on these 12 assignments.
- **Vina.** Five paired seeds (101, 202, 303, 404, 505) for preparation and docking, exhaustiveness 8, fixed 3MXF receptor and box. Deduplicate by SMILES before scoring. Keep minimization status, scores and pose SDFs. Symmetry-aware heavy-atom RMSD uses the unchanged crystal coordinate frame, without aligning ligand coordinates. Asn140 distance is the shortest triazole N to side-chain ND2 distance. Neither this contact nor Vina is a binding assay.
- **Activity controls.** Compare each model within each assay. Exact positive nM IC50, single component, no flagged duplicate or validity comment. [TR-FRET](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL4836631) uses 22–30 heavy atoms, 28 records, nine distinct labels, 15.85–31,622.78 nM. [AlphaLisa](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL5732833) uses 25 heavy atoms, 29 records, 1,252–19,700 nM. Quantifying potency ranking within these series does not test enrichment against matched nonbinders.
- **Fresh Nesso-1.** New ligand conformer and protein crop, five recycles, seed 101 for the full panel. Add seeds 202 and 303 on finalists. The fixed-founder Nesso optimization interface instead returns a two-head affinity scalar on a fixed crop and conformer, with zero gradient recycles. The classifier is a separate readout.
- **Boltz-2.** 3MXF protein sequence, empty MSA, 3 recycles, one diffusion sample and 64 steps for pose and affinity, seed 101. It runs on the TR-FRET series and 18 finalists. No Boltz gradients enter any optimization. Repeat just the two JQ1 enantiomers with seeds 101, 202 and 303, with and without `--use_potentials`. Verify that the ligand element ordering and bond indices agree with the input. Assign chirality from the predicted pre-affinity coordinates. Superpose only the 38 receptor Cα atoms within 10 Å of crystal JQ1, using a proper rotation. Measure symmetry-aware ligand RMSD without further alignment. Both enantiomers are compared with the active S crystal pose. The R comparison has no independent crystallographic ground truth.
- **Ligand-only control.** Five nearest 2,048-bit radius-2 Morgan fingerprints. BD1 by assay text, exclude BD2 and mutation mentions, both evaluation documents and all panel connectivity duplicates. Median log IC50 per stereo-free structure, mean of five neighbors. The distant version drops compounds similar at ≥0.65 to any assay-panel compound. Assay heterogeneity and patent-family overlap can remain. This is a post hoc comparator, without parameter tuning.
- **Uncertainty.** 4,000 molecule bootstrap resamples for rank correlations and 10,000 paired start resamples for Tiny mean differences. Correlated analogues limit the assay intervals. The first 12 slots are a fixed preliminary subset. No confidence claim for three Base starts. The high number of probes, repeated steps and noise draws does not increase the number of independent founders.

## Execution details

The numerical workers are in the parent directory. Execution packages include their own `sources.sha256` and `run.sh` or `run_cooling.sh`. Keep the package and hash from the LSF receipt together. The repository files are formatted for reading and include later optional modes. Byte-level reproduction uses the sealed package archived under the control root. Verify the package manifest before staging. Run on an allocated GPU for protein inference, or a CPU allocation for docking, reconstruction and decoder-only tests. Each Base package needs a `cache` link to the staged Protenix Base weights and feature assets.

Jobs 30614086 and 30615267 exited before scoring. The first lacked the cache link. The second mixed two versions of the historical model verifier. Retries 30615874 and 30615918 used the pinned assets and matching bridge. Empty failed runs and their logs were preserved separately. Jobs 30612855–30612857, 30612871 and 30613049 were replaced while pending. No existing cohort was moved or interrupted. The GPU-hour total is the sum of dispatched LSF runtimes for one exclusive L40S each, including failed starts. CPU jobs, local analysis and queue waits are outside the total. The launch wrapper retained a 3.5 GiB Work3 reserve and 512 MiB allowance.

Tests for the four numerical step and three readout cases can be run from `training/vae` with NumPy, SciPy, RDKit and pytest.

```sh
p=experiments/vae/protenix_stability/hessian
python -m pytest --import-mode=importlib "$p/test_cheap_directions.py" "$p/test_trust_pilot_step.py" "$p/test_research_readout.py"
```

For regression coverage including the discrete-selection rules, stage the matching historical runtime and install its dependencies. Copy the current Hessian sources as a complete set. From the staged root, add `test_discrete_first.py`, `test_curvature.py` and `test_base_gap.py` to the pytest command above. The complete set has 20 tests.

## Attribution

The assay subset and its adapted labels are from [EMBL-EBI ChEMBL](https://www.ebi.ac.uk/chembl/), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The adapted assay data in the compact readout and HTML carry the same license. Filtering, canonicalization, ranking and aggregation were done for this analysis. Original sources include the [BD2-selective series with BD1 measurements](https://doi.org/10.1021/acs.jmedchem.1c00344) and [AlphaLisa patent](https://patents.google.com/patent/US10206931B2/en). The reference co-crystal is [PDB 3MXF](https://www.rcsb.org/structure/3MXF).
