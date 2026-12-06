# Protenix loss stability comparison

Use frozen VAE checkpoint 633116 and the same fixed BRD4/JQ1 Protenix context as the ten-rate sweep. The two shared valid starts use seeds 17 and 42, 25 occupied slots, temperature 1, zero noise, and chemistry weight 1. Each VAE arm can use up to 250 native calls, including trial evaluations and gradient probes. The LR 4.64159 reference and the alternative VAE arms share a 0.5 latent displacement cap.

| Arm | Update policy |
| --- | --- |
| Fixed | Apply the capped SGD step |
| Checked | Score trials before accepting them, backtrack with the same repair target, and retain validity from a valid center |
| Momentum | Average successive gradients with momentum 0.8 |
| Averaged | Average the center gradient with two symmetric probes at latent L2 radius 0.025, keeping the repair target fixed |
| Direct, seed 17 | Optimize atom, charge, and symmetric bond logits without the VAE. Match the first probability displacement to latent SGD with two calibration calls |

The spike replay scores four recorded intervals from the original sweep, including a quiet control. Each interval has nine scored latent fractions and nine direct probability fractions. Shared endpoints count once. The LR 0.01 spike also tests swapping the probability distribution of bond (10, 15) in both directions. Replay measures contact loss, its directional derivative, native-input changes, and hard graph edits. It does not refresh coordinates.

DTU job **30391651** uses a single A40 allocation. The [launcher](run.py) writes `spikes.json`, one JSONL history per arm, and `summary.json` into `~/dbmol-control/protenix-vae-stability-20261126a/run/`. The local sealed-capsule smoke checked every optimizer mode, direct-rate calibration, and the spike replay using the real checkpoint and a differentiable stand-in scorer.

DTU job **30391777** repeats the original sweep's LR 0.01 arm for 50,000 updates on the same frozen checkpoint and seed. Its [configuration](long_config.json) keeps the original temperature, loss, noise, and displacement settings. It retains every hard graph and score, saves a resumable state every 500 updates, and records full probabilities every 1,000 updates. It uses one 12-hour A40 allocation and writes to `~/dbmol-control/protenix-vae-lr001-50k-20261126a/run/`.

## Comparing clipping, Adam and decoded feature changes

DTU job **30391872** runs seven policies sequentially on seeds 17 and 42 at checkpoint 633116. Each has a budget of 250 native optimizer calls, including initial and rejected evaluations. Controls share the temperature, chemistry weight and occupied slots. The original 500-update seed-17 LR 4.64159 trajectory supplied the calibration data. All 38 increases in contact loss above 0.01 followed a combined gradient norm above 0.04. That threshold also preceded 52 of 54 decreases larger than 0.01. The second seed tests whether the choice transfers to another starting molecule. [Study configuration](scaled_config.json)

| Policy | What changes |
| --- | --- |
| Capped SGD | Reference LR 4.64159, maximum latent L2 displacement 0.5 |
| Lower-LR SGD | LR 2.692024, chosen to match the historical mean step length of clipped SGD |
| Clipped SGD | Cap the raw gradient L2 at 0.04. At this LR that gives a latent step bound of 0.18566 |
| Adam | Bias-corrected first and second moments. Calibrate its scalar LR once per seed to match the reference first-step length |
| Clipped Adam | Clip the combined gradient before updating the moments. Apply the same first-step calibration rule |
| Checked Adam | Score progressively smaller proposals when needed, holding the repair target fixed. Advance the moments only on acceptance |
| Decoded-feature guard | Halve proposals until the maximum atom TV and bond-presence changes are each at most 0.05 and the maximum expected-charge change is at most 0.10. Count the additional decoder evaluations separately |

The runner saves every evaluated latent and records actual versus first-order predicted loss changes, stalls, validity and distinct new canonical molecules. After each arm, Protenix evaluates its starting hard graph and up to three distinct, valid edits ranked by relaxed contact. All four evaluations use one-hot molecular features and the same frozen protein and slot context. These hard-graph checks use a separate evaluation budget. Results are under `~/dbmol-control/protenix-vae-optimizer-20261126a/run/`. [Optimizer implementation](optimizer.py) · [Adam and global clipping](scaling.py) · [Feature guard](feature_guard.py) · [Hard-graph scoring](scaled_rescore.py)

## Do two native models spike at the same places?

DTU job **30391934** compares Protenix-Tiny contact and Nesso-1 affinity on the same saved transitions at checkpoint 633116 and seed 17. At each of three learning rates (0.01, 0.215443 and 4.64159) the [panel builder](build_ensemble_panel.py) draws 20 transitions independently of their scores, then chooses the three largest remaining uphill and two quietest remaining transitions. Twelve separate calibration states set fixed gradient weights. This yields 75 evaluated intervals and 158 unique scored states per model including calibration. Use the 60 randomly selected transitions for frequency estimates. Inspect the enriched groups separately to explain particular failures.

The [paired replay](ensemble_replay.py) checks the saved founder, occupied slots, native identities, Nesso's founder mapping and the reproduced Protenix loss changes. It records each model's score, latent gradient norm, cosine to the other model's gradient and first-order prediction error. A scaled Protenix-only reference measures how much smoothing an inactive second model would produce. Each model retains its own fixed native context. The replay holds every trajectory point constant and cannot measure the quality of a new search driven by the ensemble. Results are under `~/dbmol-control/protenix-vae-ensemble-replay-20261126a/run/`.

## Seven scorers on the same saved steps

At submission on November 26, 2026, DTU GPU job **30392368** handles the five added scorers and fresh Protenix evaluations. GPU job **30392534** replaces the unstarted pair job **30391934** and exports both models' full latent gradients plus fresh Nesso evaluations. CPU job **30392760** supersedes the unstarted collector **30392627**. It waits for both GPU acquisitions, verifies their outputs and writes the gradient-balanced comparison.

The seven-scorer replay asks whether the largest uphill steps occur at different places for different models. It uses the 158 saved latents and the original Tiny/Nesso acquisition above. One additional GPU allocation runs each of five frozen scorers in sequence. Each records a scalar loss and its full gradient with respect to the same 256 latent coordinates. The four Protenix variants (Tiny, Mini Default, Base Default v1 and Mini ESM) and the Boltz-2 structure checkpoint score ligand–pocket contacts. Nesso-1 and the Boltz-2 affinity checkpoint score predicted affinity. The fixed experimental context is human BRD4, one seed, 25 occupied ligand slots and one VAE checkpoint. [Protenix adapter](seven/protenix.py) · [Boltz adapter](seven/boltz.py) · [Acquisition and derivative checks](seven/run_panel.py)

The CPU analysis balances each scorer by the L2 norm of its gradient with respect to the 256-dimensional latent. For the fixed objective, it divides each score by that scorer's median gradient norm on 12 separate calibration states. A common multiplier makes the median ensemble gradient norm equal to Tiny's raw median. Each scorer then has the same typical contribution, so the four Protenix variants together have four individual contributions. The reported fixed weights apply to every endpoint. On the 60 uniformly drawn steps the report counts how often the largest and smallest weighted gradients stay within a factor of two. It reports the nine spike and six quiet steps separately. [Calibration](seven/balance.py) · [Replay analysis](seven/compare.py)

The per-step analysis equalizes the individual gradient magnitudes at the start of each saved step, using the harmonic mean of their fixed-weighted magnitudes as the common target. It freezes those coefficients when scoring the proposed endpoint. The report includes model-by-model magnitudes, unresolved directions, and the number of evaluable steps. A step is excluded from this analysis if any selected gradient is at or below 0.1% of that scorer's own calibration median. A control applies a single multiplier to the fixed mixture to match the same total budget of individual gradient magnitudes. Compare their 95th-percentile loss change, largest uphill movement and first-order error to see whether redistributing weight helps. Fixed weights define one objective for the entire trajectory. The per-step coefficients define a local objective for each proposal. [Regression tests](seven/test_balance.py)

The saved endpoints yield 29 distinct valid edits and their shared founder. Protenix and Nesso independently re-featurize these 30 molecules for fresh predictions. The report counts how many of each mixture's five highest-ranked valid transitions improve on both fresh scores and how many were evaluable. Invalid endpoints remain in the relaxed analysis. These comparisons rank edits the original trajectories visited. Measuring which edits an ensemble would actually generate requires a new optimization trajectory. Results for this replay go to `~/dbmol-control/protenix-vae-seven-replay-20261126a/comparison.json`. [Candidate selection](seven/hard_panel.py) · [Score and gradient file format](seven/records.py)

The first GPU allocation completed all 158 states for Boltz contact. The paired allocation completed all 158 states for Tiny and Nesso. Both fresh-scoring panels completed. The three added Protenix checkpoints stopped on native-versus-attached logit differences of 4.5–6.0 × 10⁻⁵. Boltz affinity stopped because only the smallest finite-difference step met the slope threshold.

The retry acquires only the four missing scorers. The adapters record native-versus-attached numerical differences as diagnostics. The default acquisition skips finite-difference probes. `--derivative-diagnostic` records an optional probe after scoring the panel. Invalid inputs, incompatible model weights or nonfinite scores or gradients still produce an error. The collector combines the four newly acquired scorers with the completed outputs and retains gradient balancing for every ensemble. [Retry launcher](seven/retry_leg.sh) · [Retry collector](seven/collect_retry.sh)

DTU accepted GPU retry **30394902** on `gpul40s` with a two-hour allocation. CPU collector **30394904** waits for that job to finish, then writes the comparison from the new and reused results. Both jobs were pending at submission on November 26, 2026.

## Live comparison of probability step correction and refined backtracking

DTU job **30457927** runs both policies sequentially on one A40, with
four CPU cores and a one-hour limit. It reuses checkpoint 633116, seeds
17 and 42, and the established 25-slot BRD4/JQ1 Protenix-Tiny contexts.
The order of the policies reverses for the second seed. The nominal
update is noise-free SGD with learning rate 2.69202425649 and a maximum
latent L2 step of 0.10.

Each arm has a maximum of 200 native calls including the initial
evaluation. Both policies use the same 0.10 limit on occupied-slot atom
total variation, expected charge change in elementary charges, and
occupied-pair bond-presence change. Refined backtracking halves the
step until it finds a feasible point, then makes three refinements.
The correction arm uses that same ray candidate as a fallback and
accepts a corrected candidate when it passes the feature limits and
preserves at least as much forward movement along the proposed step.
Decoder forwards and VJPs use a separate counter.

Compare best and final relaxed contact, valid-state counts and distinct
valid edits per seed. For each arm rescore the original hard molecule
and up to five different valid edits in the same frozen Protenix context
with one-hot molecular features. This supplies a separate prediction
on each discrete molecule. Output files are under
`~/dbmol-control/protenix-vae-projection-live-20261128a/run/`.

DTU interactive CPU job **30457924** verified both arms with a
differentiable stand-in scorer, counted all calls and exercised the
Jacobian correction and fallback with the pinned VAE. The A40 job runs
the native scorer. [Configuration](projection-live.json) · [Guard](probability_guard.py)

Job 30457927 completed on November 28. Each arm used 200 optimization
calls per seed and all committed states were chemically valid. On seed
17, correction found seven distinct valid edits versus five for refined
backtracking. Both found one on seed 42. The best relaxed contact scores
were -0.251884 and -0.278812 with correction, and -0.245823 and -0.273238
with refined backtracking.

The best discrete molecule was identical across policies for each seed.
Its rescored contact improved from -0.181850 to -0.206045 on seed 17 and
from -0.222962 to -0.230347 on seed 42. All six selected edits per policy
improved over their own seed's starting molecule. On seed 17, two of the
seven correction edits were outside the top-five rescoring budget.
Correction accepted 3 of 199 proposals on seed 17 and 75 of 199 on seed
42 through its Jacobian path. These results use one fixed pose context
per seed.
