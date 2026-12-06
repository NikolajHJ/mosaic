### 2026-12-06 - Compared rank-16 Newton proposals with a frozen hard-molecule blend

[Matched Base study and shortlist replay](../training/vae/experiments/vae/protenix_stability/hessian/research/rank16-anchor.md). Both rank-16 arms used valid-argmax acceptance. Freezing a 50% blend through each curvature build raised average hard gain on fresh atom assignments from 0.0212 to 0.0274 on three starts. It reduced the actual scorer-input gap, while the mean unblended gap increased. An equal-length direction comparison and two additional preselected cohort slots are recorded in the note.

### 2026-12-06 - Tested discrete selection, hardening and stability on BRD4

[Base optimization pilots, findings and readout](../training/vae/experiments/vae/protenix_stability/hessian/research/README.md). On three matched starts at 15 attempts, argmax-first SGD cut the mean absolute warm gap from 0.0128 to 0.0041 and raised the fresh-order hard gain from 0.0249 to 0.0314. A terminal graph-specific temperature kept all 24 checked gaps below 0.00054 without changing the graph. No evidence of measured binding. DTU used 2.98 exclusive L40S GPU-hours including six failed setup tasks, subsequently retried. The two ongoing cohorts were left alone.

### 2026-12-06 - Restarted the two comparisons blocked by Work3 quota

DTU accepted [Tiny](../training/vae/experiments/vae/protenix_stability/hessian/cohort.md) pilot 30612130 and array 30612131, and [Base](../training/vae/experiments/vae/protenix_stability/hessian/base10.md) pilot 30612132 and array 30612133. No scored updates were lost. Both use the original v2 manifests, a 3.5 GiB reserve and 256 MiB combined output allowance.

### 2026-12-05 - Requeued the 100 matched Tiny triplets after storage cleanup

Pilot 30598874 and array 30598875 replace the quota-blocked submission. See the [study record](../training/vae/experiments/vae/protenix_stability/hessian/cohort.md).

### 2026-12-05 — Completed gap and docking tests and retried both seed comparisons

The three Base controls and interventions completed 30 attempts each. Bond sharpening improved best valid hard loss over standard Newton on seeds 17 and 18 but worsened it on 29. Tiny seed 29 reached valid hard loss −0.44229 at update 45 in the unblended arm. Joint Newton improved both hard contact and actual low-exhaustiveness Vina over the seed-18 founder for one distinct graph. Held-out hard Vina MAE was 0.785 kcal/mol versus 0.744 for the median baseline.

A missing plan hash stopped both cohort pilots before scoring. DTU accepted replacement Tiny pilot 30594229 and array 30594245, and Base pilot 30594248 and array 30594249. Retired only the permanently blocked v1 arrays. See the [Tiny](../training/vae/experiments/vae/protenix_stability/hessian/cohort.md) and [Base](../training/vae/experiments/vae/protenix_stability/hessian/base10.md) retry records.

### 2026-12-04 — Submitted ten matched Base Newton runs

DTU accepted pilot 30583717[1] and dependent V100 array 30583718[2-10]%8. Compare 60 updates with slots 1–10 of the original Tiny cohort. See the [protocol](../training/vae/experiments/vae/protenix_stability/hessian/base10.md).

### 2026-12-04 — Submitted the Protenix Base gap pilot

DTU accepted Base pilot 30583441, historical Tiny replay 30583442 and dependent Base jobs 30583443–30583445. Each seed compares four arms over 30 attempted updates. See the [protocol and receipt locations](../training/vae/experiments/vae/protenix_stability/hessian/base-gap.md).

### 2026-12-04 — Submitted 100 matched Protenix triplets with a one-seed pilot

DTU accepted the 60-update V100 pilot `30582456[1]` and the dependent array `30582458[2-100]%8`. Remaining seeds become eligible only after rank-16 Newton, guarded SGD and plain SGD pass the [pilot checks](../training/vae/experiments/vae/protenix_stability/hessian/cohort.md#submitted-study).

### 2026-12-04 — Submitted gradient-balanced Protenix and Vina pilot

DTU accepted a four-arm comparison on seed 18 (`30581067`, V100) and dependent real Vina docking (`30581068`, CPU). The joint SGD and rank-16 arms adapt to equal latent gradient norms for ten attempts, then lock shared weights through attempt 100. Each has a Protenix-only control. [Protocol and outputs](../training/vae/experiments/vae/protenix_stability/hessian/vina-balance.md)

### 2026-12-04 — Submitted Protenix argmax blending tests

DTU accepted a 39-point fixed-latent screen (`30580942`) and four-arm comparisons on seeds 17, 18 and 29 (`30580943`–`30580945`) on V100s. SGD and rank-16 Newton each compare a soft control against a ramp to 80% one-hot input over 100 attempted updates. Best valid hard loss and both score gaps distinguish molecule improvement from a change in representation. [Protocol and outputs](../training/vae/experiments/vae/protenix_stability/hessian/argmax-blend.md)

### 2026-12-03 — Submitted paired Newton and SGD on the combined Protenix and Nesso‑1 loss

DTU accepted seed 18 on L40S (`30568405[1]`) and seed 29 on A100 80 GB (`30568408[3]`). Each seed has 100 attempted updates per method, serial probes, clipping and backtracking. The fixed loss weights target a Nesso‑1-to-Protenix gradient norm ratio of 2.5 at the founder. The experiment records subsequent ratio drift and both raw losses. [Protocol and outputs](../training/vae/experiments/vae/protenix_stability/hessian/joint-objective.md)

### 2026-12-03 — Submitted paired Nesso‑1 rank-16 replications

At update 100 on seed 17, Nesso‑1 rank-16 Newton reached 0.34905 versus 0.45415 for SGD. DTU accepted Newton for three additional seeds, 18 (`30564477[1]`), 23 (`30564478[2]`) and 29 (`30564480[3]`), and the missing seed-23 SGD control (`30564479[2]`). Seeds 18 and 29 already have complete SGD controls. Each pair uses clipping, backtracking and 100 attempts. [Protocol, batching and endpoints](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md#nesso1-paired-seed-replication)

### 2026-12-02 — Converted the seed-17 optimizer comparisons to attempted updates

The benchmark now targets 100 attempts per method. DTU accepted Protenix rank 16 on V100 (`30555523[1]`), Protenix full Newton on A100 (`30555524[2]`) and Nesso‑1 serial rank 16 on L40S (`30555525[1]`). Four existing trajectories supply their first 100 attempts. At the archived Nesso‑1 shared update 37, rank 16 scored 0.34991 and SGD scored 0.45453. [Protocol and run records](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md)

### 2026-12-02 — Submitted delayed cooling from unscreened random starts

Three matched 100-update experiments compare fixed and cooled rank-16 Newton and SGD from initial seeds 2101, 2102 and 2103. Each method forks at update 30 and reaches T=0.35 on its cooled branch at update 100. DTU accepted V100 jobs `30553443`, `30553444` and L40S job `30553445`. [Settings and comparison outputs](../training/vae/experiments/vae/protenix_stability/hessian/prior-cooling.md)

### 2026-12-02 — Completed the matched cooling fork

L40S job `30545776` finished all four 12-update trajectories from the same valid seed-17 state. Cooled rank-16 Newton retained the valid starting molecule (one-hot loss −0.40067) at every update. Fixed-temperature Newton ended invalid at −0.20810. Both SGD arms ended at the starting molecule, and all four arms had the same best valid score. [Per-arm results](../training/vae/experiments/vae/protenix_stability/hessian/cooling.md#completed-seed-17-fork)

### 2026-12-02 — Measured decoder cooling on three rank-16 paths

On 33 saved BRD4 latents, DTU CPU job `30545502` found that lowering the decoder temperature from 1 to 0.35 reduced median element mismatch from 4.083% to 1.255% and bond-presence mismatch from 0.744% to 0.227%. Typical atom-logit sensitivities fell substantially, while the maximum rose in 25/33 states. L40S replay `30545647` then narrowed the actual absolute score gap in all 33 states (median 0.07111 to 0.00939). The median cosine between the warm and cooled latent gradients was 0.219. The four-arm optimizer fork moved from the never-started V100 job to L40S job `30545776`. [Protocol and measured results](../training/vae/experiments/vae/protenix_stability/hessian/cooling.md)

### 2026-12-02 — Queued 100 more saddle-free Newton updates

DTU job `30541648[3]` resumes the completed seed-29 saddle-free run from update 100 at relaxed loss −0.48740095. It requests one exclusive A40 for up to 12 hours and targets update 200 with the original clipping and backtracking. [Continuation settings and report](../training/vae/experiments/vae/protenix_stability/hessian/curvature-seed29.md#saddle-free-continuation-to-update-200)

### 2026-12-02 — Docked the saved optimizer trajectories

The local Vina screen scored 203 of 209 distinct valid argmax decodes. Four failed conformer generation and two failed ligand preparation. On the three rank-16 repeats, the best visited Vina score was effectively tied on seed 17, favored rank 16 on seed 18, and favored SGD on seed 29. [Docking protocol and report](../training/vae/experiments/vae/protenix_stability/hessian/krylov16-batched.md#vina-screening-of-visited-molecules)

### 2026-12-02 — Measured the rank-16 argmax loss gap

DTU V100 job `30537427` rescored the 600 saved rank-16 and paired SGD states on Protenix seeds 17, 18 and 29. Rank-16 final argmax-minus-relaxed gaps were +0.41195, +0.02665 and +0.21445. All three final rank-16 argmax graphs failed chemical validation. [Replay settings and report](../training/vae/experiments/vae/protenix_stability/hessian/krylov16-batched.md#argmax-contact-loss-replay)

### 2026-11-30 — Submitted the compute-time and Nesso‑1 comparisons

DTU arrays `30488871` and `30489002` compare rank 16 batch 4, full Hessian batch 4 and SGD for 20 optimizer minutes per method. Nesso arrays `30489003–30489005` add nine clipped and backtracked 100-update runs across three seeds. Nesso objective scaling uses the latent gradient norms from matched founders. [Settings, dependencies and report](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md)

DTU array `30490184[1–2]` adds ten-pair L-BFGS and rank-16 Krylov with curvature reused across up to five updates. Both request 20 timed optimizer minutes on A100s, from the same Protenix seed-17 founder as `30488871`. Both were pending at submission. Fresh rank 16 finished with 89 updates and relaxed loss −0.60905. [Settings and artifact paths](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md#l-bfgs-and-curvature-reuse-on-protenix)

The Nesso‑1 batch-4 rank-16 and full-Hessian pilots ran out of GPU memory during warmup. The matched timed SGD arm finished at raw affinity loss 0.45319 from 0.49911. DTU accepted serial rank-16 and full-Hessian retries as `30495084[1–2]`, with the same seed-17 founder and 20-minute optimizer budget. [Serial retry settings and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md#nesso1-with-serial-gradient-probes)

The first Nesso‑1 serial pilots, its three longer SGD runs, and Protenix rank-16 reuse exited at startup on the same A100 host with a temporary home. The clipped Protenix seed-23 pair saved 13 updates before exit. DTU accepted their retries and conditional replacements for the six longer Nesso curvature runs. The 320 MiB Work3 plan uses a 3.5 GiB startup reserve. [Retry IDs, settings and storage receipts](../training/vae/experiments/vae/protenix_stability/hessian/compute-time.md#december-1-retries)

### 2026-11-30 — Submitted two batched rank-16 replications

Jobs `30482612[1]` and `30482613[3]` repeat the seed-17 width-four rank-16 LR60 protocol for 100 updates on saved seeds 18 and 29. Each includes an SGD arm with the same scorer and reuses the completed full-Hessian reference for its founder. Seed 18 is queued on A100 and seed 29 on L40S. [Settings and artifact paths](../training/vae/experiments/vae/protenix_stability/hessian/krylov16-batched.md#replications-on-seeds-18-and-29)

### 2026-11-30 — Submitted the JQ1 recovery pilot

DTU job `30482219` compares rank-16 Krylov and SGD over 25 attempts each from five JQ1-centered starts on one L40S. The frozen VAE's hard decode at the neutral JQ1 encoder mean failed sanitization in preflight. The pilot measures recovery of the neutral stereo-free graph, distance to its encoding, and relaxed contact loss. [Settings and evidence paths](../training/vae/experiments/vae/protenix_stability/hessian/README.md#jq1-ligand-recovery-pilot)

### 2026-11-29 — Queued a same-scorer SGD baseline for rank 16

DTU job `30470827` runs 100 clipped and backtracked SGD updates at LR 60 from seed 17 on an A100. It uses the same four-lane scorer as the rank-16 centers and trials and requests 20 minutes. The report pairs rank 16 with the completed L40S SGD trace while the A100 baseline is pending. [Protocol and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/krylov16-batched.md#gradient-descent-on-the-a100)

### 2026-11-29 — Completed the batched rank-16 comparison on seed 17

At update 100 the relaxed losses were −0.58635 for rank 16, −0.50368 for full Newton and −0.23861 for SGD. Rank 16 accepted all 100 updates and took 31.9 optimizer minutes on an A100. Full Newton took 340.2 minutes and SGD took 6.4 minutes on an L40S.

DTU job `30470001` compares a 100-update block Krylov trajectory with the completed clipped and backtracked LR60 full-Hessian and SGD traces. Each build takes four groups of four directions, with 32 central-difference probes in eight width-four scorer calls. The job requested one exclusive A100 for one hour. [Protocol and artifact paths](../training/vae/experiments/vae/protenix_stability/hessian/krylov16-batched.md)

CPU replay `30470048` compared the block directions with full Newton at all 100 archived seed-17 LR60 states. Median direction cosine was 0.999647 and the minimum was 0.972515. This replay used saved symmetric matrices.


### 2026-11-29 — Queued a small LR 60 initialization sensitivity test

Two fixed Gaussian directions at L2 0.025 and 0.10 around the saved seed-17 latent give four six-update damped Newton and SGD pairs. CPU preparation verified all four retained the same decoded founder structure. GPU jobs `30467622[1–2]` and `30467623[3–4]` reuse the completed LR 60 run as their clean control. The comparison measures distance amplification, relaxed-loss gaps and decoded-structure agreement. [Settings, budgets and artifact paths](../training/vae/experiments/vae/protenix_stability/hessian/initialization-noise.md)

### 2026-11-29 — Queued saddle-free and trust-region Newton on seed 29

DTU accepted jobs `30466380[3]` and `30466381[3]` for 100 iterations with the LR 60 clipping and backtracking rule. The comparison reuses damped Newton and SGD from `30466027[3]`, which had three saved iterations at submission. CPU job `30466382` will compare the saved relaxed-loss traces after the three GPU jobs end. [Protocol, hardware and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/curvature-seed29.md)

### 2026-11-29 — Queued three clipped and backtracked LR 60 replications

The seed-17 LR 60 pair completed 100 iterations at relaxed BRD4 contact loss −0.50368 for the full Hessian and −0.23861 for SGD. DTU accepted three new 100-iteration pairs with the same settings on saved seeds 18, 23 and 29 as jobs `30466025[1]`, `30466026[2]` and `30466027[3]`. All were pending at the first scheduler check. [Settings, GPU profiles and output paths](../training/vae/experiments/vae/protenix_stability/hessian/backtracked-rate60.md#three-independent-starts)

### 2026-11-29 — Two rank-8 Krylov comparisons completed

The seed-23 pair ended at relaxed losses −0.24452 for Krylov and −0.23984 for SGD on A100. Seed 29 ended at −0.40076 and −0.34685 on A40. Both saved 75 updates with 16 logical probes per Krylov build and about 26 minutes of total job wall time. The same-seed full-Hessian references were still queued at 01:32 CET. [Timings and derivative diagnostics](../training/vae/experiments/vae/protenix_stability/hessian/krylov75.md)

### 2026-11-28 — Queued rank-8 Krylov comparisons on the same three founders

The 75-update rank-8 Krylov and SGD pairs use seeds 18, 23 and 29 from full-Hessian array 30447841. At 23:16 CET, seeds 23 and 29 moved to A100 job 30460986[2] and A40 job 30460987[3] before either started. Seed 18 is queued under V100 job 30459703[1]. The A100 job uses duplicate width-two evaluation for the native gradient path. Each Krylov update uses up to 16 logical gradient probes and retains the original trust radius and independent backtracking. [Settings and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/krylov75.md)

### 2026-11-28 — Stopped the uncapped SGD LR 60 comparison

At the user's request, DTU job 30423636[8] ended at 16:57 CET with `TERM_OWNER` after 212 of 500 paired updates. The Hessian ended at relaxed loss −0.19929 and reached −0.25454 at its best. SGD ended at −0.35175 and reached −0.39719 at its best. Relaxed-loss rises greater than 0.01 numbered 53 and 67, respectively. The clipped and backtracked LR 60 job 30447510 was queued at the stop check. [Run design and evidence](../training/vae/experiments/vae/protenix_stability/hessian/proportional-rates.md)

### 2026-11-28 — Queued a three-start replication of the independent Hessian run

DTU array 30447841 pairs the original full-Hessian method against SGD at LR 4.64159 for 75 iterations on seeds 18, 23 and 29. The CPU initializer selected the first three new valid distinct starts in seed order before contact scoring. The reference seed-17 Hessian loss was −0.46196 at update 41 and −0.47409 at update 75. [Settings, seeds and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/multistart75.md)

### 2026-11-28 — Queued 100 clipped and backtracked updates at SGD LR 60

DTU accepted job 30447510 on one exclusive L40S. SGD LR 60 and Hessian LR 328.47411083182004 match the uncapped 500-update pair. Both arms independently clip the proposed displacement and backtrack on relaxed BRD4 contact loss. [Settings, budget and artifacts](../training/vae/experiments/vae/protenix_stability/hessian/backtracked-rate60.md)

### 2026-11-28 — Measured native probe batching on A100

DTU job 30433570 completed three 512-probe builds at the same founder. Times were 203.70 seconds serial, 157.42 seconds in batches of 2 and 152.27 seconds in batches of 4, with first-batch compilation timed separately. The batched matrices matched the archived L40S Hessian to 0.795% relative error. The scalar A100 path had 50.76% relative error against loss finite differences for the average probe derivative in each perturbed coordinate. The native Krylov comparison used this scalar path and remains inconclusive. [Timings, gradient diagnostics and evidence](../training/vae/experiments/vae/protenix_stability/hessian/parallel-benchmark.md)

### 2026-11-27 — Screened cheaper latent curvature directions

On DTU CPU job 30433571, a rank-8 Krylov solve had median cosine 0.999996 against the full damped Hessian direction across 47 saved centers. Its minimum was 0.9190. The screen applied archived symmetric matrices. The companion A100 job 30433570 tests fresh directional finite differences, equal-length relaxed-loss changes and serial versus batched construction. [Benchmark and evidence](../training/vae/experiments/vae/protenix_stability/hessian/parallel-benchmark.md)

### 2026-11-27 — Stopped the two backtracked BRD4 runs

At the user's request, both jobs ended at 21:00 CET. LSF recorded `TERM_OWNER` for each. The [independent run](../training/vae/experiments/vae/protenix_stability/hessian/trajectory500.md), job 30414167 on L40S, saved 188/500 paired iterations. Final relaxed contact loss was −0.488911 for the Hessian and −0.239112 for SGD. The [matched-length run](../training/vae/experiments/vae/protenix_stability/hessian/equal200.md), job 30416735 on V100, saved 109/200 paired iterations with final losses of −0.259184 and −0.252796. Over the final 20 iterations, each arm in both studies improved by less than 0.00044. All eight uncapped pairs were queued at the stop check.

### 2026-11-27 — 500 proportional updates at SGD learning rate 60

DTU accepted job `30423636[8]` for 500 paired updates at SGD LR 60 and Hessian LR 328.47411083182004. Both methods keep finite uphill steps under the same relaxed BRD4 loss with clipping and backtracking disabled. The job was pending on the exclusive L40S queue at submission. [Configuration, budget and outputs](../training/vae/experiments/vae/protenix_stability/hessian/proportional-rates.md)

### 2026-11-27 — Extend the proportional sweep to SGD 50 and 100

Submitted two more 200-update pairs as `30423153[6–7]`. The original direction-norm calibration gives Hessian rates of 273.728426 and 547.456851. The existing five levels retain their original jobs and manifest. [Rate table, method and artifact locations](../training/vae/experiments/vae/protenix_stability/hessian/proportional-rates.md)

### 2026-11-27 — Five proportional learning-rate pairs for BRD4

All five fixed-length array elements exited in the queue with zero committed steps. The independent 500-iteration job and coupled 200-iteration job continued. Fresh same-center calculations on saved Hessians from both trajectories gave trajectory-balanced means of 0.533624 for the raw gradient norm and 0.097473 for the unconstrained damped Newton norm. Array `30423040[1–5]` uses 5.47457 times the SGD learning rate in the Hessian arm, and preserves variable realized lengths and uphill relaxed-loss changes. [Calibration distributions, rate pairs and evidence](../training/vae/experiments/vae/protenix_stability/hessian/proportional-rates.md)

### 2026-11-27 — Five fixed latent step lengths on BRD4

Submitted DTU array `30422511[1–5]` for 200 paired updates at each of 0.001, 0.01, 0.05, 0.20 and 0.75 latent L2. The gradient and fresh full-Hessian arms keep uphill moves and take matched distances under the same frozen relaxed contact objective. The existing progress report tracks each element and compares spike counts and magnitudes. [Study design and evidence](../training/vae/experiments/vae/protenix_stability/hessian/fixed-lengths.md)

### 2026-11-27 — Matching step length in latent BRD4 optimization

DTU job 30416735 started a separate 200-iteration comparison with coupled backtracking. At the first matched length of 0.125, the gradient direction lowered relaxed loss by 0.033316 and the Hessian direction by 0.029559. Both decoded to the same hard molecule. Five same-center direction probes showed that at distance 0.001 the gradient gave the larger decrease at four centers, while at 0.01 the Hessian gave the larger decrease at three. The full trajectory was still running at this observation. [Protocol, cosine measurements and evidence](../training/vae/experiments/vae/protenix_stability/hessian/equal200.md)

### 2026-11-27 — One full latent Hessian update on BRD4

DTU job 30405025 formed all 256 × 256 central-difference entries from 512 native gradient probes at the saved checkpoint-633116 seed-17 founder. One L40S took 225.215 s for construction, 248.560 s for the scored update, and 271.463 s for the worker. Two uphill trials preceded acceptance at L2 0.125. The relaxed loss fell by 0.029558 versus a predicted decrease of 0.063698. The valid hard graph changed one atom and one bond. Both fixed-slot and archived freshly featurized contact scores improved. The raw Hessian asymmetry ratio was 0.195. The job made 518 native calls including two hard evaluations. [Configuration, trial table and artifact paths](../training/vae/experiments/vae/protenix_stability/hessian/README.md)

### 2026-11-19 — DeFoG guidance with and without graph projection

The [two-page group brief](defog_status_2026-11-19/group_brief.pdf) explains how the frozen DeFoG teacher guides Protenix optimization and what projection contributes. The [agent reference](defog_status_2026-11-19/agent_reference.md) records the loss, experiments, run locations and follow-up questions. At the 11:14 CET cutoff, structural repair alone and DeFoG with connected projection had each earned the higher best valid contact on one of two completed seeds. Seed 42 was queued.

### 2026-11-05 — Protenix notebook reading companion

On NewPipeline_draft, added examples/protenij_script.py as a commented,
sequential adaptation of examples/protenij.py for code study, at the user's
explicit request to keep this teaching example under examples/. Matched the
branch's sampler=protenix.design_sampler(20) call. Replaced Marimo presentation
with ordinary Python comments, prints, plotting and PDB file output, and put
prediction before displays that depend on it. No experiment, model execution,
submission or run-test was performed. Existing configs/ work was preserved.

### 2026-11-05 — Draft configurable small-molecule runner

Updated the user's generate_molecule.py on NewPipeline_draft after inspecting
Stage0/Stage1/Stage2/Stage3/VAE and the empty configs/*.yaml files. The draft
accepts general and stage YAML paths, selects a StageX/VAE pipeline, and outlines
model/target preparation, initialization, loss construction, optimization,
evaluation and result saving. Missing implementations are marked TODO. Existing
YAML files and stage folders were preserved. This is a design/study draft:
no experiment, model import, optimization or scheduler submission ran. Python
syntax was checked by AST parsing only; runtime behavior remains untested.

The shared checkout switched branches during editing. The draft was moved
into the separate mosaic-NewPipeline_draft worktree, on NewPipeline_draft;
only this task's additions were removed from the other working tree.

### 2026-11-06 — General YAML for the draft molecule runner

Filled `configs/general_config.yaml` on `NewPipeline_draft` in the original
Mosaic checkout. It points to the existing `IL7RA.cif` protein file (chain A).
Pocket residues and starting molecule remain explicit placeholders. This is
configuration only; no experiment was run or submitted.

### 2026-11-06 — Ported the small-molecule Stage 0 workflow

Copied the graph, feature, model, loss, and update code from
codex/mosaic-experiments (2eeeba20261633cd297ff79b15b527465ead890e) into NewPipeline_draft.
The YAML entry point now selects Stage0/pipeline.py for fixed-size Protenix-Tiny
optimization. Protein/pocket selection, prepared or SMILES initialization,
contact losses, projected updates, and trajectory output follow the existing
single-run example. The single-recycle trunk calculation is kept with the
molecular adapter to avoid a dependency on the newer protein sampler. Original
experiment scripts, releases, and results were not moved. Stage 1–3 and VAE
are future extensions. This was a code port; no experiment was run or submitted.

### 2026-11-06 - Plain-language Stage 0 file descriptions

Rewrote the opening Python descriptions and the README file guide on
NewPipeline_draft. Checked that the Python code was unchanged apart from
module docstrings. Documentation only; no experiment ran.

### 2026-11-06 - Simplified Stage 0 input checks

Removed routine input checks from the NewPipeline_draft ligand code.
Kept the checks for model/input compatibility, atom and token mapping,
missing pocket residues, and numerical failures. ValueError statements
went from 93 to 40. No experiment was run or submitted.

### 2026-11-06 - Expanded the Stage 0 file descriptions

Expanded the opening descriptions and README file guide on NewPipeline_draft.
They now explain each file's inputs, outputs, and place in the workflow.
Compared Python syntax trees to confirm that only module docstrings changed.
Documentation only; no experiment was run or submitted.

### 2026-11-06 - Implemented the Stage 1 baseline

Added Stage1/pipeline.py, diagnostics.py and configs/stage1.yaml on
NewPipeline_draft. The canonical short-run configuration and commands are
in experiments/brd4/stage1-baseline. The shared 3MXF fixture is copied
byte-for-byte from codex/mosaic-experiments (2eeeba20261633cd297ff79b15b527465ead890e).
Stage 1 uses whole-target contact at 8 angstroms, a fixed 25-slot noisy
carbon-heavy initialization, and unconstrained projected updates. The
geometry-off path has no valid ligand frames; the native PAE trial has
not been run. RDKit and valence checks report raw results without repair.
No model evaluation, numerical experiment or scheduler submission ran.

### 2026-11-06 - Added the YAML-selectable Boltz2 backend

Stage 0 and Stage 1 on NewPipeline_draft now select Protenix-Tiny or Boltz2
from the general YAML. Ported the fixed-pose affinity worker, gradient bridge
and preparation code from codex/mosaic-experiments (2eeeba20261633cd297ff79b15b527465ead890e).
The affinity path uses CPU JAX and a pinned native CUDA worker. It is separate
from protocol v12's Protenix contact baseline. Added a BRD4 config template
and preparation guide; no model assets were downloaded and no experiment
was run or submitted.

### 2026-11-09 - Integrated the existing Stage 2 operators

Ported operators and optional hardening from stage2/ at
codex/mosaic-experiments (2eeeba20261633cd297ff79b15b527465ead890e) to src/mosaic/small_molecule/Stage2 on
NewPipeline_draft. The YAML chooses the chemistry rules; the general YAML
still selects Protenix-Tiny contacts or Boltz2 affinity. Stage 2 reuses the
Stage 1 loop and logs the operator results after each update. Valence only
is the default. A matching saved checkpoint can start paired hardening
and relaxed runs. Historical launchers, sweeps and evidence remain on the
source branch. No numerical experiment ran or was submitted.

### 2026-11-11 - Organized the shared small-molecule code

Moved the reusable graph, pocket, loss, optimization and model code into
`src/mosaic/small_molecule/core/` on NewPipeline_draft. Updated the stage
imports, Boltz2 worker launch and package guides. Checked Python syntax,
the YAML entry points for Stages 0–2, and Boltz2's worker module resolution
with a stand-in for the model. No experiment ran or was submitted.

### 2026-11-11 - Moved ligand initialization into the general YAML

Stages 0–2 now read the atom count and starting molecule settings from
the general YAML on NewPipeline_draft. Moved the existing Stage 1 and 2
random-start values and optional checkpoint path without changing their
values or the update rules. The launcher still accepts legacy YAML pairs.
Checked the config pairs, stage dispatch, and starting settings using
model stubs. No experiment ran or was submitted.
