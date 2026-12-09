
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

### 2026-11-26T09:39:49+00:00 — BRD4 JQ1-pocket Stage 1 VAE — prepared

Codex added the [Stage 1 VAE smoke test](../experiments/brd4/vae-stage1-pocket/README.md) in the DTU HPC
checkout, with opt-in pocket contact scoring shared with the existing Stage 0
pocket setup. The [run record](../experiments/brd4/vae-stage1-pocket/runs/20261126T093550Z-vae-stage1-01/README.md) identifies the planned LSF
command, source and model inputs, and results paths. Protocol uses a single
standard-normal latent (seed 17), 25 fixed atom slots, learning rate 60 and
100 updates. No experiment executed. Submission and scientific outcomes are
pending user authorization to launch.

### 2026-11-26T09:42:29+00:00 — BRD4 JQ1-pocket Stage 1 VAE — preparation handoff

The [prepared run](../experiments/brd4/vae-stage1-pocket/runs/20261126T093550Z-vae-stage1-01/README.md) passed the Python and LSF
syntax checks, VAE config dispatch and pocket wiring with stubs, source overlay
byte check, and model asset and installed Protenij source hash checks. No
experiment executed and no job submitted. The run is awaiting user authorization.

### 2026-11-26T09:45:09Z — BRD4 JQ1-pocket Stage 1 VAE — submitted

User authorized the run and requested the shortest GPU wait. Based on the
saved queue and GPU snapshot, Codex submitted LSF job 30389047 to gpua10 after
verifying the prepared source and input digests. The [run record](../experiments/brd4/vae-stage1-pocket/runs/20261126T093550Z-vae-stage1-01/README.md)
contains the exact command and queue selection. LSF accepted the job, with
start and outcome pending at submission.

### 2026-11-26T09:47:59Z — BRD4 JQ1-pocket Stage 1 VAE — attempt 01 cancelled

LSF job 30389047 was blocked by an advance reservation on its sole A10 host.
LSF rejected the queue switch. Confirmed EXIT / TERM_OWNER before model
execution. See the [attempt record](../experiments/brd4/vae-stage1-pocket/runs/20261126T093550Z-vae-stage1-01/README.md).

### 2026-11-26T09:49:00+00:00 — BRD4 JQ1-pocket Stage 1 VAE — attempt 02 prepared

Prepared the [replacement submission](../experiments/brd4/vae-stage1-pocket/runs/20261126T094900Z-vae-stage1-02/README.md) for shared A100
access with zero pending slots. Same scientific inputs and optimizer. Prepared
a new output identity and source overlay. No model execution at preparation.

### 2026-11-26T09:50:43+00:00 — BRD4 JQ1-pocket Stage 1 VAE — attempt 02 rejected, attempt 03 prepared

The [attempt 02 submission](../experiments/brd4/vae-stage1-pocket/runs/20261126T094900Z-vae-stage1-02/README.md) was rejected by the interactive
queue's esub wall-time check. No allocation or experiment executed. The
[replacement attempt](../experiments/brd4/vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md) uses DTU's supported a100sh
entry, with the same model and scientific settings and a fresh output path.

### 2026-11-26T09:51:01Z — BRD4 JQ1-pocket Stage 1 VAE — attempt 03 submitted

DTU a100sh submitted LSF job 30389078 to gpua100i. See the [run record](../experiments/brd4/vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md).

### 2026-11-26T09:51:34Z — BRD4 JQ1-pocket Stage 1 VAE — attempt 03 started

LSF allocation started at 09:51:03 UTC on n-62-12-19, two seconds after
submission. Started the Stage 1 model process on idle shared A100 GPU 0.
The [run record](../experiments/brd4/vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md) contains the command and evidence paths.

### 2026-11-26T09:58:05Z — BRD4 JQ1-pocket Stage 1 VAE — attempt 03 completed

The [A100 run](../experiments/brd4/vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md) exited 0 after 100 latent updates and LSF
30389078 reached DONE at 09:58:28 UTC. Verified 101 trace states and
21 hard readouts. Soft contact rose from 0.150611 to 0.315017 and peaked
at 0.444128 in state 26. Only the starting raw graph was connected and
RDKit-sanitizable among the readouts. The run record contains the checked
artifact identities, terminal scheduler evidence and interpretation.

### 2026-11-26T10:01:03+00:00 — BRD4 JQ1-pocket Stage 1 VAE — handoff

The [completed run](../experiments/brd4/vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md) results were copied to the workspace results
folder. All 17 files and the evidence manifest matched the HPC byte identities.
Released the shared A100 and restored the Mosaic interactive shell.

### 2026-11-26T10:07:48+00:00 — BRD4 JQ1-pocket Stage 1 VAE — saved visualization prepared

The [visualization record](../experiments/brd4/vae-stage1-pocket/runs/20261126T100720Z-vae-stage1-viewer-01/README.md) binds the saved trajectory and
viewer sources. Planned CPU render reads the completed run and tests the viewer's
stacked and legacy formats. No new experiment executed.

### 2026-11-26T10:07:56Z — BRD4 JQ1-pocket Stage 1 VAE — viewer build submitted

LSF 30389290 in hpcint accepted the [CPU viewer build](../experiments/brd4/vae-stage1-pocket/runs/20261126T100720Z-vae-stage1-viewer-01/README.md).

### 2026-11-26T10:07:58Z — BRD4 JQ1-pocket Stage 1 VAE — viewer build started

CPU job 30389290 started on n-62-29-6 using the saved trajectory.

### 2026-11-26T10:08:04Z — BRD4 JQ1-pocket Stage 1 VAE — viewer build completed

The [CPU viewer build](../experiments/brd4/vae-stage1-pocket/runs/20261126T100720Z-vae-stage1-viewer-01/README.md) finished DONE with 14 passing tests and
101 exported states. The exported trace, 21 discrete readouts, and artifact
identities were checked against the saved analysis. No experiment executed.

### 2026-11-26T10:12:20+00:00 — BRD4 JQ1-pocket Stage 1 VAE — visualization delivered

The [interactive viewer](../experiments/brd4/vae-stage1-pocket/runs/20261126T100720Z-vae-stage1-viewer-01/README.md) was copied to the workspace and
verified in the browser at epochs 0, 51 and 100. No experiment executed.

### 2026-11-26T10:22:55+00:00 — BRD4 JQ1-pocket Stage 1 VAE learning-rate sweep — prepared

User authorized submission of three matched arms at rates 10, 1, and 0.1.
The [run record](../experiments/brd4/vae-stage1-pocket-lr-sweep/runs/20261126T102010Z-vae-lr-sweep-01/README.md) binds the staged source, pilot-matched input
digests, command, array indexes and output paths. No experiment executed
during preparation.

### 2026-11-26T10:23:09Z — BRD4 JQ1-pocket Stage 1 VAE learning-rate sweep — submitted

LSF accepted [array 30389409](../experiments/brd4/vae-stage1-pocket-lr-sweep/runs/20261126T102010Z-vae-lr-sweep-01/README.md) into gpua100. Indexes 1, 2, and
3 correspond to rates 10, 1, and 0.1. DTU applied four cores per GPU.
The command and source and scheduler identities are recorded.

### 2026-11-26T10:24:24+00:00 — BRD4 JQ1-pocket Stage 1 VAE learning-rate sweep — handoff

The saved status snapshot shows all three [array elements](../experiments/brd4/vae-stage1-pocket-lr-sweep/runs/20261126T102010Z-vae-lr-sweep-01/README.md)
pending. Start and terminal times and scientific outcomes are unobserved.

### 2026-11-26T10:29:11+00:00 — aspirin latent directions — prepared

The [attempt record](../experiments/vae/aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md) binds the archived source, frozen VAE
checkpoint, input and 10 seeded directions. CPU encoding and decoding only.
No experiment executed during preparation.

### 2026-11-26T10:29:46Z — aspirin latent directions — submitted

LSF accepted [CPU job 30389467](../experiments/vae/aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md) into hpcint. Start and outcome
were pending at submission.

### 2026-11-26T10:29:47Z — aspirin latent directions — started

[CPU job 30389467](../experiments/vae/aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md) started on n-62-29-6.

### 2026-11-26T10:30:27Z — aspirin latent directions — completed

[CPU job 30389467](../experiments/vae/aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md) finished DONE. Verified one center and 80
perturbed decodes, the connected validity and aromatic counts, the latent
array shapes and the 2D molecule grid. The center exactly reconstructed
aspirin. All ten directions preserved aspirin through distance 2.

### 2026-11-26T10:31:56+00:00 — aspirin latent directions — handoff

The [completed run](../experiments/vae/aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md) was copied into the workspace results
folder. All 12 artifacts matched their HPC byte identities. The grid was
visually checked and the CSV and latent arrays are available.

### 2026-11-26T10:45:07+00:00 — aspirin latent directions — dense viewer prepared

The [attempt record](../experiments/vae/aspirin-latent-directions/runs/20261126T104110Z-aspirin-viewer-01/README.md) stages VAE-only decoding of the saved
rays at 0.25 L2 increments and two probability matrices. No experiment
executed during preparation.

### 2026-11-26T10:45:08Z — aspirin latent directions — dense viewer submitted

[CPU job 30389664](../experiments/vae/aspirin-latent-directions/runs/20261126T104110Z-aspirin-viewer-01/README.md) entered hpcint.

### 2026-11-26T10:45:10Z — aspirin latent directions — dense viewer started

Job 30389664 started on n-62-29-6.

### 2026-11-26T10:45:59Z — aspirin latent directions — dense viewer completed

Job 30389664 finished DONE. The [viewer record](../experiments/vae/aspirin-latent-directions/runs/20261126T104110Z-aspirin-viewer-01/README.md) records exact
reproduction of the 81 original samples and byte matching between the HTML's
probability arrays and exported NPZ.

### 2026-11-26T10:48:56+00:00 — aspirin latent directions — dense viewer delivered

The [portable viewer](../experiments/vae/aspirin-latent-directions/runs/20261126T104110Z-aspirin-viewer-01/README.md) and exact probability arrays were copied
and verified in the workspace. Browser checks confirmed direction selection,
distance endpoints, and atom and bond selection.

### 2026-11-26T12:13:27+00:00 — aromatic molecule latent directions — prepared

The [attempt record](../experiments/vae/aromatic-molecule-directions/runs/20261126T121135Z-aromatic-vae-01/README.md) stages four designated PubChem neutral
parent compounds for the aspirin sampling and dense probability protocol.
No experiment executed during preparation.

### 2026-11-26T12:13:37Z — aromatic molecule latent directions — submitted

[Array 30390672](../experiments/vae/aromatic-molecule-directions/runs/20261126T121135Z-aromatic-vae-01/README.md) entered hpcint.

### 2026-11-26T12:13:38Z and 12:14:08Z — aromatic molecule latent directions — started

Indexes 1 and 2 started in the first group, followed by 3 and 4. All four
are CPU-only frozen VAE runs. See the [run record](../experiments/vae/aromatic-molecule-directions/runs/20261126T121135Z-aromatic-vae-01/README.md).

### 2026-11-26T12:15:13Z — aromatic molecule latent directions — completed

All four [CPU jobs](../experiments/vae/aromatic-molecule-directions/runs/20261126T121135Z-aromatic-vae-01/README.md) reached DONE. Each matched the original
aspirin direction arrays and reproduced all 81 of its own sparse points in
the dense export. The verified viewer includes all five molecules. The raw
ibuprofen center failed RDKit and remains present as evidence.

### 2026-11-26T12:20:05Z — aromatic molecule latent directions — handoff

The verified five-molecule library was copied to the Windows workspace and opened
in the in-app browser. Molecule switching preserved the viewing coordinates.
See the [run record](../experiments/vae/aromatic-molecule-directions/runs/20261126T121135Z-aromatic-vae-01/README.md) for the viewer location.

### 2026-11-26T12:35:15Z — aspirin latent interpolation — prepared

Four paths and viewer staged in the [run record](../experiments/vae/aspirin-interpolation/runs/20261126T123255Z-aspirin-interpolation-01/README.md). No experiment ran during preparation.

### 2026-11-26T12:35:30Z — aspirin latent interpolation — submitted and handed off

LSF job 30390836 accepted. The [run record](../experiments/vae/aspirin-interpolation/runs/20261126T123255Z-aspirin-interpolation-01/README.md) lists the output path. Outcome pending.

### 2026-11-26T15:02:51Z — BRD4 VAE single half-step retry — staged and handed off

The [attempt](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261126T145756Z-vae-half-retry-01/README.md) uses an authenticated copy of the fixed-rate sweep
release. Both patched Python files parsed, the launcher passed Bash syntax
checks, and all three arm settings matched the parent except for the output
paths. The VAE preset adds the retry flag. The archived source and manifest
hashes are in the run record. No experiment executed or submitted.

### 2026-11-26T15:05:55Z — BRD4 VAE single half-step retry — submitted and handed off

DTU HPC accepted array 30393303 into gpua100. The first snapshot showed all
three arms pending. See the [run record](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261126T145756Z-vae-half-retry-01/README.md) for the
submission command and evidence. Starts and outcomes were unobserved.

### 2026-11-27T08:20:52Z — BRD4 fixed-rate VAE sweep visualization

Reused the Mosaic results viewer and exported 101 saved states each at
LR 60, 10, 1, and 0.1. The library and hashes are at
`results/visualizations/20261127T082022Z-vae-fixed-rate-viewer-01/`. The library was copied to the Windows workspace.
No experiment executed during visualization.

### 2026-11-27T08:28:26Z — BRD4 VAE half-step retry — V100 replacements prepared

Prepared LR 1 and 0.1 for V100. See the [run record](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261127T082759Z-vae-half-retry-v100-02/README.md). No experiment executed during preparation.

### 2026-11-27T08:29:54Z — BRD4 VAE half-step retry — V100 replacements submitted

Array 30414034 was accepted at 08:29:09 UTC. LR 1 and 0.1 were pending in gpuv100. Cancelled A100 elements 30393303[2] and [3], then verified EXIT. See the [replacement run record](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261127T082759Z-vae-half-retry-v100-02/README.md).

### 2026-11-27T08:34:26Z — BRD4 fixed-rate VAE viewer — run selection corrected

Added a displayed-run picker to the existing Mosaic template. It keeps the
selected update when that update exists in the destination run. Run names use
the library labels and the bulk-action checkboxes have distinct labels.
Updated the viewer in `results/visualizations/20261127T082022Z-vae-fixed-rate-viewer-01/library/`. The prior assets and checksum
manifest are in its sibling `viewer-before-run-switch/`. The four trajectory
payloads were byte-verified against the published manifest. Browser checks
showed a distinct loss for each of the four runs at update 100 and a different
loss curve when switching. No experiment executed.

### 2026-11-27T08:43:34Z — BRD4 VAE half-step retry — completion observed

Scheduler history shows LR 10 on A100 started at 04:39:35Z and completed at
04:45:30Z. LR 1 and LR 0.1 on V100 started at 08:29:10Z and completed at
08:32:00Z, all on 27 November 2026. Each saved manifest records
`single_halving`, 100 updates and 101 states. See the [A100 run](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261126T145756Z-vae-half-retry-01/README.md)
and [V100 replacements](../experiments/brd4/vae-stage1-pocket-half-retry/runs/20261127T082759Z-vae-half-retry-v100-02/README.md). No scientific analysis was performed.

### 2026-11-27T08:49:19Z — BRD4 VAE half-step retry — viewer exports added

Added three 101-state half-step retry runs at LR 10, 1, and 0.1 to the
existing four-run Mosaic viewer at `results/visualizations/20261127T082022Z-vae-fixed-rate-viewer-01/library/`. The local and HPC
library manifests match. The previous index and hashes are preserved in
`retry-export-20261127T084722Z/`. No experiment executed.

### 2026-12-02T10:03:06Z — BRD4 variable-size Stage 1 VAE — implementation only

Implemented the [variable-size VAE modes](../experiments/brd4/vae-stage1-variable-size/README.md)
and three Stage 1 config presets. Thresholding and same-latent add/remove
use compact graphs in the existing Protenix-Tiny scorer. The optional
penalty uses actual count for add/remove and expected count for thresholding.
Parsed the Python changes and YAML presets and checked the targeted diff.
No experiment executed and no job was submitted. Model tests are pending.

### 2026-12-02T10:13:23Z - VAE size configuration consolidated

Moved the selector into `configs/VAE.yaml` with `fixed` as the default. The same config supports `threshold` and `add_remove`. No experiment executed.

### 2026-12-02T10:14:51Z - Protenix-Tiny contact residue weighting

The active Stage 0 and Stage 1 Protenix contact paths read
`contact_residue_percent` from the general YAML. The new term averages each
pocket residue's best ligand contact and uses the configured fraction
of the native contact loss. Stage 1 records the weight for checkpoint
compatibility. Ten synthetic CPU tests passed on DTU HPC. No experiment ran.

### 2026-12-02T10:40:06Z - BRD4 VAE residue weight sweep - prepared

Five V100 arms staged. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-sweep/runs/20261202T103840Z-vae-residue-sweep-01/README.md). No experiment executed during preparation.

### 2026-12-02T10:40:37Z - BRD4 VAE residue weight sweep - submitted

LSF accepted V100 array 30542162. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-sweep/runs/20261202T103840Z-vae-residue-sweep-01/README.md).

### 2026-12-02T10:45:26Z - BRD4 VAE residue sweep - readouts prepared

Staged Vina and protein-frame PAE scores. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-sweep/runs/20261202T104400Z-vae-residue-readouts-01/README.md).

### 2026-12-02T10:48:00Z - BRD4 VAE residue sweep - starts and readout handoff

Optimization 30542162 began; the 0 and 25 percent arms completed. Vina array 30542398 and V100 PAE smoke/array 30542387 and 30542406 were accepted. Superseded PAE array 30542399 exited before dispatch. See the [readout run record](../experiments/brd4/vae-stage1-pocket-residue-sweep/runs/20261202T104400Z-vae-residue-readouts-01/README.md).

### 2026-12-02T12:56:01Z - BRD4 residue-contact sweep - contact and Vina viewer

Reused the Mosaic trajectory viewer for the 0, 25, 50, 75 and 100 percent
arms. Joined Vina by saved update and retained 90 finite scores across
505 states. The exported chart uses a shared contact axis and a shared
Vina axis across runs. Library and hashes: `results/visualizations/20261202T125342Z-brd4-residue-vina-viewer-01/`.
No experiment executed and no plot tests were run.

### 2026-12-02T13:01:04Z - Stage 1 VAE Hessian integration

Ported the full-Hessian central differences and damped Newton solve from dee6428936dcfa70f9cdd5fdbde9409ce604e970 into the VAE-size-experiments working tree. Python sources and VAE.yaml parsed. No model tests, experiments, or submissions ran.

### 2026-12-02T13:06:27Z - VAE rank-16 Hessian integration

Ported the block-Krylov basis from dee6428936dcfa70f9cdd5fdbde9409ce604e970. Stage 1 uses serial probes and a projected damped Newton solve. Python sources and VAE.yaml parsed. No model tests, experiments, or submissions ran.

### 2026-12-02T13:12:44Z — VAE encoder slot allocation — prepared

See the [run record](../experiments/vae/encoder-slot-allocation/runs/20261202T131054Z-vae-slot-01/README.md). No experiment executed during preparation.

### 2026-12-02T13:12:45Z — VAE encoder slot allocation — submitted

CPU job 30547201 was accepted in hpcint. See the [run record](../experiments/vae/encoder-slot-allocation/runs/20261202T131054Z-vae-slot-01/README.md).

### 2026-12-02T13:12:46Z — VAE encoder slot allocation — started

CPU job 30547201 started on n-62-29-7. See the [run record](../experiments/vae/encoder-slot-allocation/runs/20261202T131054Z-vae-slot-01/README.md).

### 2026-12-02T13:13:16Z — VAE encoder slot allocation — completed

Job 30547201 completed the 500 encoder evaluations. All ten identical repeats
matched exactly and all 480 changed layouts differed. The panel includes five
expected valence-invalid fixtures. See the [run record](../experiments/vae/encoder-slot-allocation/runs/20261202T131054Z-vae-slot-01/README.md).

### 2026-12-02T13:42:35Z - BRD4 VAE prior and Vina - prepared

Staged a 1,000-draw study and three paired plots. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261202T133926Z-vae-vina-contact-01/README.md). No experiment executed during preparation.

### 2026-12-02T13:43:21Z - BRD4 VAE prior and Vina - submitted and sampling started

CPU array 30548142 is sampling for V100 array 30548143. Plot job 30548144 was accepted after hpcint rejected the initial wall-time request. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261202T133926Z-vae-vina-contact-01/README.md).

### 2026-12-03T09:43:01Z - BRD4 VAE prior and Vina - completed and handed off

All three stages completed on 2 December 2026. Job 30548144 finished at
15:04:10 UTC. The PNG with three paired plots for 1,000 matched samples was
copied to the local workspace. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261202T133926Z-vae-vina-contact-01/README.md).
No experiment was rerun for the handoff.

### 2026-12-03T09:54:40Z - BRD4 VAE JQ1 and optimized highlights - prepared

Prepared the neutral JQ1 reference and ranked optimized-molecule comparison.
See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T095228Z-vae-vina-highlights-01/README.md). No experiment ran during preparation.

### 2026-12-03T09:54:59Z - BRD4 VAE JQ1 and optimized highlights - submitted

CPU job 30564267 and dependent V100 job 30564268 were accepted. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T095228Z-vae-vina-highlights-01/README.md).

### 2026-12-03T09:58:01Z - BRD4 VAE JQ1 highlights above 0.40 - prepared

Canceled plot job 30564268 before it ran and prepared the [replacement](../experiments/brd4/vae-prior-vina-contact/runs/20261203T095637Z-vae-vina-highlights-over-04-01/README.md). The CPU docking job was retained. No experiment ran during replacement preparation.

### 2026-12-03T09:58:21Z - BRD4 VAE JQ1 highlights above 0.40 - submitted

V100 job 30564285 depends on completed docking. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T095637Z-vae-vina-highlights-over-04-01/README.md).

### 2026-12-03T09:58:37Z - BRD4 VAE JQ1 and optimized highlights - docking started

Job 30564267 started at 09:55:01 UTC. Plot job 30564268 was canceled pending.

### 2026-12-03T10:02:45Z - BRD4 VAE Boltz affinity and Protenix iPAE - runtime prepared

Staged a dependency setup job for the [paired-score comparison](../experiments/brd4/vae-prior-vina-contact/runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md). No experiment ran during preparation.

### 2026-12-03T10:02:59Z - BRD4 VAE Boltz affinity runtime - submitted

CPU dependency setup job 30564313 was accepted. No model predictions were submitted by this job.

### 2026-12-03T10:06:11Z - BRD4 VAE Boltz affinity and Protenix iPAE - scoring and matrix prepared

Staged the input, inference and rendering scripts. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md). No model predictions ran during script preparation.

### 2026-12-03T10:06:50Z - BRD4 VAE Boltz affinity and Protenix iPAE - pilots submitted

Input job 30564379 and pilot jobs 30564381 and 30564382 were submitted. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md).

### 2026-12-03T10:07:34Z - BRD4 VAE JQ1 and optimized highlights - completed and handed off

CPU docking ended at 10:02:31 UTC. Replacement plot job 30564285 ran from 10:03:40 to 10:05:34 UTC. The PNG includes JQ1 and the sole dockable molecule above 0.40. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T095637Z-vae-vina-highlights-over-04-01/README.md).

### 2026-12-03T10:09:20Z - BRD4 VAE variable size - prepared

Staged 12 matched arms at 25 starting atoms. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T100734Z-vae-size-01/README.md). No experiment executed during preparation.

### 2026-12-03T10:09:21Z - BRD4 VAE variable size - submitted

LSF array 30564409 accepted. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T100734Z-vae-size-01/README.md).

### 2026-12-03T10:11:03Z - BRD4 VAE variable size - scheduler handoff

All 12 elements of array 30564409 remained pending with the host job slot limit reported. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T100734Z-vae-size-01/README.md).

### 2026-12-03T10:11:13Z - BRD4 VAE Boltz affinity and Protenix iPAE - pilot retry

The initial iPAE pilot exited before inference because LSF passed group zero. The affinity job was canceled before it ran. The replacement single-element arrays are 30564416 and 30564417. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T101043Z-vae-score-pilot-retry-02/README.md).

### 2026-12-03T10:14:12Z - BRD4 VAE variable size Krylov - prepared

Staged 12 matched arms with rank-16 Krylov from the verified first-order release. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T101316Z-vae-size-krylov-01/README.md). No experiment executed during preparation.

### 2026-12-03T10:14:12Z - BRD4 VAE variable size Krylov - submitted

LSF array 30564470 accepted. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T101316Z-vae-size-krylov-01/README.md).

### 2026-12-03T10:14:35Z - BRD4 VAE variable size Krylov - scheduler handoff

All 12 elements of array 30564470 remained pending. The scheduler confirmed the 180-minute run limit. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T101316Z-vae-size-krylov-01/README.md).

### 2026-12-03T10:15:09Z - BRD4 VAE Protenix iPAE - pilot complete and batch submitted

Job 30564416 validated all 20 pilot predictions. V100 array 30564476 covers the remaining 50 groups. The Boltz runtime, CCD and both weights were staged successfully.

###  - BRD4 VAE Boltz affinity and Protenix iPAE - pilots complete and remaining jobs submitted

Pilot jobs 30564416 and 30564417 each completed group 1 with all 20 scores present. A100 array  and dependent matrix job  were accepted. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md).

### 2026-12-03T10:30:27Z - BRD4 VAE Boltz affinity - queue split submitted

LSF declined an in-place switch. Canceled 24 pending A100 elements and resubmitted those groups as L40S array 30564771. Collector 30564772 integrates both GPU queues. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T103000Z-vae-affinity-queue-retry-03/README.md).

### 2026-12-03T12:26:19Z - PoseBusters binder scoring - prepared

Verified the 100 archive pairs and sealed the scorer. See the [run record](../experiments/binders/posebusters-scoring/runs/20261203T122113Z-posebusters-known-binders-01/README.md). No experiment ran during preparation.

### 2026-12-03T12:26:32Z - PoseBusters binder scoring - submitted

LSF accepted job 30568387 for the 100-pair panel. See the [run record](../experiments/binders/posebusters-scoring/runs/20261203T122113Z-posebusters-known-binders-01/README.md).

### 2026-12-03T12:27:07Z - BRD4 VAE variable size - first completion observed

Fixed-size seed 17 completed all 100 updates in 6 min 54 sec. Eleven first-order elements and all 12 Krylov elements remained pending with no published start estimates. See the [run records](../experiments/brd4/vae-stage1-variable-size/runs/README.md).

### 2026-12-03T12:32:33Z - BRD4 VAE variable size Krylov V100 - prepared

Prepared the V100 replacement. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md). No experiment executed during preparation.

### 2026-12-03T12:32:33Z - BRD4 VAE variable size Krylov V100 - submitted

LSF accepted replacement array 30568465. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md).

### 2026-12-03T12:34:05Z - PoseBusters binder scoring - scheduling replacement

Canceled the pending A100 request 30568387 after persistent host slot and affinity limits. Submitted single L40S job 30568579 with four CPUs. See the [run record](../experiments/binders/posebusters-scoring/runs/20261203T123341Z-posebusters-known-binders-02/README.md).

### 2026-12-03T12:34:11Z - BRD4 VAE variable size Krylov L40S - cancelled

LSF confirmed all 12 elements of array 30564470 exited before start after owner cancellation. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T101316Z-vae-size-krylov-01/README.md).

### 2026-12-03T12:34:11Z - BRD4 VAE variable size Krylov V100 - handoff

Array 30568465 had 12 of 12 elements pending. LSF confirmed the 30-minute wall-time limit for all 12 elements. No start was observed. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md).

### 2026-12-03T12:37:18Z - PoseBusters binder scoring - scheduler handoff

L40S job 30568579 remained pending due to host slot limits. No start or score output was observed. See the [replacement run record](../experiments/binders/posebusters-scoring/runs/20261203T123341Z-posebusters-known-binders-02/README.md).

### 2026-12-03T13:12:58Z - BRD4 VAE variable size first-order - pending elements cancelled

At the user's request, cancelled elements 2–12 of LSF array 30564409. At 2026-12-03T13:12:58Z, LSF reported all 11 as EXIT without start times. Element 1 had completed successfully earlier. See `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/scheduler-cancellation.txt`. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T100734Z-vae-size-01/README.md).

### 2026-12-03T13:12:58Z - BRD4 VAE variable size Krylov V100 - start observed

LSF reported that 30568465[1] started on gpuv100 at Dec 3 13:50:38 2026 (DTU local time). Observed at 2026-12-03T13:12:58Z. See `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/scheduler-cancellation.txt`. See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md).

### 2026-12-03T13:32:37Z — VAE paired edit permutations — prepared

See the [run record](../experiments/vae/encoder-edit-permutations/runs/20261203T133040Z-vae-edit-pairs-01/README.md). No experiment executed during preparation.

### 2026-12-03T13:32:37Z — VAE paired edit permutations — started

One encoder process in interactive allocation 736229.hnode41. See the [run record](../experiments/vae/encoder-edit-permutations/runs/20261203T133040Z-vae-edit-pairs-01/README.md).

### 2026-12-03T13:32:58Z — VAE paired edit permutations — completed

One interactive CPU execution in allocation 736229.hnode41 completed
with exit code 0 and saved 150 primary encoder vectors. The three result
files were copied locally. See the [run record](../experiments/vae/encoder-edit-permutations/runs/20261203T133040Z-vae-edit-pairs-01/README.md).

### 2026-12-03T13:53:54Z - PoseBusters binder scoring - interactive allocation prepared

L40S job 30568579 was pending for a GPU with no scoring outputs. Staged an [interactive A100 request](../experiments/binders/posebusters-scoring/runs/20261203T135320Z-posebusters-known-binders-03/README.md). No experiment ran during preparation.

### 2026-12-03T13:55:28Z - PoseBusters binder scoring - interactive attempt canceled pending

The interactive queue rejected the requested four-hour duration. Job 30570655 received a 15-minute limit and was canceled before it started. Batch job 30568579 remained pending. See the [interactive run record](../experiments/binders/posebusters-scoring/runs/20261203T135320Z-posebusters-known-binders-03/README.md). No scoring ran during this attempt.

### 2026-12-03T13:57:35Z - PoseBusters binder scoring - 15-minute interactive attempt prepared

Verified batch job 30568579 was pending. Prepared the [short interactive attempt](../experiments/binders/posebusters-scoring/runs/20261203T135647Z-posebusters-known-binders-04/README.md). No experiment ran during preparation.

### 2026-12-03T13:58:19Z - PoseBusters binder scoring - 15-minute interactive request accepted

Job 30570847 is pending on gpua100i. Batch job 30568579 remains queued until the interactive allocation starts. See the [run record](../experiments/binders/posebusters-scoring/runs/20261203T135647Z-posebusters-known-binders-04/README.md).

### 2026-12-04T08:34:09Z - PoseBusters binder scoring - timed out, checked

Job 30568579 ran from 2026-12-03T21:49:11Z to 2026-12-04T01:49:47Z and exited at its wall-time limit. Verified 55 Vina scores, 40 contact and PAE scores, and zero Boltz scores. See the [run record](../experiments/binders/posebusters-scoring/runs/20261203T123341Z-posebusters-known-binders-02/README.md). No experiment was rerun for this status check.

### 2026-12-04T08:41:49Z - BRD4 VAE variable size Krylov V100 - outcome and viewer

Seven elements completed and five reached the time limit. Exported all
twelve to the standalone size-sweep HTML using saved artifacts.
See the [run record](../experiments/brd4/vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md).

### 2026-12-04T10:49:51Z - BRD4 VAE Boltz affinity and Protenix iPAE - completed and handed off

Verified 1,002 paired predictions and copied the matrix PNG and CSV. Collector 30564772 finished at 21:50:05 UTC on 3 December 2026. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md). No experiment was rerun.

### 2026-12-04T11:27:24Z - BRD4 archived high-contact Vina - prepared

Staged a saved-graph search and CPU docking readout for the [archived candidates](../experiments/brd4/vae-prior-vina-contact/runs/20261204T112432Z-brd4-high-contact-vina-01/README.md). No experiment ran during preparation.

### 2026-12-04T11:27:51Z - BRD4 archived high-contact Vina - started

Started saved-state docking in interactive allocation 736596.hnode41. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T112432Z-brd4-high-contact-vina-01/README.md).

### 2026-12-04T11:31:54Z - BRD4 archived high-contact Vina - completed and handed off

Two distinct JQ1-pocket molecules above 0.40 logged atom contact produced Vina scores in allocation 736596.hnode41. The [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T112432Z-brd4-high-contact-vina-01/README.md) records the source states and audit coverage.

### 2026-12-04T11:38:48Z - BRD4 fixed-size seed 41 score and matrix - prepared

Staged state 16 from the fixed-size seed 41 run as the only additional molecule. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T113642Z-vae-seed41-matrix-01/README.md). No model ran during preparation.

### 2026-12-04T11:38:59Z - BRD4 fixed-size seed 41 score and matrix - submitted

Job 30583016 scores Protenix and Boltz and renders the amended matrix. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T113642Z-vae-seed41-matrix-01/README.md).

### 2026-12-04T11:42:55Z - BRD4 VAE 10,000-sample matrix - prepared

Staged the 9,000 additional prior draws and matched scoring arrays. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T113944Z-vae-prior-extra-9000-01/README.md). No model ran during preparation.

### 2026-12-04T11:44:59Z - BRD4 fixed-size seed 41 - A100 replacement

Canceled the pending L40S job 30583016. A100 replacement 30583090 uses the same protocol and output folder. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T114438Z-vae-seed41-a100-retry-02/README.md).

### 2026-12-04T11:47:58Z - BRD4 fixed-size seed 41 - started

A100 replacement 30583090 started at 11:45:01 UTC.

### 2026-12-04T11:53:20Z - BRD4 VAE 10,000-sample matrix - submitted

Submitted 450 CPU shards of 20 new accepted draws and the matched GPU readout and collector jobs. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T113944Z-vae-prior-extra-9000-01/README.md).

### 2026-12-04T11:53:49Z - BRD4 fixed-size seed 41 score and matrix - completed and handed off

Job 30583090 rendered 1,003 matched rows. The PNG and scores were copied locally. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T113642Z-vae-seed41-matrix-01/README.md).

### 2026-12-04T11:54:25Z - BRD4 VAE 10,000-sample matrix - docking started

Docking arrays 30583205 and 30583207 have started. Shard-scoring arrays 30583206 and 30583208 follow the corresponding CPU elements. Collector 30583209 will produce the final PNG and CSV.

### 2026-12-04T11:55:19Z - BRD4 VAE safeguarded Krylov size sweep - prepared

Sealed 12 paired Stage 1 arms. See the [run record](../experiments/brd4/vae-stage1-size-backtracking/runs/20261204T115336Z-vae-size-krylov-backtracking-01/README.md) for
source identity, seeds, inputs and the exact command. No experiment executed
during preparation.

### 2026-12-04T11:56:27Z - BRD4 VAE safeguarded Krylov size sweep - submitted

LSF accepted array 30583218 on gpuv100. See the [run record](../experiments/brd4/vae-stage1-size-backtracking/runs/20261204T115336Z-vae-size-krylov-backtracking-01/README.md).

### 2026-12-04T11:56:27Z - BRD4 VAE safeguarded Krylov size sweep - handoff

12 of 12 elements were pending at 2026-12-04T11:56:27Z. No start or terminal outcome was observed. LSF confirmed the 75-minute limit for all elements. See the [scheduler receipt](../results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/scheduler-first.txt).

### 2026-12-04T12:04:33Z - PoseBusters docked-only scoring - prepared

Staged 55 Vina-scored pairs and 23 completed Protenix receipts. See the [run record](../experiments/binders/posebusters-scoring/runs/20261204T120229Z-posebusters-docked-scores-05/README.md). No scoring ran during preparation.

### 2026-12-04T12:05:01Z - PoseBusters docked-only scoring - submitted

LSF accepted Protenix array 30583289, Boltz array 30583290 and collector 30583292. See the [run record](../experiments/binders/posebusters-scoring/runs/20261204T120229Z-posebusters-docked-scores-05/README.md).

### 2026-12-04T12:08:45Z - PoseBusters docked-only scoring - scheduler handoff

Both arrays were pending due to GPU host job-slot limits. The dependent collector remains queued.

### 2026-12-04T12:25:23Z - BRD4 residue weights with safeguarded Krylov - prepared

Prepared 15 matched arms on three seeds. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-krylov/runs/20261204T122416Z-vae-residue-krylov-v100-01/README.md). No experiment ran during preparation.

### 2026-12-04T12:25:48Z - BRD4 residue weights with safeguarded Krylov - submitted

Submitted V100 optimization array 30583498, dependent Vina array 30583499, and dependent V100 PAE array 30583500. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-krylov/runs/20261204T122416Z-vae-residue-krylov-v100-01/README.md).

### 2026-12-04T12:26:33Z - BRD4 residue weights with safeguarded Krylov - corrected submission

Canceled the initial pending arrays after LSF assigned default memory. Replacements 30583502, 30583503 and 30583504 preserve the protocol and explicitly request resources. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-krylov/runs/20261204T122604Z-vae-residue-krylov-v100-02/README.md).

### 2026-12-04T12:29:36Z - BRD4 residue weights with safeguarded Krylov - trajectory-only handoff

Confirmed Vina array 30583503 and PAE array 30583504 canceled pending. The 15-arm optimization 30583502 remains scheduled. No readout ran. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-krylov/runs/20261204T122604Z-vae-residue-krylov-v100-02/README.md).

### 2026-12-04T12:32:06Z - BRD4 Hessian SDF score and matrix - prepared

Staged a saved-molecule readout. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T123042Z-vae-hessian-sdf-score-01/README.md). No model ran during preparation.

### 2026-12-04T14:13:56Z - BRD4 Hessian SDF score and matrix - interactive docking started

Docking started in 736692.hnode41.

### 2026-12-04T14:16:39Z - BRD4 Hessian SDF score and matrix - interactive GPU submitted

Interactive allocation 30584917 covers Protenix and Boltz. Vina completed on the interactive CPU.

### 2026-12-04T14:18:13Z - BRD4 Hessian SDF score and matrix - direct interactive CPU start

Canceled pending GPU request 30584917 as requested. Started the script directly in 736692.hnode41. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T141746Z-vae-hessian-direct-cpu-02/README.md).

### 2026-12-04T14:40:50Z - BRD4 Hessian SDF score and matrix - FP32 CPU retry

Stopped emulated BF16 structure prediction before it completed. Resumed in native FP32 on the same interactive CPU node.

### 2026-12-04T15:03:54Z - BRD4 Hessian SDF score and matrix - completed and handed off

All five metrics completed in direct interactive CPU scripts. The updated PNG and scores were copied locally. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261204T123042Z-vae-hessian-sdf-score-01/README.md).

### 2026-12-07T11:15:44Z - BRD4 VAE 10,000-sample Hessian overlay - prepared

Saved logs show 450 successful docking shards and five Boltz conformer failures. Staged the [saved-results renderer](../experiments/brd4/vae-prior-vina-contact/runs/20261207T111404Z-vae-10000-overlay-01/README.md). No model ran.

### 2026-12-07T11:16:34Z - BRD4 VAE 10,000-sample Hessian overlay - completed

Rendered all available scores, including 9,995 random-sample affinity scores and the Hessian overlay. See the [run record](../experiments/brd4/vae-prior-vina-contact/runs/20261207T111404Z-vae-10000-overlay-01/README.md). No models were rerun.

### 2026-12-07T11:34:59Z - BRD4 VAE safeguarded Krylov size sweep - start and completion observed

At 2026-12-07T11:34:59Z, all 12 LSF logs reported successful completion. The first element started at 2026-12-04T12:56:34+01:00. The last result was reported at 2026-12-04T19:52:49+01:00. Each arm contributed 101 saved states. See the per-element logs in `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01`. See the [run record](../experiments/brd4/vae-stage1-size-backtracking/runs/20261204T115336Z-vae-size-krylov-backtracking-01/README.md).

### 2026-12-07T11:34:59Z - BRD4 VAE safeguarded Krylov size sweep - HTML handoff

Exported all 12 completed runs to the standalone HTML. See the [run record](../experiments/brd4/vae-stage1-size-backtracking/runs/20261204T115336Z-vae-size-krylov-backtracking-01/README.md).

### 2026-12-07T11:37:29Z - BRD4 residue weights with safeguarded Krylov - completed and viewer exported

All 15 optimization elements completed with 101 states each. The offline viewer uses the saved trajectories. See the [run record](../experiments/brd4/vae-stage1-pocket-residue-krylov/runs/20261204T122604Z-vae-residue-krylov-v100-02/README.md). No experiment was rerun.

### 2026-12-07T12:44:43Z - PoseBusters docked-only scoring - completed and plotting submitted

Verified 55 complete pairs in the collector output. CPU job 30632202 renders the stored scores. No scoring experiment reran for this report.

### 2026-12-07T12:45:39Z - PoseBusters docked-only figures - completed and handed off

Verified 55 complete pairs, seven histograms and 21 pairwise plots. Render job 30632202 completed. Both PNGs were copied to the local workspace. No scoring experiment reran for this report.

### 2026-12-09T11:56:07Z — DBMol VAE shells outside the typical radius — prepared

The [run record](../experiments/vae/outside-prior/runs/20261209T115424Z-vae-outside-prior-01/README.md) stages 30 frozen decodes with L2 radii 32, 80 and 160. No experiment executed during preparation.

### 2026-12-09T11:56:07Z — DBMol VAE shells outside the typical radius — started

The [driver](../experiments/vae/outside-prior/runs/20261209T115424Z-vae-outside-prior-01/README.md) started inside allocated CPU session 738164.hnode41 on n-62-30-5.

### 2026-12-09T11:58:07Z — DBMol VAE shells outside the typical radius — completed and handed off

The [attempt](../experiments/vae/outside-prior/runs/20261209T115424Z-vae-outside-prior-01/README.md) completed 30 decodes on an allocated DTU HPC CPU
and saved a single verified results JSON. The 2, 5 and 10 standard
deviation shells contained 7, 1 and 0 RDKit-valid decodes out of 10 each.

### 2026-12-09T12:03:56Z — DBMol VAE shell extension — prepared

Staged 140 independent decodes preserving the original 30 rows. See the [run record](../experiments/vae/outside-prior/runs/20261209T120222Z-vae-outside-prior-02/README.md). No experiment executed during preparation.

### 2026-12-09T12:03:56Z — DBMol VAE shell extension — started

The [driver](../experiments/vae/outside-prior/runs/20261209T120222Z-vae-outside-prior-02/README.md) started inside allocated CPU session 738164.hnode41 on n-62-30-5.

### 2026-12-09T12:04:10Z — DBMol VAE shell extension — completed and handed off

The [attempt](../experiments/vae/outside-prior/runs/20261209T120222Z-vae-outside-prior-02/README.md) decoded 140 new samples on allocated DTU HPC CPU
resources. The combined JSON contains 170 entries, including the original
30 rows field-for-field. The requested 0.25, 0.5, 1, 2 and 3 standard-deviation
shells each contain 30 samples.

### 2026-12-09T12:22:22Z - DBMol VAE prior validity - prepared

Staged 10,000 unconditional prior draws. See the [run record](../experiments/vae/prior-validity/runs/20261209T122058Z-vae-prior-validity-01/README.md). No experiment ran during preparation.

### 2026-12-09T12:22:32Z - DBMol VAE prior validity - started

Decoded prior draws and ran PCA then classification in interactive CPU allocation 738171.hnode41.

### 2026-12-09T12:23:56Z — saved VAE latent sampling — prepared

See the [run record](../experiments/vae/saved-latent-sampling/runs/20261209T122209Z-vae-saved-rms-01/README.md). No model ran during preparation.

### 2026-12-09T12:24:07Z — saved VAE latent sampling — completed and handed off

The [collector](../experiments/vae/saved-latent-sampling/runs/20261209T122209Z-vae-saved-rms-01/README.md) saved 50 random observations across ten runs
and 52 Stage 1 checkpoint observations. The JSON copied locally matched
the HPC checksum. No model or optimization ran.

### 2026-12-09T12:37:33Z - DBMol VAE prior validity - completed and handed off

Completed 10,000 unconditional decodes, a shared PCA and two held-out classifiers. See the [run record](../experiments/vae/prior-validity/runs/20261209T122058Z-vae-prior-validity-01/README.md).

### 2026-12-09T12:47:27Z - DBMol VAE prior validity k-nearest neighbors - prepared

Staged saved-latent analysis. See the [run record](../experiments/vae/prior-validity/runs/20261209T124558Z-vae-prior-knn-01/README.md). No model ran.

### 2026-12-09T12:47:37Z - DBMol VAE prior validity k-nearest neighbors - started

Started on allocated CPU 738171.hnode41.

### 2026-12-09T12:48:33Z - DBMol VAE prior validity k-nearest neighbors - completed

Selected k = 2,401 using five folds and evaluated the fixed test set. See the [run record](../experiments/vae/prior-validity/runs/20261209T124558Z-vae-prior-knn-01/README.md).

### 2026-12-09T12:55:36Z - DBMol VAE valid and invalid PCA fits - prepared

Staged a saved-latent analysis. See the [run record](../experiments/vae/prior-validity/runs/20261209T125457Z-vae-class-fitted-pca-01/README.md). No model ran during preparation.

### 2026-12-09T12:55:48Z - DBMol VAE valid and invalid PCA fits - started

Started saved-latent analysis in 738171.hnode41.

### 2026-12-09T12:56:17Z - DBMol VAE valid and invalid PCA fits - export retry

Fixed the coordinate export after a duplicate key. The replacement started on interactive CPU allocation 738171.hnode41.

### 2026-12-09T12:56:21Z - DBMol VAE valid and invalid PCA fits - completed

Rendered both class-fitted projections. See the [run record](../experiments/vae/prior-validity/runs/20261209T125700Z-vae-class-fitted-pca-02/README.md). No model ran.

### 2026-12-09T13:08:20Z - DBMol VAE cosine k-nearest neighbors - prepared

Staged a cosine-distance follow-up. See the [run record](../experiments/vae/prior-validity/runs/20261209T130749Z-vae-prior-knn-cosine-01/README.md). No model ran during preparation.

### 2026-12-09T13:08:28Z - DBMol VAE cosine k-nearest neighbors - started

Started on allocated CPU 738171.hnode41.

### 2026-12-09T13:09:16Z - DBMol VAE cosine k-nearest neighbors - completed

Selected k = 1,601 and evaluated the fixed held-out split. See the [run record](../experiments/vae/prior-validity/runs/20261209T130749Z-vae-prior-knn-cosine-01/README.md).

### 2026-12-09T13:21:33Z - DBMol VAE cosine neighbor agreement - prepared

Staged a saved-latent analysis. See the [run record](../experiments/vae/prior-validity/runs/20261209T132044Z-vae-cosine-neighbor-agreement-01/README.md). No model ran during preparation.

### 2026-12-09T13:21:47Z - DBMol VAE cosine neighbor agreement - started

Started on allocated CPU 738171.hnode41.

### 2026-12-09T13:21:52Z - DBMol VAE cosine neighbor agreement - completed

Plotted mean same-class counts and fractions for all draws. See the [run record](../experiments/vae/prior-validity/runs/20261209T132044Z-vae-cosine-neighbor-agreement-01/README.md). No model ran.

### 2026-12-09T13:26:58Z - DBMol VAE whitened inner-product agreement - prepared

Staged a saved-latent follow-up. See the [run record](../experiments/vae/prior-validity/runs/20261209T132623Z-vae-wip-neighbor-agreement-01/README.md). No model ran.

### 2026-12-09T13:27:11Z - DBMol VAE whitened inner-product neighbor agreement - started

Started on allocated CPU 738171.hnode41.

### 2026-12-09T13:27:17Z - DBMol VAE whitened inner-product neighbor agreement - completed

Rendered same-class counts and fractions. See the [run record](../experiments/vae/prior-validity/runs/20261209T132623Z-vae-wip-neighbor-agreement-01/README.md). No model ran.

### 2026-12-09T13:34:28Z - DBMol VAE whitened neighbor extremes - prepared

Staged saved-latent ranking. See the [run record](../experiments/vae/prior-validity/runs/20261209T133344Z-vae-wip-neighbor-extremes-01/README.md). No model ran.

### 2026-12-09T13:34:44Z - DBMol VAE whitened neighbor extremes - started

Started on allocated CPU 738171.hnode41.

### 2026-12-09T13:34:48Z - DBMol VAE whitened neighbor extremes - completed

Verified the rankings against aggregate counts. See the [run record](../experiments/vae/prior-validity/runs/20261209T133344Z-vae-wip-neighbor-extremes-01/README.md). No model ran.
