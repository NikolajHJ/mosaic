# Small-molecule design

Stage 0 starts with a ligand and tries to improve its predicted contacts with
a protein pocket. The number of ligand atoms stays fixed, but the optimizer
can change the type of each atom and the bonds between them.

Start with `generate_molecule.py`, then read `Stage0/pipeline.py` to follow the
whole run: prepare the inputs, score the molecule, update it, and save results.

Each stage has its own folder. The `core/` folder holds code that the stages
share for preparing inputs, calling the models, and updating the molecule.

| File | What it does |
| --- | --- |
| `generate_molecule.py` | Start here. See how the two YAML files are read and how the requested stage is selected. |
| `Stage0/pipeline.py` | Read this next for the full run: prepare the pocket and ligand, score each candidate, update it, and save the trajectory. |
| `core/pocket.py` | Reads the protein structure and identifies pocket residues from a reference ligand or a residue list. |
| `core/boltz2/` | Prepares the fixed proteinÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“ligand pose and runs the Boltz2 affinity worker. |
| `core/experiment.py` | Extracts the target sequence and pocket from the structure file. Also works out the loss weights at each update. |
| `core/state.py` | Defines the atom and bond probability arrays. Each possible bond is stored once, including pairs that currently have no bond. |
| `core/features.py` | Prepares the model input once, then fills in the current ligand probabilities at each update. |
| `core/contracts.py` | Defines what each step passes to the next, including which model positions are ligand atoms and which are protein residues. |
| `core/protenix.py` | Runs the fixed Protenix-Tiny model and returns distance scores that the loss can use. |
| `core/native_hook.py` | Keeps information from the starting ligand shape out of the design as atom and bond choices change. |
| `core/losses.py` | Turns distance predictions into contact or pocket coverage scores. |
| `core/optimizers.py` | Uses gradients and the learning rate to change the candidate while keeping its probabilities valid. |

In `configs/general_config.yaml`, set the protein file and chain, and fill in
the pocket residues or give a `reference_ligand` (chain, residue name and number).
Set `n_atoms` to the number of ligand atom slots. Put the starting molecule
settings under `initialization` in the same general YAML.

- **Stage 0, Protenix-Tiny** uses `initialization.smiles` for a clean molecule
  or `initialization.input` for a folder with a prepared graph and its
  `initialization.json`. Set `n_atoms` to the number of heavy atoms.
- **Stage 0, Boltz2** starts from the prepared chain or uses a graph from
  `initialization.input`. Match `n_atoms` to the prepared context.
- **Stages 1 and 2** use `initialization.random` for a fresh start. Set its
  carbon probability, expected degree, and atom and bond noise. Set
  `initialization.checkpoint` to continue from a compatible saved graph.

Paths in the general YAML are relative to that file.

On an allocated DTU HPC GPU, use an environment with the audited Protenij
revision recorded in `core/native_hook.py` and the staged Protenix-Tiny assets.
Set `model_cache` to their directory if it differs from the Mosaic cache default.

```bash
PYTHONPATH=src python -m mosaic.small_molecule.generate_molecule \
  --general-config configs/general_config.yaml \
  --stage-config configs/stage0.yaml
```

The stage YAML lists losses and their weights. `contact` and `pocket_coverage`
are available. An optional `weight_schedule` takes one-based `update` keyframes
with `weights_pct` entries for every configured loss, summing to 100.

The output folder contains copies of both YAMLs, the selected target, the loss
trace, and atom and bond probabilities for the initial state and every update.
The stage uses the target sequence without a searched MSA or a coordinate
template. Contact scores do not measure binding affinity.

For the unconstrained **Stage 1** baseline, see the [BRD4 run guide](../../../experiments/brd4/stage1-baseline/README.md). Stage 1 defaults to whole-domain contact scoring and measures the raw discrete graph. For Protenix-Tiny, set `contact_scope: pocket` in the general YAML and add a pocket specification. See the [BRD4 JQ1-pocket example](../../../experiments/brd4/vae-stage1-pocket/README.md). See the [Stage 2 guide](Stage2/README.md) to add chemistry after each update. The [Stage 3 package](Stage3/README.md) adds optional DeFoG guidance through that same pipeline's `defog` block.

### Mix atom and pocket-residue contact scores

In the general YAML, set `contact_residue_percent` to a number from 0 to 100.
For Stage 1 or 2, use `contact_scope: pocket` and provide a pocket. For Stage 0,
use the Protenix-Tiny `contact` term and provide a pocket.

```yaml
contact_scope: pocket
contact_residue_percent: 50
```

[NativeContactLoss](core/losses.py) averages two reductions of the same
atom-by-residue contact probabilities. The atom score averages each ligand
atom's best residue contact. The residue score averages each pocket residue's
best ligand-atom contact. The loss is the negative weighted average of the two.
At 50 they have equal weight. Omit the percentage or set it to 0 for atom-only
scoring. Set it to 100 for residue-only scoring. The separate Stage 0
`pocket_coverage` term uses its own reduction and weight.

### Optimize a VAE latent

Add `use_vae: true` to your general or stage YAML and run the usual command
with Stage 0 or Stage 1. Stage 2 can use the same latent updates with `operators.mode: none`
and differentiable losses. Its post-update graph edits require direct graph
optimization. You can also select the [VAE preset](../../../configs/VAE.yaml)
for Stage 1 scoring:

```bash
PYTHONPATH=src python -m mosaic.small_molecule.generate_molecule \
  --general-config configs/general_config.yaml --stage-config configs/VAE.yaml
```

The bundled epoch-45 encoder and decoder run frozen on CPU. The scorer and
objective still come from the general and stage YAMLs. `learning_rate` updates
the latent using the scorer's derivatives of atom and bond probabilities.
The Stage 1 `eta_X` and `eta_E` overrides apply only to direct graph updates.
With `initialization.smiles`, the start is the encoder's posterior mean.
With no starting molecule, the runner draws one standard-normal latent using
`seed`. By default, `n_atoms` stays fixed throughout the trajectory. In Stage 1
with Protenix-Tiny, [variable sizing](../../../experiments/brd4/vae-stage1-variable-size/README.md)
uses `n_atoms` as the starting count. For SMILES it must match the heavy-atom
count. Mosaic scores its six neutral element
categories and five bond states. Raw hard readouts use this same graph.
Stage 1 can resume a saved VAE `checkpoint.npz` with the same model and slots.

#### Mix contact and synthesizability

Stage 1 with Protenix-Tiny accepts an optional `synthesis` block in the stage YAML.
It works with fixed atom counts, threshold sizing, and add/remove sizing.

```yaml
synthesis:
  model: synfrag
  weight: 0.1
  checkpoint: /path/to/synfrag_default.pth
```

Set `model: dfrscore` and provide `Best_model_163.pt` to use DFRscore.
Set the weight to zero or omit the block for contact-only optimization.
Otherwise the minimized objective is
`(1 - weight) * contact_loss + weight * synthesis_difficulty`.
Both terms are in their native units. The weight sets the loss coefficients.
The separate atom-count penalty still applies when configured.

Set `synthesis.log_losses: true` to combine the logarithms of the positive objectives.
The contact term becomes log(max(1 - contact probability, 1e-6)).
The synthesis term becomes log(max(difficulty, 1e-6)). Values at or
below the floor are saturated. The weight still sets the coefficients
and the atom-count penalty is added separately. The trace records the raw
scores and the unweighted log terms. The default combination is linear.
With logarithmic weighting, a zero synthesis weight evaluates the log
contact objective without loading a synthesis checkpoint.

The adapters use the current occupied atom slots, atom probabilities and
symmetric bond probabilities. Their chemical features approximate the original
discrete features, including ring membership and hybridization. Both frozen
networks supply first derivatives to the VAE update. The Krylov probes and
backtracking trials use the same mixed objective. Stage 1 records the loss,
raw contact term, synthesis difficulty and checkpoint hash separately.

Use a checkpoint in your own authorized storage. Relative checkpoint paths
resolve from the stage YAML. The pinned weights are
[SynFrag's synfrag_default.pth](https://raw.githubusercontent.com/simmzx/SynFrag/2c6cacec198c2746cade22643330d38cc19c62a4/checkpoints/synfrag_default.pth)
and [DFRscore's Best_model_163.pt](https://github.com/Hwoo-Kim/DFRscore/blob/main/save/PubChem/DFRscore/Best_model_163.pt).
The loader checks the published files against the hashes used by the original
[relaxed adapters](https://github.com/NikolajHJ/mosaic/blob/2a5665a13aedc9fe992a178111b7816b1c62b46b/experiments/latent-design/protenix-vae/restart-evaluation.md).

#### Choose the latent optimizer

Existing configurations use SGD. To try damped Newton, add the following
block to the general YAML or the VAE stage YAML. Keep all `vae` settings
in a single file. Both methods use the general YAML's `learning_rate`.

```yaml
use_vae: true
vae:
  optimizer: hessian
  rank: 16  # Worked well in the BRD4 pilots. Tune for other models and losses.
```

To return to SGD, set `optimizer: sgd` and remove `rank`. To compare the
methods with identical safeguards, explicitly set the same clipping limits
and backtracking flag under `vae` for both runs.

| Setting under `vae` | SGD default | Hessian default | Meaning |
| --- | --- | --- | --- |
| `rank` | Omit | 16 or the latent dimension if smaller | Subspace size from 1 to the latent dimension |
| `gradient_clip` | `null` | `1.0` | L2 cap on the center gradient used for the direction |
| `step_clip` | `null` | `0.5` | Maximum L2 displacement after learning-rate scaling |
| `backtracking` | `false` | `true` | Try the proposal and up to eight halvings |

Set either limit to `null` to disable it. SGD steps along the negative
gradient. Hessian mode constructs a fresh block Krylov basis containing the
gradient and estimates curvature from **unclipped** latent gradients at
offsets of Ãƒâ€šÃ‚Â±0.0025. It symmetrizes the projected Hessian and shifts the
eigenvalues by a common amount until the smallest is at least the larger
of 0.5 and 0.001 times the spectral radius. It solves the resulting Newton
system in the subspace and maps the direction back to the full latent.
Both methods then multiply by the learning rate and apply the step cap.

Rank 16 costs 32 additional scorer evaluations per nonstationary update,
plus any backtracking trials. The runner evaluates probes serially and
uses the same prepared loss and random key throughout each update.
Backtracking accepts the first trial that lowers the current total loss by
more than `1e-7 * min(1, abs(current_loss))`. Scaling this tolerance down
allows progress on small objectives. A rejected attempt keeps the latent and counts toward
`epochs`. With a step cap, rejection quarters the radius and acceptance
doubles it up to the cap. A changed schedule or random key at the next
update can change the reported loss. A lower relaxed loss does not
guarantee a valid or better-scoring discrete molecule.

The manifest records the resolved settings. Inspect `latent_update` in
Stage 0's trace or `previous_latent_update` in Stage 1 for the probe and
trial counts, clipping flags, acceptance, step norm and damping shift.
Stage 1 restores the radius when resuming with the same optimizer settings.
Older checkpoints and changed optimizer settings start at the configured cap.

The [BRD4 experiments and Vina pilot](https://github.com/NikolajHJ/mosaic/blob/codex/protenix-latent-full-hessian/training/vae/experiments/vae/protenix_stability/hessian/README.md)
use a different VAE and scorer interface. The Vina pilot differentiates a
docking predictor and schedules separate redocking of valid molecules. Selecting Hessian
here leaves the YAML's scoring objective unchanged. The pilots used step
clipping. The separate gradient cap is a new safeguard in this runner.

#### Replace the VAE

To replace the bundled model, put the `vae` settings in either YAML. Relative
paths resolve beside the file containing the setting:

```yaml
use_vae: true
vae:
  checkpoint: ../models/my-vae/runtime.pt
```

See the [model guide](../../../models/dbmol-vae/README.md) for the export format.

To use **Boltz2**, set `model: boltz2` in the general YAML and supply a prepared
context, affinity checkpoint, and GPU worker interpreter. Both Stage 0 and
Stage 1 then use fixed-pose affinity instead of the Protenix-Tiny contact
score. See [the Boltz2 guide](../../../experiments/brd4/stage1-baseline/boltz2.md)
for the example config and preparation steps.
