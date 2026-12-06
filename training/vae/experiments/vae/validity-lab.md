# Independent experiments on VAE validity

**Status on 5 December 2026.** This is the protocol for nine
study arms. No validity result from these arms is available yet. The
study leaves production checkpoints and training objectives unchanged.

The release was staged under `/work3/s234818/mosaic/validity-lab-20261205a`.
Its SHA-256 is `b3503d78986195ff7a9b30dd3529868b1d124bfa4909563761a7e4accccc41cc`.
The local copy is under `~/mosaic-artifacts/validity-lab-20261205a`.
All 25 targeted CPU tests passed from the extracted archive, including
short synthetic training tests. The DTU dry run verified all nine commands,
their dependencies, the parent checkpoint hash and the dataset path.
`dry-run.jsonl` contains placeholder dependency IDs. Use the submitter
to generate real IDs. No study jobs were submitted during implementation.
GPU runtime and performance on real molecules remain unverified.

Can we make the first graph decoded from a random latent valid more often
while preserving molecule size, diversity, functional groups and
reconstruction? The [bridge confirmation](bridge-confirmation.md) gives a
reason to measure these outcomes together. Out of 50,000 draws, wide 64
produced 49 more valid graphs than the control but 429 fewer valid aromatic
graphs. It reduced disconnections and increased valence failures.

These experiments separate two ways of changing the output distribution.
Changing the sampler moves probability mass between regions of a frozen
decoder. Changing the decoder can change which graph wins at a fixed
latent. Neither experiment on its own establishes an improvement in the
other.

## Evaluation

The [runner](validity_lab.py) authenticates the [pinned control
checkpoint](submit_bridge_confirmation.py) at update 650422 and the
balanced dataset. Every arm records the parent, dataset and source
archive hashes. The audit supplies the original model's reference panels.

| Panel | Seed | Draws | Purpose |
|---|---:|---:|---|
| Screen | 26120641 | 8,192 | Prior comparison and training trajectories |
| Fresh | 26120642 | 50,000 | Main comparison at the fixed final update |
| Edit probe | 26120643 | 256 | Response to a latent gradient |
| Posterior | 26120644 for rows, 26120645 for noise | 8,192 | Held-out PubChem encodings, excluding both reconstruction panels |

Count every attempt in the denominator. For each candidate, take one
argmax graph per latent and run the native checker. No retries, search,
graph edits or choice between decoders at inference. Search during training
can supply supervision. A successful search is never a successful draw.

On the shared 50,000-draw panel, compare identical draw indices. Count a
fix when the reference fails and the candidate passes, and a regression
for the reverse. The validity difference in percentage points is
`100 × (fixes − regressions) / 50,000`. For a learned sampler the matched
quantity is the input noise. The decoder receives different coordinates.

Each screen and fresh panel also checks deterministic reconstruction on
2,048 held-out PubChem rows. Its `draws.json` retains per-draw outcomes
and `summary.json` reports Wilson intervals, first failures, mean size,
valid and exact reconstructions, and valid aromatic and amide yields
per 1,000 attempts. Inspect distinct identities and nonempty Murcko
scaffolds overall and by size. The reference for
`distinct_absent_from_reference` contains only the 65,536 training
rows sampled for fitting. Absence cannot establish novelty against
the full training corpus.

A rise in validity accompanied by smaller molecules, fewer distinct
structures or lower motif yields calls for a closer look at the
distribution. Sampling intervals describe the
tested checkpoints. Selecting among many arms on the same panel calls for
fresh confirmation and independent training seeds.

## Auditing failures

The [audit](validity_lab_audit.py) draws 96,000 training latents from
the standard Gaussian (seed 26120611). For each failure it records
the first rejection, tests connectivity on the occupied slots and
asks RDKit to detect chemistry problems independently. In `audit.json`,
`overlap` counts **sets of tags**. A native reason and an RDKit exception
may describe the same fault. The inventory can expose disconnection
hidden by a sanitization failure, though the detected problems need
not be exhaustive.

For sanitization and connectivity failures, keep up to four distinct
complete bond matrices that pass the checker. The
[bounded search](../../src/latentmol/guidance/joint_bond_repair.py)
considers bridges, valence changes, ring edits and compatible pairs
of edits. If it finds none, try the joint repair teacher. The reported
coverage is limited by the search budget.

### Do valid graphs bracket an invalid one?

For the first 2,048 failures, probe two independent random directions
(seed 26120612). Sample offsets of 0, ±0.005, ±0.015, ±0.04 and ±0.10
in root-mean-square distance per latent coordinate. Skip a line if
decoding its center again changes the graph. Take the nearest valid
grid point on each side of the failed center. Inspect
`lines.jsonl.gz` for validity along the grid and, within each bracket,
the masked labels, conditional winners and top-two score gaps at
changing sites.

| Tag | What was observed |
|---|---|
| `bracketed` | A valid grid point on both sides of the failure |
| `endpoint_mixture` | Every atom, charge and bond label at the center agrees with at least one endpoint |
| `occupied_before_attachment` | A slot absent at one endpoint is occupied and isolated at the center and attached at the other endpoint |
| `aromatic_transition` | At least one changed pair has an aromatic bond label at one endpoint |
| `attachment_swap` | An atom exchanges neighbors between endpoints and has both kinds of attachment or neither at the center |

The last two tags require an endpoint mixture, identical atoms and
charges at all three points and 2–8 bond differences between the
endpoints. These conditions also qualify a pair of endpoint targets for
training. Retain the first qualifying bracket per center. Occupancy
changes can explain a failure even when neither endpoint qualifies for
bond supervision.

Pattern counts in `audit.json` count each tag at most once per failed
center across both lines. Divide by `counts.traced`, including
unbracketed centers. Tags overlap. The center test says nothing about
unsampled points or the order of all changes between endpoints. A
miss can result from the chosen directions or spacing.

Reserve every fifth qualifying bracket and exclude its center from all
training pools. Save those coordinates in `transition-holdout.pt`.
The audit and each fitted head evaluate 17 points per reserved path.
`transition-probe.json` estimates the fraction of the path that is
invalid by trapezoidal integration, and checks both endpoint SMILES
against the original decoder. Inspect the subset with distinct endpoint
identities separately. One valid molecule at both ends can arise from
different slot assignments. The estimated width is conditional on the
selected brackets and limited by the grid resolution.

Otherwise retain the first 16,384 valid draws and failures with a repair or
endpoint target. Rows of `latents.pt` correspond in order to
`bank.jsonl.gz`. The stored `index` is the original draw number. Before
fitting, regenerate logits in batches of 16, compare a hash of the
discrete graph and rerun the checker on each selected repair or
endpoint. A changed graph or failed target stops the run.

## Changing the prior

[PriorTransport](../../src/latentmol/models/prior_transport.py) fits
coordinates for the existing decoder. Fit to draws from the aggregate
training posterior. Using only the posterior means would omit the variance
within each molecule's posterior. Keep the VAE frozen throughout.

| Distribution | Question |
|---|---|
| Standard Gaussian | What does the original decoder do on unmodified random noise? |
| Fitted Gaussian | How much do the mean and full covariance explain? |
| Normalizing flow | Does fitting nonlinear dependence improve on the fitted Gaussian? |
| Held-out posterior | How often does the decoder succeed near encodings of real validation molecules? |

For the Gaussian, estimate the population covariance in float64, add
`1e-5 I` and take its Cholesky factor `L`. Decode `mean + L ε` for
standard normal noise `ε`. The flow substitutes `f(ε)` for `ε` and
starts with `f` equal to the identity. Each layer holds half the latent
fixed and predicts a shift and bounded log scale for the other half.
The fixed half alternates. Maximize the density of training posterior
draws using the inverse map and its log Jacobian determinant.

The [fitting code](validity_lab_prior.py) uses 65,536 balanced training
rows sampled uniformly without replacement, with one posterior draw
per row. Both fits use the same rows and noise. Seeds 26120631–26120634
govern row sampling, initialization, posterior noise and minibatches
respectively. The flow has six layers with hidden width 256 and a
log-scale bound of 1.5. Train for 3,000 steps of 256 examples using
AdamW (learning rate 0.0003, weight decay 0.0001, gradient norm cap 1).
Check the forward-inverse round trip on the first 256 training draws
with absolute and relative tolerances of 0.0001. Save the settings and
weights in `transport.pt` and the maximum observed error in
`transport.json`.

For the screen comparison in `matched-sizes.json`, group **all attempts**
by decoded atom count. At each size take the smallest draw count across the
distributions as a common weight. Compute validity and valid aromatic
yield within each size, then average using those weights. Sizes absent
from any distribution receive zero weight. Read `matched_mass` and
the size histograms alongside the raw rates. This comparison reduces
the influence of different size frequencies but does not control for
composition or structural complexity at the same size. The `prior`
arm compares three distributions. The `flow` arm recomputes weights
with all four, so compare rates within the same file.

The held-out posterior requires real input molecules. Its validity
measures a distribution gap, with no guarantee that a fitted prior can
close it. A better density fit need not improve validity.

For use as an autoencoder, `TransportedVAE` maps encoded latents through
the inverse transport and applies the forward transport before decoding.
The two maps should cancel up to floating-point error. Inverse mapping
the original posterior mean need not give the new posterior mean for a
nonlinear flow. Keep track of which coordinates a downstream model uses.

## Changing the bond readout

[BondCorrection](../../src/latentmol/models/bond_attention_correction.py)
preserves the original atom and charge logits. It sees soft and sharp
bond probabilities, incident bond counts, score gaps and measures of
alternative paths between atoms. The new head starts at the identity
and adds symmetric bond logit offsets bounded in magnitude by 4.
Graphs whose atom identities or charges preclude a valid assignment
remain a limitation.

The [shared head and objectives](../../src/latentmol/guidance/validity_lab.py)
test three distinct ideas.

* **Scratchpad.** Six learned vectors of width 64 attend to atoms and
  unordered pairs, exchange information with one another and supply
  context to each pair through attention. A zero-initialized projection
  adds their contribution before the offset bound. All pairs have
  access to the same graph summary. This also increases head capacity.
* **Whole alternatives.** For every checked candidate graph, compute the
  target label's margin over its strongest rival on each occupied pair.
  Penalize the largest shortfall from 0.5 among edited pairs. Add the
  sum of shortfalls on unchanged pairs, where the desired margin is
  half the original margin capped at 0.25. Use the lowest whole-graph
  cost per example, then average over examples. The first minimum wins
  a tie. Mixing individual edges from different valid solutions could
  produce an invalid target.
* **Protected updates.** Split valid examples into aromatic and other
  graphs. Within each group, form a smooth penalty on original labels
  whose current margin is below 0.5, including absent bonds. Project the
  proposed AdamW parameter displacement onto the intersection of the
  half-spaces where neither penalty increases to first order. Keep the
  AdamW moments. Empty groups supply no constraint. This protects
  group averages locally and cannot guarantee preservation of individual
  graphs after a finite step.

### Matched comparisons

The [head runner](validity_lab_heads.py) draws 8 repair examples and
24 valid examples with replacement at each of 3,000 updates. The
valid examples target their original bond matrices. All heads use
AdamW (learning rate 0.001, weight decay 0.0001, gradient norm cap 1).
Seeds 26120621–26120623 govern initialization, the common minibatches
and extra samples respectively. Train only the added head.

| Arm | Compare with | Difference |
|---|---|---|
| `head` | Frozen parent | Standard attention head trained on the first repair per failure |
| `scratchpad` | `head` | Add shared vectors with the same supervision |
| `transition` | `scratchpad` | Replace four repair examples with bracketed failures, each supervised by the better of its two valid endpoints |
| `protected` | `head` | Constrain each step using the 24 valid examples plus 8 valid aromatic examples, falling back to general valid examples if necessary |
| `alternatives` | `head` | Allow all stored repairs for each failure |
| `corrupt` | `head` | Replace four repair examples with synthetic failures with a known valid original |

The transition comparison changes both the distribution of failures
and the source and number of targets. The repair and transition pools
may contain the same latent. An improvement would motivate separating
these effects on a fixed set of failures.

For synthetic failures, collect bond score vectors from edges changed
by the first repair. Match each donor to a valid graph by element and
charge at both ends and the intended bond label. Sample up to 12
existing and 12 absent pairs per valid graph in random order (seed
26120624). Replace both directions of one pair with the donor scores.
Keep the first substitution that makes the graph fail, up to 4,096
examples. The donor scores are real, but the combined logits may
never occur in the decoder.

Check `training.json` for pool sizes, synthetic failure counts, head
parameter count and the number of projected updates. An empty
transition or corruption pool produces `inconclusive.json` and skips
the corresponding fit. Screening at updates 500, 1,500 and 3,000
describes the trajectory. Evaluate the final head regardless of the
screening scores.

## Latent editability

For each of 256 starting draws, find the two most competitive bond
labels among all occupied slot pairs, including absent bonds. Fix that
site and its runner-up as the target. Over eight gradient steps, increase
the runner-up score relative to the original winner. Normalize each
step to 0.005 root-mean-square distance per latent coordinate, with
a floor for small gradients. A graph with fewer than two atoms has no
eligible pair.

Read `edit-probe.json` step by step. `valid_edits` requires a valid
initial graph and a different valid canonical identity at that step.
`valid_target_won` requires a valid product with the requested label
and both slots occupied. A target hit alone does not imply a new
identity. Inspect `edit-probe.jsonl.gz` for sites, scores and identities.
Compare regressions and aromatic yields as well as edits. Each model
chooses its own weakest decision and a transport changes the latent
metric. This probe measures local sensitivity and does not assess
binding affinity or guarantee useful edits for a downstream objective.

## Running the study

Run from the VAE release directory on DTU with the study environment
active. Set `ROOT` to the staged experiment directory containing
`source.tar.gz`, `SHA` to its recorded SHA-256 digest and `BRIDGE` to
the [bridge study](bridge-confirmation.md) directory containing
`control0.submission.json`. The [submitter](submit_validity_lab.py)
checks the archive and its own source, then reuses the V100 scheduler
template and the installed submission helper. Preview all nine jobs
without submitting anything.

```sh
python experiments/vae/submit_validity_lab.py "$ROOT" "$SHA" "$BRIDGE" \
  --arms flow transition protected alternatives corrupt
```

Omitting `--arms` previews only `audit` and `prior`. The submitter
includes prerequisites automatically, uses success dependencies and
reuses matching submission receipts. The comparisons in the table
above determine those dependencies. Each head starts from the frozen
parent with a newly initialized head, even when it waits for another
head job. The flow also refits the Gaussian moments from scratch.

Adding `--submit` schedules the plan. The full plan requests up to
42 V100 hours (6 per audit, scratchpad and transition job, 4 per
remaining job). Check scheduler logs and `*.launch.json` as well as
each arm's final `summary.json`. An inconclusive run can exit cleanly
without producing a final panel.

After the audit and the requested arms finish, run the
[comparison](validity_lab_report.py) with the release and its
`src` directory on the Python path.

```sh
PYTHONPATH=src:. python -m experiments.vae.validity_lab_report "$ROOT"
```

`comparison.json` lists unfinished arms and pairs each completed
challenger with the audit and its immediate prerequisite. It recomputes
validity and aromatic gains and losses from saved fresh outputs. Paired
intervals are the mean per-draw difference ± 1.96 standard errors.
Multiply reported differences and interval bounds by 100 for percentage
points. These intervals are unadjusted for multiple comparisons.

To reuse a head, verify the parent in the summary, load
`head-3000.pt` into `make_head(model.spec, arm)` and append it to
`model.decoder` with `torch.nn.Sequential`. For a prior, create
`PriorTransport(**saved["settings"])`, load `saved["state"]` from
`transport.pt` and use it with the original model. Move all components
to the same device in evaluation mode. Combining a fitted prior with
a trained head would require a separate evaluation.
