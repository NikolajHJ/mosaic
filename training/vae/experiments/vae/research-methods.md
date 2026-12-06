# Reproduce the fixed bond refinements

Follow the [group setup](group-setup.md) and run from `training/vae`.
CPU inference uses only the bundled weights. These commands use
identical standard Gaussian inputs.

```sh
python -m experiments.vae.portable infer --head graph --count 8 --seed 42
python -m experiments.vae.portable infer --head competition --count 8 --seed 42
python -m experiments.vae.portable infer --head gated --count 8 --seed 42
python -m experiments.vae.portable infer --head motifs --count 8 --seed 42
```

The [loader](../../src/latentmol/models/confirmed_tail.py) checks the
SHA-256 of each required refinement. All four start from the frozen
control at update 650422 and apply the graph attention head once.
In study outputs, `global` means `graph`. Each schedule defines one
decoder with fixed depth and shared weights. Atom and charge logits
stay unchanged. Only the final graph is hardened and inspected. No
checker, search, retries or selection among outputs enters the forward
pass.

| CLI head | Additional layers after the first graph head |
|---|---|
| `graph` | None |
| `competition` | `AAA` applies the competing-label head three times |
| `gated` | `Bggggg` applies bridge attention once, then five graph updates with a learned strength |
| `motifs` | `AAAMASS` adds parallel aromatic and double-bond preferences after competition, one further competing pass and two shared selective passes |

## How the layers work

The [schedule](../../src/latentmol/models/recycled_bonds.py) applies
uppercase steps in full. At a lowercase step the
[gate](../../src/latentmol/models/recurrent_bond_gate.py) predicts a
single sigmoid weight from soft degrees, path features, atom context
and size. It interpolates between current and proposed bond logits.
The gate recomputes its weight at each step.

* The [path head](../../src/latentmol/models/path_bond_head.py) compares
  connections in a weighted graph and its aromatic subgraph. Effective
  resistance rises when few strong alternate paths exist. With small
  links to a common ground node, edge weight times resistance gives
  the edge's inclusion probability in a weighted random spanning tree
  of the augmented graph. The model consumes this feature without
  constructing a discrete tree.
* [Competition](../../src/latentmol/models/competing_bond_head.py) uses
  the path head's features. All unordered pair–label proposals share
  one softmax with a no-change option. Proposal mass and the score
  gap determine each symmetric logit increment. Several labels may
  move together.
* [Bridge attention](../../src/latentmol/models/bridge_attention.py)
  raises only single-bond logits. It combines path features,
  absent-bond evidence and each endpoint's estimated capacity to
  replace a hydrogen. Pair scores compete with a no-update option.

The tree interpretation follows
[Spielman and Srivastava on effective resistance](https://arxiv.org/pdf/0803.0929).
[Kim et al. on structured attention](https://arxiv.org/abs/1702.00887)
provide a precedent for differentiable features derived from structural
marginals. Neither paper tests these molecular heads.

## Differentiate with respect to the latent

Freeze the model weights and keep autograd enabled. This CPU example
measures how a single-bond score relative to absence changes with the
latent. Argmax and the validity checker lie outside the gradient path.

```python
import torch
from experiments.vae.portable import ASSETS, load_control
from latentmol.models.confirmed_tail import load_refinement

model = load_control(ASSETS / "checkpoint.pt", "cpu")
tail = load_refinement(model.spec, "gated", ASSETS)
z = torch.randn(1, model.config.latent, generator=torch.Generator().manual_seed(42))
z.requires_grad_()
logits = tail(model.decode(z)).symmetric_bond_logits
single = model.spec.bond_names.index("SINGLE")
none = model.spec.bond_names.index("NONE")
margin = logits[0, 0, 1, single] - logits[0, 0, 1, none]
(gradient,) = torch.autograd.grad(margin, z)
assert torch.isfinite(gradient).all()
print(gradient.shape, gradient.norm().item())
```

## Training and diagnostics

The [residual study](research_residual.py) drew 32,768 training points
from the Gaussian through the `graph` parent. Bounded search supplied
775 complete, verified and readable bond targets for failures. These
are training examples. They do not count as successful decoder draws.
Other groups contain valid aromatic, amide and remaining graphs, plus
already exact reconstructions from the real training split.

| Fit | Training signal |
|---|---|
| [Competition](research_compete.py), 2,500 steps | Cross-entropy averaged over edited pair–labels, or no change on preserved examples. Each batch contains six repairs, four other valid graphs, two aromatics, one amide and three real reconstructions. |
| [Bridge](research_bridge.py), 400 steps | Six verified addition-only examples and ten no-update examples per batch. A matched ablation removes the auxiliary hydrogen-presence loss. |
| [Gate](research_gate.py), 2,500 steps | Binary invalidity after one, two or three graph passes, with 32 invalid and 96 valid examples per batch. Oversampling failures makes the gate unsuitable as a calibrated validity estimate. |

[Initial comparisons](research_panel.py), [repeat counts](research_repeat.py)
and [layer schedules](research_sequence.py) use matched inputs.
[Quality](research_quality.py) checks generated round trips and relaxed
gradients. [Ordering](research_order.py) and [inverse fitting](research_inverse.py)
probe what is lost when a generated molecule is re-encoded. Inverse
fitting optimizes against a known target. Keep it separate from direct
reconstruction.

## Optional motif and topology experiments

These layers are outside the three schedules above. The hypothesis
behind [LoopAttention](../../src/latentmol/models/loop_attention.py)
is that edges on one cycle should see similar atom context. For
oriented incidence matrix `D` and diagonal soft edge weights `W`,
compute

```text
C = W − W Dᵀ (D W Dᵀ + 10⁻⁵ I)⁻¹ D W
attention(edge e, atom v) ∝ Σ C[e,f]² over edges f incident to v
```

Squaring removes orientation dependence. The layer pools atom features
to score aromatic labels. `LocalOrderAttention` scores double bonds for
amide completion using both endpoints and their neighbors. Each layer
adds `2 × sigmoid(score − offset) × mass/(mass + 0.001) × gap` to
one label, where `gap` is the leading logit minus that label's logit.
The mass is the total unnormalized loop attention for aromatic labels
or the soft edge weight for double bonds.
For a positive gap and one layer in isolation, a multiplier above one
changes the winner, one makes a tie, and below one preserves the winner.
Raising the offset makes changes less likely.

Only the training teachers inspect candidate graphs.
[Motif targets](research_loops.py) verify whole aromatic loops or
individual amide edits. Separate valid edits can conflict.
[Label targets](research_labels.py) combine verified repairs with
normalized bond labels that preserve canonical identity.
[Topology targets](research_topology.py) test removing one weak single
bond to reduce the combined number of triangles and rings of size
nine or more. Require a readable valid product, no loss of amide
presence or aromatic ring count and no drop in the combined count
of five- and six-membered rings. Uncommon rings can be legitimate.
No teacher runs in the decoder.

The [selective topology layer](../../src/latentmol/models/selective_topology.py)
uses the fitted removal scorer with a more conservative update. It assigns
zero conductance wherever absence wins. Grounded effective resistance gives
continuous evidence for alternate paths. A bridge's evidence is suppressed.
The increment to each NONE logit equals twice its current gap times the
shared attention mass times an alternate-path factor bounded by one. A
strict change of winner therefore requires more than half the total mass.
Apart from numerical ties, at most one existing bond can disappear per
pass. No explicit ring sizes enter this calculation. Its soft features
and clamps are differentiable almost everywhere.

## Alternative sampling distributions

[Posterior moments](research_prior.py) and [translations](research_shift.py)
change the input distribution. [Origin fitting](research_origin.py)
learns a bounded mean `μ` from paired opposite Gaussian perturbations
and decodes `μ + s ε`. The objective trades motif yield against
invalidity, size, ring shape and an optional repeated-scaffold penalty.
Varying scale or penalties can concentrate samples on fewer structures.

[Training anchors](research_anchors.py) use real molecules with 18–27
atoms. Compare draws from their encoded posteriors with
`√(1 − s²) μ_anchor + s ε`. Check how often the output reproduces the
anchor or another catalogue identity. Absence from a catalogue does
not establish structural novelty. Report these sampling experiments
separately from raw standard Gaussian decoder comparisons.

The optional final sampling center is bundled separately. It changes only
the distribution used to start generation. Never add it to an encoded
posterior mean for reconstruction. With the CPU model loaded as above,
draw as follows.

```python
from latentmol.models.confirmed_tail import sampling_center
tail = load_refinement(model.spec, "competition", ASSETS)
eps = torch.randn(8, model.config.latent, generator=torch.Generator().manual_seed(451))
z = sampling_center(ASSETS) + 0.93 * eps
out = tail(model.decode(z))
```

For the primary Gaussian comparison use `z = eps`. Record both the fixed
tail and the input distribution. In the separate unit-scale translation
test the scale is 1.0. Its head comparison uses the same shifted points.

## Run a matched prior panel

In an allocated DTU LSF GPU job, save this as `prior-config.json` in
`training/vae`. A prior-only comparison needs no corpus.

```json
{
  "control": "../../models/vae/coordinated_control/checkpoint.pt",
  "correction": "../../models/vae/coordinated_control/graph-3000.pt"
}
```

Seed 26120691 replays the prior inputs in the
[study registry](research-results.json). Choose an unused seed for
a new panel and a new output path in your own account.

```sh
D=../../models/vae/coordinated_control
SEED=26120691
python -m experiments.vae.research_sequence --config prior-config.json \
  --output "$HOME/vae-prior-$SEED" --count 50000 --seed "$SEED" \
  --compete "$D/compete-2500.pt" --bridge "$D/bridge-400.pt" \
  --gate "$D/risk-2500.pt" --sequences AAA Bggggg --sets prior
```

Read `prior.json` for all pairwise comparisons and `prior.jsonl.gz`
for raw outcomes. Check `inputs.json` and `weights.json` against the
study records. Adding `test` to `--sets` requires `data` and
`data_sha256` for the original balanced corpus. The small bundled
validation file covers only the earlier line-head study. Rebuilding
the training bank also requires the original corpus.

The [confirmation report](research_report.py) expects two separately
locked runs, each with 50,000 prior draws and 50,000 test rows. It
checks paired membership and counts reference disagreements. For
the two candidates, it uses 97.5% Wilson intervals for simultaneous
validity assessment. It tests paired 95% lower bounds against a
relative loss of 5% in each motif yield and an absolute loss of 0.10
percentage points in exact reconstruction. The combined command
above writes its own comparisons and does not create lock files.

### Replay the follow-up on new prior inputs

Run on an allocated GPU. Use the same prior-only config and directory
variable as above. The named candidate is the `motifs` option in
the portable loader. Its controls are the original decoder, graph
attention alone and three competing passes.

```sh
SEED=26120991
python -m experiments.vae.research_refine --config prior-config.json \
  --output "$HOME/vae-prior-$SEED" --count 50000 --seed "$SEED" \
  --compete "$D/compete-2500.pt" --sequences AAA \
  --loop "$D/loop-2500.pt" --amide "$D/amide-2500.pt" \
  --selective "$D/topology-2500.pt" --loop-offset 4 --amide-offset 4.4 \
  --order parallel compete selective selective --controls --audit --sets prior
```

Use the full dataset config to add `test` to `--sets`. This selects
the complement of the 50,000 test rows drawn with seed 26120691 from
the 100,000 added PubChem holdouts. The `legacy` option instead covers
the source test set. The prior audit counts changes of formal charge
or bond category during sanitization. Inspect each change type separately.

[The follow-up audit](research_decision.py) expects the original job
artifacts and plans. It checks code, data, model settings and the actual
sets of saved test indices. [The gallery](research_gallery.py) reads saved
panels and produces a standalone HTML file without another model run.
The first three examples in each category show successes and regressions.
SMILES and failure reasons are available even when a depiction is missing.

```sh
python -m experiments.vae.research_gallery "$STUDY" "$STUDY/gallery.html"
```

The study archive contains the sources used for each job. The registry
lists their hashes and uses `$STUDY` and `$CORPORA` for site-specific
directories. A complete replay of training requires the indicated corpus
and bank. The small inference commands at the top need neither.

Native graph validity and SMILES readability are separate outcomes.
Count aromatic and amide yields over all attempts. Sampling intervals
describe fixed weights, so repeating a panel cannot establish training
reproducibility. Extra passes cost more computation. Finite gradients
alone establish neither useful edits nor physical plausibility.
