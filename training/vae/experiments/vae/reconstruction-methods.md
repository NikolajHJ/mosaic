# Reconstruction by molecule size

**The primary endpoint is exact reconstruction in one pass.** Encode
the canonical input graph, decode its posterior mean and harden the
final logits by argmax. The frozen parent is the update-650422 VAE
with the [pinned](../../src/latentmol/models/confirmed_tail.py)
`motifs` refinement by default. `--head competition` changes the
reference. Neither path uses a shifted sampling origin.

Exact means that the native checker returns the input canonical
non-isomeric SMILES. Atom-slot permutations can preserve identity.
Stereochemistry is outside this metric. A valid reconstruction may
be a different molecule. Count both outcomes over **all inputs**,
including failures. Compare exact gains and losses on identical
rows, overall and by **target** heavy-atom count. For generation,
compare native validity, readability and motif yields on matched
standard Gaussian inputs. Prior draws have no reconstruction target.

## Data and selection

The [cohort exporter](reconstruction_cohorts.py) samples by input
size before evaluating predictions. It uses the balanced training
view and the original source validation and test splits. The added
PubChem holdouts contain fewer large molecules.

| Split | Seed | 11–20 atoms | 21–30 | 31–40 | 41–50 |
|---|---:|---:|---:|---:|---:|
| Train | 26120711 | 4,096 | 4,096 | 8,192 | 8,192 |
| Validation | 26120712 | 1,024 | 1,024 | 1,024 | 1,024 |
| Test | 26120713 | 1,600 | 4,000 | 4,000 | 1,600 |

Exclude the 20,000 legacy test indices from the previous study and reject repeated canonical
identities within or across the selected splits. Exported rows retain
the index, size and SMILES. Runners may subsample each bin. Report
actual denominators because pooled rates reflect the sampled size mix.
The 384-row exploratory panel and cohort JSON files are in the
external study archive. The checkout's small line-head validation
bundle cannot replace them.

## Diagnostics and candidate models

* [Diagnostics](reconstruction_study.py) align target slots to count
  errors, then substitute known atoms, charges, connectivity or bond
  orders. They also test posterior draws and optimize a latent against
  the known target. These reveal possible causes of failure. An oracle
  substitution or the best of several attempts cannot count toward
  one-pass accuracy.
* [Known-input refinement](reconstruction_refine_known.py) optimizes
  within a radius of the encoded mean. It keeps the first checked exact
  hit or the lowest-cost checked latent. This is a slower way to
  initialize a latent for a supplied graph.
* [Adapter fitting](reconstruction_fit.py) compares reconstruction
  loss with added penalties for extra, missing and mistyped bonds.
  A mean adapter changes only encoding. A bond adapter also affects
  generation. [Teacher fitting](reconstruction_teacher.py) compares
  direct mean training with learning from successful latent searches
  on training rows. The fitted student needs no search at inference.
* [Presence fitting](reconstruction_presence.py) learns a symmetric
  adjustment to the absent-bond logit from decoder pair states and
  soft graph features. Gaussian examples penalize changes to prior
  decisions. Bonded categories retain their relative ranking.
  The optional path context summarizes the strongest two-edge
  path and the three-edge paths after removing immediate
  backtracks through the edge being scored.
* [Thresholds](reconstruction_thresholds.py) sweep a constant
  absent-bond shift. Given correct nodes and bonded types, the aligned
  target is recovered when the shift is at least the largest presence
  margin on an unwanted pair and below the smallest margin on a
  wanted pair. Presence margin is the best bonded logit minus the
  absent logit. This target-dependent interval is diagnostic.
* [Size calibration](reconstruction_size_gate.py) instead adds
  `shift × sigmoid((expected_size − midpoint) / width)` to each
  absent-bond logit. Expected size sums the decoder's occupancy
  probabilities. The layer needs no true size or target graph.
* [Degree coordination](reconstruction_degree.py) predicts a correction
  to each occupied atom's degree from hidden atom states. A few continuous,
  symmetric updates coordinate incident bond scores toward those degrees.
  The size transition scales the learned correction.
* [Edge audit](reconstruction_edge_audit.py) measures remaining wrong
  edges within the alignment used for the diagnostic. It distinguishes
  errors in degree from connections between the wrong atoms.
* [Transfer](reconstruction_transfer.py) evaluates the added PubChem
  test split and shuffles input slots before the normal encoding path.
  It also checks whether generated graphs survive a decode, encode and
  decode round trip. That check uses only graphs whose original labels
  can be losslessly canonicalized.
* [Size-conditioned sampling](reconstruction_size_prior.py) compares
  ordinary Gaussian draws with distributions fitted to training
  encodings and perturbations of those same encodings. It records
  size, validity, motifs and unique graphs outside the sampled
  training cohort.

## Reproduce a run

After [setup](group-setup.md), run from `training/vae`. This local
CPU check uses one illustrative input and disables latent search.

```sh
echo '{"rows":[{"index":0,"atoms":12,"smiles":"CCCCCCCCCCCC"}]}' > example-panel.json
python -m experiments.vae.reconstruction_study diagnose --device cpu \
  --panel example-panel.json --output example-run --steps 0 --posterior 0
```

The pinned research checkpoint includes the original motif tail and
the optional degree correction. Each command draws from the standard
Gaussian and performs one hard decode per latent.

```sh
python -m experiments.vae.portable infer --head motifs --count 8 --seed 42
python -m experiments.vae.portable infer --head motifs-degree --count 8 --seed 42
```

For code integrations, `load_degree_decoder(model, ASSETS, device)` returns
the frozen differentiable decoder. Load the base with `load_control` first.
The loader checks the weight digest and fixed calibration. The extra layer
acts on the relaxed logits before argmax. Use a standard Gaussian for
generation and the encoder mean for one-pass reconstruction.

For a validation screen in an allocated LSF GPU job, set `COHORTS`
to the directory with `train.json`, `val.json` and `test.json`.
This example tests one illustrative calibration.

```sh
python -m experiments.vae.reconstruction_size_gate \
  --assets ../../models/vae/coordinated_control --cohorts "$COHORTS" \
  --output size-screen --settings 1.2 31 0.8 --sets val prior
```

To replay a specific run, use its `inputs.json` arguments, hashes and
software versions with a fresh output path. Select on validation,
freeze the candidate and reserve test for confirmation. Size-gate
test runs require a matching `--plan`. Adapter test runs require saved
weights via `--resume`. The [registry](reconstruction_registry.py)
checks archived hashes and recounts panel outcomes from compressed
row records. Paired intervals describe the sampled rows at fixed
weights and exclude training-seed variation.

The original degree fits seeded batch sampling but did not seed
the initial layer weights. Use the archived degree weights to
replay those results. New runs seed both initialization and batch
sampling.
