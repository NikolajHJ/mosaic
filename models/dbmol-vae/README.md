# DBMol VAE · Epoch 45

**Work in progress.** This checkpoint is part of an experiment on
gradient-guided small-molecule design. The encoder maps a molecular graph
to a 256-dimensional latent distribution. The decoder maps a latent vector
to a relaxed graph of atom, formal-charge, and bond probabilities. The
research question is whether optimizing that vector with a differentiable
scorer can produce valid, useful molecular edits.

## Model

- Trained on MOSES through epoch 45 with a variational reconstruction
  objective and chemistry repair guidance.
- Uses four triangle-refinement rounds and supports up to 50 heavy-atom
  slots, with an absent-atom category.
- Has 2,173,216 encoder and 1,768,644 decoder parameters, for 3,941,860 total.
- Represents 2D connectivity, formal charges, and bond orders. The graph
  schema has no stereochemical labels or 3D coordinates.

## Evaluation

Measured on 10,000 held-out MOSES validation molecules and 10,000
independent standard-normal latent draws. Reconstruction uses the encoder's
posterior mean and argmax decoding. Prior sampling uses the same latent
draws for argmax and one categorical graph sample per vector. Evaluation
was at temperature 1.0 before chemical repair or rejection.

| Metric | Result |
| --- | ---: |
| Valid reconstructions | 9,992/10,000 (99.92%) |
| Exact reconstructions | 9,987/10,000 (99.87%) |
| Valid prior decodes, argmax | 7,541/10,000 (75.41%) |
| Valid prior decodes, categorical | 6,330/10,000 (63.30%) |

Validity requires a connected, sanitizable graph that round-trips through
the representation. It measures graph quality, with binding and
synthesizability left to separate evaluations.

## Open questions

- Does training on MOSES plus ChEMBL improve prior validity and scaffold
  coverage while preserving reconstruction?
- How far can binding-guided updates move from an encoded molecule before
  reaching a distinct valid edit?
- Which temperature schedules yield more valid edits that improve on
  fresh discrete scoring?

## Download and load

Mosaic's [small-molecule runner](../../src/mosaic/small_molecule/README.md#optimize-a-vae-latent)
loads the bundled [portable runtime](epoch45-runtime.pt) when `use_vae: true`.
It includes the trained encoder and decoder. The DBMol training package is
needed only to create an export. From an environment with that package installed:

```bash
python models/dbmol-vae/export.py path/to/checkpoint.pt path/to/new-runtime.pt
```

Set `vae.checkpoint` in the general YAML to select that runtime. A different
architecture can expose the same TorchScript contract: `encode(atoms, charges,
bonds)` takes batched padded integer graph labels and returns a posterior mean;
`decode(z)` returns batched atom logits and symmetric, conditional bond logits.
The archive's `vae.json` records its format, latent width, slot capacity and
ordered vocabularies. The scorer receives the supported elements in Mosaic's
order and the upper-triangle probabilities for each pair. Its fixed neutral
graph representation has no charge or occupancy gradient. See the
[export code](export.py) for shapes and metadata.

## Opt in to the reconstruction decoder

The [motifs-degree runtime](motifs-degree-runtime.pt) exports the
update-650422 encoder and degree-coordinated decoder. For a general
YAML in `configs/`, select it this way:

```yaml
use_vae: true
vae:
  checkpoint: ../models/dbmol-vae/motifs-degree-runtime.pt
  temperature: 1.0
```

The archive uses the same fixed neutral runtime interface. Eager
versus exported logits, argmax labels and latent gradients were
checked on the four pilot starts, nearby perturbations and random
points. Its SHA-256 is
`a9470854c535651406b7b9080941b78f14f29306f602e6d67aa2526f565611c6`.
See the [matched pilot](../../experiments/vae-degree-pilot/README.md)
and [reconstruction study](../../training/vae/experiments/vae/reconstruction-results.md).

[Download `epoch_0045.pt`](epoch_0045.pt). This PyTorch inference export
contains the exact epoch-45 encoder and decoder tensors, model configuration,
and graph schema. Load it with the DBMol Exploratory `latentmol` package.
Training resume requires the original training checkpoint.

```python
from pathlib import Path

from latentmol.evaluation.evaluate import load_model

model, checkpoint = load_model(Path("models/dbmol-vae/epoch_0045.pt"), "cpu")
model.eval()
```

| Artifact | SHA-256 |
| --- | --- |
| Inference export (15,853,952 bytes) | `104e1be32954b98f3ae33dded19cbf6e56326f23a4a89cdd8b9209a324a34da3` |
| Source training checkpoint | `5c4946c15515e70bd01281eea7b74693c18598c4b47f6724fcc9898deb1302be` |
