# Stage 1 VAE smoke test in the BRD4 JQ1 pocket

Does a single random latent move under the pocket contact objective, and how
do the decoded graph, predicted contacts, and discrete validity change over
100 updates? This extends the [Stage 1 baseline](../stage1-baseline/README.md)
with a frozen VAE and pocket-restricted scoring.

## Protocol

- Use the observed BRD4-BD1 sequence from 3MXF chain A. Select protein residues
  with a heavy atom within 6 Å of crystallographic JQ1 (chain A, residue 1).
  JQ1 coordinates are used only for residue selection. Protenix-Tiny receives
  the protein sequence and the decoded candidate ligand. It uses no MSA or
  crystallographic ligand pose.
- Draw one 256-dimensional latent from N(0, I) with seed 17. Fix the 25 slots
  ranked highest by occupancy at initialization and decode at temperature 1.0
  with the [epoch-45 DBMol runtime](../../../models/dbmol-vae/README.md).
- Maximize the mean across ligand atoms of each atom's best 8 Å contact
  probability to a selected pocket residue. Stage 1 minimizes the negative
  score from frozen Protenix-Tiny v0.5.0 using one fixed model key. Update only
  the latent with gradient descent at learning rate 60 for 100 epochs.
- Record the soft score and graph movement at every state. Score raw argmax
  graphs every five states, including states 0 and 100. Compare endpoint
  scores, latent gradient norms, SMILES, fragment counts, and RDKit validity.
  Contact probability is a model readout for this smoke test.

## Files and dependencies

- [Experiment YAML](configs/general.yaml) sets the target, optimizer and output.
  [configs/VAE.yaml](../../../configs/VAE.yaml) enables the VAE.
- [run.lsf](hpc/run.lsf) uses the [shared Stage 1 runner](../../../src/mosaic/small_molecule/Stage1/pipeline.py)
  and [VAE implementation](../../../src/mosaic/small_molecule/VAE/optimization.py).
- [3MXF.pdb](../../../tests/data/brd4_3mxf/3MXF.pdb) provides the sequence
  and pocket reference. Protenix-Tiny assets are in `cache/protenix`.
- [Run record](runs/20261126T093550Z-vae-stage1-01/README.md) holds the source and input identities
  for this attempt.

## Execution

The completed smoke test used the checkout's `.venv` in a DTU shared A100
allocation via `a100sh`. See the [completed attempt](runs/20261126T095015Z-vae-stage1-03/README.md)
for its command and output. The original batch submission is recorded below.

```bash
attempt=results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01
mkdir -p "$(dirname "$attempt")" &&
  mkdir "$attempt" &&
  bsub -cwd "$PWD" -oo "$attempt/lsf.%J.out" -eo "$attempt/lsf.%J.err" \
    < experiments/brd4/vae-stage1-pocket/hpc/run.lsf > "$attempt/submission.txt"
```

The completed results live in `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/`.
`stage1/` contains the target and model manifest, both YAML snapshots,
the soft trace, raw readouts, graph trajectory and latent checkpoint.
`verified-summary.json` reports the checked outcomes. The model and
scheduler logs and byte manifest are alongside it.

## Status

Completed on 26 November 2026 in [attempt 03](runs/20261126T095015Z-vae-stage1-03/README.md).
The 100 updates increased the soft contact score from 0.151 to 0.315,
peaking at 0.444 at state 26. The initial discrete graph was the only
connected, RDKit-sanitizable readout. The [attempt index](runs/README.md)
and [experiment ledger](../../../docs/experiment_ledger.md) retain the
earlier A10 cancellation and rejected interactive submission.

The [visualization record](runs/20261126T100720Z-vae-stage1-viewer-01/README.md) links the browser library for all 101 states.
