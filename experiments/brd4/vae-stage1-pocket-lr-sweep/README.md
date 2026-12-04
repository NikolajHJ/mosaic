# Stage 1 VAE learning-rate sweep in the BRD4 JQ1 pocket

Does lowering the latent learning rate help retain connected, RDKit-sanitizable
readouts while improving Protenix-Tiny contact probability? The
[rate-60 pilot](../vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md)
improved soft contact and retained a valid connected graph only at initialization
among its 21 discrete readouts.

## Protocol

Run rates 10, 1, and 0.1 for 100 latent-gradient updates each. Every arm
independently draws the same 256-dimensional standard-normal latent with seed
17 and uses the same fixed 25 slots, epoch-45 DBMol decoder, temperature 1.0,
and frozen Protenix-Tiny v0.5.0. The scorer sees the observed 3MXF chain A
sequence and the candidate ligand. The 6 Å heavy-atom neighborhood of
crystallographic JQ1 defines eligible BRD4 pocket residues. The 8 Å contact
objective, model key and raw readout interval are inherited from the pilot.

Compare the soft and raw argmax contact curves and the fraction of recorded
readouts that are both connected and RDKit-sanitizable, including final state.
The three arms share one seed. Compare their saved outputs as a matched
exploratory sweep.

## Files and execution

- [Configs](configs/README.md) set the rate and unique output directory.
- [Array launcher](hpc/run-array.lsf) calls the shared
  [Stage 1 entry point](../../../src/mosaic/small_molecule/generate_molecule.py)
  with the [VAE preset](../../../configs/VAE.yaml).
- [Attempt record](runs/20261126T102010Z-vae-lr-sweep-01/README.md) binds the source archive, asset and
  config identities, exact command and scheduler evidence.

Run from the Mosaic checkout root on DTU HPC. Each array arm requests one
A100 and 30 minutes, with a 12 GB memory request. DTU assigned four CPU cores per GPU. The staged source uses the
existing checkout virtual environment and model cache. Full arm outputs go
under `results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/`, with subdirectories `lr-10`, `lr-1` and `lr-0p1`.
The scheduler logs use the corresponding array index.

## Status

Submitted on 26 November 2026 as array 30389409 in gpua100.
All three arms were pending at submission verification.
See the [run index](runs/README.md) and [experiment ledger](../../../docs/experiment_ledger.md).
