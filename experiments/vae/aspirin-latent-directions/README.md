# Aspirin latent directions

How far can the frozen DBMol VAE move from the encoded aspirin graph while
still decoding a connected aromatic molecule? This is a VAE inference
experiment with one source molecule.

Use the encoder posterior mean as the shared center. Draw 10 seeded independent
standard-normal vectors and normalize each to unit L2 length. For each direction
decode the center plus the direction times one of eight distances (0.25, 0.5,
1, 2, 4, 8, 12, and 16). Also decode the center once. All decodes use raw argmax
over the portable runtime's complete atom and bond vocabularies, including
the absent-atom class. Variable occupancy is allowed. The exported runtime
returns atom and bond logits, so the readout uses neutral formal charges.
The model is frozen and the study runs on CPU.

Record RDKit sanitization and connectedness separately, then summarize exact
aspirin identity, aromatic ring retention, and Morgan fingerprint similarity
among connected, sanitizable decodes. Similarity uses radius 2 and 2048 bits.
The grid draws sanitizable samples. Blank sample cells failed sanitization.
The CSV and raw atom and bond classes retain every sample.

- [Aspirin config](configs/aspirin.json)
- [Sampling driver](scripts/sample_latent.py)
- [CPU launcher](hpc/run.lsf)
- [Run record](runs/20261126T102640Z-aspirin-vae-01/README.md)

The [epoch-45 DBMol runtime](../../../models/dbmol-vae/README.md) and
[Mosaic VAE provider](../../../src/mosaic/small_molecule/VAE/provider.py)
are shared inputs. The launch command uses the existing Python environment
and a staged source tree on DTU HPC. Read `samples.csv`, `summary.json`,
`latent_samples.npz` and `molecule-grid.png` under `results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/samples/`.

Completed on 26 November 2026. The center reconstructed aspirin, and every
direction preserved aspirin through L2 distance 2. At distance 4, all ten
decodes were connected and aromatic, and three differed from aspirin. See the [experiment ledger](../../../docs/experiment_ledger.md).

The [interactive viewer run](runs/20261126T104110Z-aspirin-viewer-01/README.md) extends the same ten rays to a 0.25 L2 grid.
Its portable HTML and full probability NPZ are in the recorded results directory.
