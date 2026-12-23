# BRD4 VAE single half-step retry

Compare the one-retry acceptance policy at learning rates 10, 1, and 0.1
against the fixed-rate Stage 1 VAE sweep, job array 30389409. The parent
source is the sealed `20261126T102010Z-vae-lr-sweep-01-source` release on DTU HPC.

Each run starts from the same standard-normal latent draw with seed 17 and
uses the same 25 selected slots, frozen epoch-45 VAE, BRD4 chain A from 3MXF,
and geometry-off ligand context. The JQ1 pose defines the 6 Å pocket and is
excluded from model input. The objective minimizes the negative Protenix-Tiny
8 Å pocket contact probability. The model key is fixed, including for the
candidate check. Each run takes 100 updates.

For each update, compute one latent gradient and score the full-rate proposal.
When the proposal loss is higher than the current loss, use the same gradient
and the original latent to make a half-rate update. Keep that half step even
if the loss increases. The next update starts at the nominal rate again.
Equal loss keeps the full step. A nonfinite full-step score also triggers the
single retry. The ordinary finite-evaluation checks still apply to accepted
states.

- [VAE preset](configs/README.md) enables the retry and retains the parent
  readout cadence. The release builder derives the three general configs
  from the sealed parent configs.
- [Source patch](scripts/README.md) adds the optional retry and trace fields
  to the staged source, leaving the historical release untouched.
- [HPC launchers](hpc/README.md) build the attempt release and start the three
  arms. LSF requests one A100 and a 15-minute wall-time limit per arm.
- [Run record](runs/20261126T145756Z-vae-half-retry-01/README.md) contains exact commands and paths.

Each arm writes the standard Stage 1 artifacts. In `trace.jsonl`, the
`previous_update` object records the pre-update loss, the full-step trial
loss, the accepted rate, and whether a half step was used. The row's regular
`loss` is the accepted state's loss, including after a half step. A null
trial loss means the full-step score was nonfinite.

Prepared locally on 26 November 2026. No experiment executed or submitted.
See the [experiment ledger](../../../docs/experiment_ledger.md).

DTU HPC staging finished on 26 November 2026. The release is ready to submit.

Submitted as DTU HPC array `30393303` on 26 November 2026. All three arms
were pending at the first scheduler snapshot.
