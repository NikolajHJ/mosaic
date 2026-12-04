# 20261126T094900Z-vae-stage1-02 — Stage 1 VAE smoke test on A100

- Experiment [BRD4 JQ1-pocket VAE smoke test](../../README.md)
- Actor Codex
- Authorization User requested launch on the least-waiting HPC GPU
- Prepared 2026-11-26T09:49:00+00:00
- Parent attempt [20261126T093550Z-vae-stage1-01](../20261126T093550Z-vae-stage1-01/README.md) was cancelled while pending before executing
- Planned LSF queue gpua100i, one shared A100, four CPU slots, 8 GB per slot, one hour
- Submission, start and outcome are pending at preparation

The A10 host is covered by an advance reservation and LSF refused the queue
switch. The shared A100 queue reported zero pending slots and had spare CPU
slots and GPU memory. JAX eager GPU memory preallocation is disabled for
this shared allocation. The numerical configuration is identical to
attempt 01 and includes the same fixed seed and 100 updates. The attempt
YAML differs only in the output path.

## Source and inputs

HPC source base `9d3a001ec767164379f99a48720421c1465127e0`. The uncommitted
runnable changes are in `results/releases/20261126T094900Z-vae-stage1-02-source-overlay.tar.gz` with SHA-256 `bfab77dd0b47fef112dd592d85c6751b8c91f3428f943a0758751d9d7316d9c3`.
[Source and input digests](source-and-inputs.sha256) bind the config,
launcher, models and pocket fixture. Manifest SHA-256 `4aa48a1e2ab6851e2a1f31bcef1d0e5fcf61f87fcdb1732d4c7acb6bedb1867f`.
The [parent run record](../20261126T093550Z-vae-stage1-01/README.md) records the verified
Python 3.12.15, JAX 0.11.2, Torch 2.11.0+cpu and pinned Protenij installation.

## Planned command

Working directory `/zhome/10/4/206201/Bachelor/mosaic`.

```bash
nohup bsub -I -q gpua100i -J mosaic-vae-stage1-pocket-02 -W 01:00 -n 4 \
  -R 'span[hosts=1] rusage[mem=8GB]' -gpu 'num=1:mode=shared' -cwd "$PWD" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false bash experiments/brd4/vae-stage1-pocket/hpc/run.lsf experiments/brd4/vae-stage1-pocket/configs/general-02.yaml \
  </dev/null > "results/brd4/vae-stage1-pocket/20261126T094900Z-vae-stage1-02/interactive.log" 2>&1 &
```

The scheduler and model console output go to
`results/brd4/vae-stage1-pocket/20261126T094900Z-vae-stage1-02/interactive.log`. Stage 1 artifacts go to `results/brd4/vae-stage1-pocket/20261126T094900Z-vae-stage1-02/stage1/`.

## Terminal status

At 09:49 UTC LSF rejected the interactive wall-time option in esub. No job ID or model execution. See `results/brd4/vae-stage1-pocket/20261126T094900Z-vae-stage1-02/interactive.log`. The [next attempt](../20261126T095015Z-vae-stage1-03/README.md) uses DTU's supported a100sh command.
