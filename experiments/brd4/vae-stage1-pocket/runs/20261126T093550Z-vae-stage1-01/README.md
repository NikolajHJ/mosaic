# 20261126T093550Z-vae-stage1-01 — first Stage 1 VAE smoke test

- Experiment [BRD4 JQ1-pocket VAE smoke test](../../README.md)
- Actor Codex
- Scope Preparation only, with launch pending user authorization
- Prepared 2026-11-26T09:39:49+00:00
- Submission, start, end and scheduler job ID are pending
- Scientific and runtime outcome pending. No experiment executed.

## Identity

The DTU HPC checkout is on VAE-size-experiments at
`9d3a001ec767164379f99a48720421c1465127e0` with working-tree updates for
the shared pocket selector, token mapping, Stage 1 objective and experiment files.
[SHA-256 identities](source-and-inputs.sha256) bind the prepared config and
changed working sources, the shared CLI and VAE code, the 3MXF fixture and model
artifacts. The digest manifest SHA-256 is `aaa08f49c13aa1b77b80929d8ad173267bf2f322ddfee1af8729e43e77f78481`.
The runnable changes were archived as an overlay on the base commit in
`results/releases/20261126T093550Z-vae-stage1-01-source-overlay.tar.gz` (SHA-256 `59a9f8d81810c252e3abf087cf19954c1c8a988d2ca5dd6da4fa531a859ac540`).
Each archived member was compared to the prepared working-tree bytes.

The existing `.venv` uses Python 3.12.15, JAX 0.11.2 with CUDA 12 packages,
CPU Torch 2.11.0 and Protenij commit
`97cf8172f61829681582f06de7052485bc94eae4`. The planned allocation is one
exclusive A100, four CPU slots at 8 GB per slot, and one hour.
The latent start is one standard-normal draw with seed 17 and no parent checkpoint.

## Planned command and evidence

Working directory `/zhome/10/4/206201/Bachelor/mosaic` on DTU HPC.

```bash
attempt=results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01
mkdir -p "$(dirname "$attempt")" &&
  mkdir "$attempt" &&
  bsub -cwd "$PWD" -oo "$attempt/lsf.%J.out" -eo "$attempt/lsf.%J.err" \
    < experiments/brd4/vae-stage1-pocket/hpc/run.lsf > "$attempt/submission.txt"
```

Planned artifacts, relative to the checkout root:

- `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/submission.txt`
- `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/lsf.%J.out` and `lsf.%J.err`
- `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/stage1/` for the trace, scores, graphs, checkpoint and manifest

No scheduler action or GPU preflight was performed during preparation.

## Preparation checks

The Python syntax, launcher syntax, file layout, VAE metadata/YAML dispatch
and prepared asset digests passed. A stubbed Stage 1 check verified the pocket
token mapping sent to the objective and exercised the default whole-domain
scope. The staged Protenix-Tiny assets and installed Protenij files matched the
runner's source and asset pins. The real model forward, VAE decode and optimizer
remain unverified at runtime.

## Live queue selection

The user authorized launch. The observed gpua10 batch host n-62-18-5 was dispatchable with both A10s idle. The gpua40 host was full. Eligible interactive GPUs were occupied. Selected gpua10 and retained the launcher resource request. See `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/queue-selection.txt`.

## Submission

The submission command began at 2026-11-26T09:45:09Z. LSF accepted job 30389047 in
gpua10, observed at 2026-11-26T09:45:09Z. See `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/submission.txt`.
The actual command used the checkout root and `attempt=results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01`.

```bash
bsub -q gpua10 -cwd "$PWD" -oo "$attempt/lsf.%J.out" -eo "$attempt/lsf.%J.err" < experiments/brd4/vae-stage1-pocket/hpc/run.lsf > "$attempt/submission.txt" 2>&1
```

## Terminal status

The scheduler reported that an active advance reservation blocked A10 dispatch. The host's initial status had not revealed that reservation. LSF rejected bswitch gpua100 30389047, recorded in `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/queue-switch.txt`. The pending job was cancelled and confirmed EXIT / TERM_OWNER at 2026-11-26T09:47:59Z in `results/brd4/vae-stage1-pocket/20261126T093550Z-vae-stage1-01/scheduler-cancelled.txt`. No experiment executed. The separate [replacement attempt](../20261126T094900Z-vae-stage1-02/README.md) uses the same protocol.
