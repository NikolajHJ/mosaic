# 20261126T102010Z-vae-lr-sweep-01 — matched Stage 1 VAE learning-rate sweep

- Experiment [BRD4 JQ1-pocket learning-rate sweep](../../README.md)
- Actor Codex
- Parent [rate-60 pilot](../../../vae-stage1-pocket/runs/20261126T095015Z-vae-stage1-03/README.md)
- Authorized scope User requested three rates and submission to DTU HPC
- Prepared 2026-11-26T10:22:36+00:00
- Submission, starts, ends and scientific outcomes pending at preparation

| Array index | Rate | Output under this attempt |
| --- | ---: | --- |
| 1 | 10 | `lr-10/stage1/` |
| 2 | 1 | `lr-1/stage1/` |
| 3 | 0.1 | `lr-0p1/stage1/` |

## Source and inputs

Base `9d3a001ec767164379f99a48720421c1465127e0` plus the original Stage
0 and Stage 1 pocket support and the new array configs and launcher.
The staged tree is `results/releases/20261126T102010Z-vae-lr-sweep-01-source`. Source archive
`results/releases/20261126T102010Z-vae-lr-sweep-01-source.tar.gz` SHA-256 `dd60bc3a2a38a116d3c5cf4fadc40ff38e29b0235abe39fcb85ae0e756cf2db0`. The `SOURCE.sha256` in
that archive has SHA-256 `351b029909af97072f3804e5756cffd21410dae7dd501b0fdc10819a82af5f40`.
[Run input digests](source-and-inputs.sha256) include the pilot-matched
model files, shared code, and three config identities.

The same Python 3.12.15, JAX 0.11.2, Torch 2.11.0+cpu, and Protenij
commit `97cf8172f61829681582f06de7052485bc94eae4` are available through the
checkout environment. Config comparisons verified that only the rate and
output path differ from the rate-60 pilot. No checkpoint is used. Each
arm starts from the original random seed.

## Command and evidence

Submit from `/zhome/10/4/206201/Bachelor/mosaic`. Array working directory is
the staged source root. Queue `gpua100` with one exclusive A100, one CPU slot,
12 GB RAM, and 30 minutes per arm.

```bash
attempt="$PWD/results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01"
release="$PWD/results/releases/20261126T102010Z-vae-lr-sweep-01-source"
bsub -cwd "$release" -oo "$attempt/lsf.%J.%I.out" -eo "$attempt/lsf.%J.%I.err" \
  < "$release/experiments/brd4/vae-stage1-pocket-lr-sweep/hpc/run-array.lsf" > "$attempt/submission.txt" 2>&1
```

Receipts and outputs at `results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/`. The run SHA identities and launcher
syntax and resolved input/output paths were verified before submission.

## Submission and handoff

LSF accepted array 30389409 in gpua100 at 2026-11-26T10:23:09Z.
DTU's submission hook applied four CPU cores per GPU. Each arm retains the
12 GB memory request, 30-minute wall time, single exclusive GPU, and
one-thread VAE configuration.

| Rate | LSF element | Observed state |
| ---: | --- | --- |
| 10 | `30389409[1]` | PEND |
| 1 | `30389409[2]` | PEND |
| 0.1 | `30389409[3]` | PEND |

Submission receipt `results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/submission.txt` SHA-256 `b9a13d87113865d65079a1a1321798daa70cade88558051bf546fb90a2879a77`.
The snapshots `results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/scheduler-array.txt`,
`results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/scheduler-elements.txt`, and `results/brd4/vae-stage1-pocket-lr-sweep/20261126T102010Z-vae-lr-sweep-01/scheduler-elements-detail.txt`
capture all three elements and staged working directory. Starts and scientific
outcomes were unobserved at handoff.
