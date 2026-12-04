# 20261126T145756Z-vae-half-retry-01

- Experiment [BRD4 VAE single half-step retry](../../README.md)
- Actor Codex
- Scope Prepare the 10, 1, and 0.1 arms with a 15-minute wall time per arm.
- Prepared locally on 26 November 2026. Submission, start, and end are pending.

The matched parent is the fixed-rate array 30389409 and its sealed
`results/releases/20261126T102010Z-vae-lr-sweep-01-source` tree.
Its base commit is `9d3a001ec767164379f99a48720421c1465127e0` plus the original
pocket support. The parent manifest SHA-256 is
`351b029909af97072f3804e5756cffd21410dae7dd501b0fdc10819a82af5f40`.
The seed, model, input, and runtime are inherited. The VAE checkpoint SHA-256
is `7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
The new release hashes are written at staging. No scheduler or model evidence
exists for this attempt yet.

## Planned DTU HPC commands

From the checkout root with the authenticated parent release and its existing
`.venv` and cache available:

```bash
experiment=experiments/brd4/vae-stage1-pocket-half-retry
run_id=20261126T145756Z-vae-half-retry-01
bash "$experiment/hpc/prepare-release.sh" "$run_id"
```

Once staged, the submission command for this attempt is:

```bash
experiment=experiments/brd4/vae-stage1-pocket-half-retry
run_id=20261126T145756Z-vae-half-retry-01
release="$PWD/results/releases/$run_id-source"
attempt="$PWD/results/brd4/vae-stage1-pocket-half-retry/$run_id"
bsub -cwd "$release" -oo "$attempt/lsf.%J.%I.out" -eo "$attempt/lsf.%J.%I.err" \
  < "$release/$experiment/hpc/run-array.lsf" > "$attempt/submission.txt" 2>&1
```

Array indices 1, 2, and 3 write `lr-10/stage1/`, `lr-1/stage1/`, and
`lr-0p1/stage1/` under the attempt directory. Collect the scheduler receipt
and each arm's `manifest.json`, `trace.jsonl`, and `trajectory.npz` from there.
The artifact locations are planned. No experiment executed during preparation.

## Staged on DTU HPC

Preparation completed at 2026-11-26T15:02:51Z. The release's modified Python files
parsed, the three arm configs matched the parent except for their output
paths, and the copied VAE preset added only `retry_half_step: true`.
The verified staged manifest is recorded with the source archive in
`results/brd4/vae-stage1-pocket-half-retry/20261126T145756Z-vae-half-retry-01/source.sha256`.

- Archive SHA-256 `5fe40a92253e8404aa26dd07a5792973542da7faca7139324a0b32cd582700ff`
- Manifest SHA-256 `34689bba59b2d2690b534e0d38e06f54cd6d661851a1e4fd9b2ef2e0fb4f0f5d`

Handed off ready to submit. No experiment executed and no array was submitted.

## Submission and handoff

DTU HPC accepted array `30393303` in `gpua100` at 2026-11-26T15:05:55Z
using the submission command above. LSF's submission hook raised the CPU
request to four cores per GPU. The array requests 15 minutes per arm.

| Learning rate | LSF element | First observed status |
| ---: | --- | --- |
| 10 | `30393303[1]` | PEND |
| 1 | `30393303[2]` | PEND |
| 0.1 | `30393303[3]` | PEND |

Submission receipts and the first scheduler snapshot are in `results/brd4/vae-stage1-pocket-half-retry/20261126T145756Z-vae-half-retry-01/`.
Starts and outcomes were unobserved at handoff.

LR 1 and 0.1 were cancelled before dispatch and resubmitted on V100. See the [replacement attempt](../20261127T082759Z-vae-half-retry-v100-02/README.md).

## LR 10 completion

Element 30393303[1] started at 2026-11-27T04:39:35Z and finished successfully
at 2026-11-27T04:45:30Z according to LSF history. Its stage1 manifest records
100 updates, 101 saved states and the single-halving policy.
