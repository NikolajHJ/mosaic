# 20261203T101316Z-vae-size-krylov-01

Matched rank-16 block-Krylov comparison to the
[first-order 12-arm array](../20261203T100734Z-vae-size-01/README.md).
The same seeds 17, 29 and 41 start each of the four sizing policies from
25 atoms. LR 1, 100 updates, BRD4 pocket scoring and all source model inputs
are inherited from the verified parent release. The scientific config change
is `vae_hessian.enabled: true`, `method: block_krylov16`. Its default finite
difference offset is 0.0025 and the L2 step limit is 0.5. Each nonzero latent
update can require 32 additional gradient probes, evaluated serially.

Indices and output names are in `results/brd4/vae-stage1-variable-size/20261203T101316Z-vae-size-krylov-01/arms.txt`. One L40S and four CPU
slots are requested per arm as in the parent, with a three-hour wall limit
to accommodate the probes. The launcher and existing Python 3.12.15
environment are inherited. Source is staged under `results/releases/20261203T101316Z-vae-size-krylov-01-source`.

From the DTU HPC checkout root:

```bash
source_root="$PWD/results/releases/20261203T101316Z-vae-size-krylov-01-source"
out="$PWD/results/brd4/vae-stage1-variable-size/20261203T101316Z-vae-size-krylov-01"
bsub -J 'mosaic-vae-size-krylov[1-12]' -W 03:00 -cwd "$source_root" \
  -oo "$out/lsf.%J.%I.out" -eo "$out/lsf.%J.%I.err" \
  < "$source_root/experiments/brd4/vae-stage1-variable-size/hpc/run-array.lsf" > "$out/submission.txt" 2>&1
```

Prepared 2026-12-03T10:14:12Z on branch VAE-size-experiments.

- Source manifest SHA-256 `87115e761ab5cb67206a646c8a81c932d6928c88e87948ae9a2be548655dd851`
- Source archive SHA-256 `0c1f5a227995129aa6d099b709635112c9e2bd59ff38d908ef378db39fcb740f`

No experiment executed during preparation.

## Submission

LSF accepted array 30564470 at 2026-12-03T10:14:12Z.

## Handoff

At 2026-12-03T10:14:35Z all 12 Krylov arms were pending. LSF confirmed a 180-minute run limit. No start or scientific result was observed. See `results/brd4/vae-stage1-variable-size/20261203T101316Z-vae-size-krylov-01/scheduler-handoff.txt`.

## Scheduling estimate check

At 2026-12-03T12:27:07Z all 12 Krylov elements were pending. LSF exposed neither a reservation-based nor simulation-based start estimate.

## Cancellation

LSF recorded owner cancellation at 2026-12-03T12:32:35Z for element 1. At 2026-12-03T12:34:11Z, all 12 elements were confirmed cancelled before start. The replacement is [array 30568465](../20261203T123138Z-vae-size-krylov-v100-02/README.md). See `results/brd4/vae-stage1-variable-size/20261203T123138Z-vae-size-krylov-v100-02/scheduler-handoff.txt`.
