# 20261203T100734Z-vae-size-01

First matched comparison. All four policies use 25 initially active atoms,
the same three random latent seeds (17, 29, and 41), LR 1, and 100 updates.
The parent is the BRD4 JQ1-pocket fixed-rate LR 1 arm. The frozen VAE and native
Protenix-Tiny cache are inherited. Contact weighting is atom-only and Hessian
is off. One L40S, four CPU slots and a 40-minute wall limit are requested
for each independent arm. The existing checkout `.venv` provides Python.

| LSF indices | Policy | Settings |
| --- | --- | --- |
| 1-3 | Fixed | 25 atoms throughout |
| 4-6 | Threshold | Absent cutoff 0.50 |
| 7-9 | Add/remove | No penalty |
| 10-12 | Add/remove | 0.001 times squared deviation from 25 |

The index map is `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/arms.txt`. Source and generated configs are sealed
under `results/releases/20261203T100734Z-vae-size-01-source`. Each arm has a distinct Stage 1 output folder.

Submit from the DTU HPC checkout root:

```bash
source_root="$PWD/results/releases/20261203T100734Z-vae-size-01-source"
out="$PWD/results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01"
bsub -cwd "$source_root" -oo "$out/lsf.%J.%I.out" -eo "$out/lsf.%J.%I.err" \
  < "$source_root/experiments/brd4/vae-stage1-variable-size/hpc/run-array.lsf" > "$out/submission.txt" 2>&1
```

Prepared 2026-12-03T10:09:20Z on branch VAE-size-experiments at base `9d3a001ec767164379f99a48720421c1465127e0`.

- Source manifest SHA-256 `0868c3eabc2ccf4a33c4572564e41fab5b6190dcfe5ad6082db9a52d20e9759f`
- Source archive SHA-256 `51cfdfd9f25f7f7fa7be747341f42f39772df17f29972d8a52a8c924ab9301d8`

No experiment executed during preparation.

## Submission

LSF accepted array 30564409 at 2026-12-03T10:09:21Z.

## Handoff

At 2026-12-03T10:11:03Z all 12 arms were PEND. LSF reported the host job slot limit. No start, result or scientific acceptance was observed. See `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/scheduler-handoff.txt`.

## First completion

Fixed-size seed 17 (30564409[1]) started at 2026-12-03T11:57:15Z
and completed successfully at 2026-12-03T12:04:09Z (6 min 54 sec).
Its manifest records 100 updates and 101 saved states. The other
11 elements were pending at this observation.

## Cancellation of pending elements

At the user's request, cancelled elements 2–12 of LSF array 30564409. At 2026-12-03T13:12:58Z, LSF reported all 11 as EXIT without start times. Element 1 had completed successfully earlier. See `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/scheduler-cancellation.txt`.
