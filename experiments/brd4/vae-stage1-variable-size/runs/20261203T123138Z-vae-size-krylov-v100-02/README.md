# 20261203T123138Z-vae-size-krylov-v100-02

Replacement for the [original Krylov array](../20261203T101316Z-vae-size-krylov-01/README.md)
at the user's request. The input configs, code, initial atom counts, seeds,
sizing policies and 100-update rank-16 Krylov budget are inherited from the
verified parent release. The new scheduler request is one V100 and a
30-minute per-arm wall limit. Each arm writes to a fresh output directory.

From the DTU HPC checkout root:

```bash
source_root="$PWD/results/releases/20261203T123138Z-vae-size-krylov-v100-02-source"
out="$PWD/results/brd4/vae-stage1-variable-size/20261203T123138Z-vae-size-krylov-v100-02"
bsub -q gpuv100 -W 00:30 -J 'mosaic-vae-size-krylov-v100[1-12]' \
  -cwd "$source_root" -oo "$out/lsf.%J.%I.out" -eo "$out/lsf.%J.%I.err" \
  < "$source_root/experiments/brd4/vae-stage1-variable-size/hpc/run-array.lsf" > "$out/submission.txt" 2>&1
```

Prepared 2026-12-03T12:32:33Z.

- Source manifest SHA-256 `684956cff81396a4b147940fa4d07e27f71472f32a2cdc31e2ab5414de2868ce`
- Source archive SHA-256 `699cb8b91ea5e55ed81d06e10c9360510397dcf6dc0f931eeda4cd9aee9a3820`

No experiment executed during preparation.

## Submission

LSF accepted array 30568465 into gpuv100 at 2026-12-03T12:32:33Z. The replacement covers all twelve arms.

## Handoff

At 2026-12-03T12:34:11Z, LSF reported 12 of 12 elements pending on gpuv100 and confirmed a 30-minute wall-time limit for all 12. No start was observed. All 12 elements of the original gpul40s array were cancelled before start. See `results/brd4/vae-stage1-variable-size/20261203T123138Z-vae-size-krylov-v100-02/scheduler-handoff.txt`.

## First observed start

LSF reported that 30568465[1] started on gpuv100 at Dec 3 13:50:38 2026 (DTU local time). Observed at 2026-12-03T13:12:58Z. See `results/brd4/vae-stage1-variable-size/20261203T100734Z-vae-size-01/scheduler-cancellation.txt`.

## Outcome and HTML handoff

Observed at 2026-12-04T08:41:49Z. LSF logs confirm successful completion of elements
1–6 and 10. Elements 7–9, 11 and 12 reached the 30-minute wall-time limit.
The HTML includes all 12 runs and the recorded heavy-atom counts. The five
partial runs contribute their trace, saved argmax readouts and checkpoint
probabilities. The seven completed runs contribute all 101 states.

HPC viewer payload and export receipts are under
results/visualizations/20261204-vae-size-krylov-viewer/. Export attempts
30581037 and 30581043 failed before serialization. Export 30581045
produced the payload. The standalone workspace HTML is
results/vae/html-downloads/brd4-vae-krylov-size-sweep.html.
No model experiment ran during the visualization export.
