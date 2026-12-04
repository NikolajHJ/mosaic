# 20261127T082759Z-vae-half-retry-v100-02

Prepared for Codex on 27 November 2026. Replaces only the pending LR 1 and
LR 0.1 arms of [array 30393303](../20261126T145756Z-vae-half-retry-01/README.md). LSF rejected a
direct queue switch. This attempt copies the authenticated parent release
and changes the two output paths. The queue is V100 with the existing
15-minute limit. Four CPU cores per GPU are requested directly.
See `results/brd4/vae-stage1-pocket-half-retry/20261127T082759Z-vae-half-retry-v100-02/source.sha256`. No experiment executed during preparation.

From the HPC checkout root:

```bash
release="$PWD/results/releases/20261127T082759Z-vae-half-retry-v100-02-source"
out="$PWD/results/brd4/vae-stage1-pocket-half-retry/20261127T082759Z-vae-half-retry-v100-02"
bsub -q gpuv100 -n 4 -J 'mosaic-brd4-vae-v100[2-3]' -cwd "$release" -oo "$out/lsf.%J.%I.out" -eo "$out/lsf.%J.%I.err" < "$release/experiments/brd4/vae-stage1-pocket-half-retry/hpc/run-array.lsf" > "$out/submission.txt" 2>&1
```

## Submission and handoff

LSF accepted array 30414034 in gpuv100 at 2026-11-27T08:29:09Z.
Elements 2 (LR 1) and 3 (LR 0.1) were PEND at the first check. The original
A100 elements were cancelled and verified EXIT with no execution host.
Element 1 of the original array was outside this replacement request.
Submission, scheduler, and cancellation receipts are in the attempt output.

## V100 completion

Both replacements started at 2026-11-27T08:29:10Z and finished successfully at
2026-11-27T08:32:00Z according to LSF history. Each stage1 manifest records
100 updates, 101 saved states and the single-halving policy.
