# 20261204T115336Z-vae-size-krylov-backtracking-01

First run of the [safeguarded Krylov size study](../../README.md).
The [previous Krylov array](../../../vae-stage1-variable-size/runs/20261203T123138Z-vae-size-krylov-v100-02/README.md)
provides the matched protocol and input template. This attempt uses new seeds
53, 67, and 83 in each of four policies. See `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/arms.txt` for element IDs.

## Preparation

- Prepared at 2026-12-04T11:55:19Z. No experiment executed during preparation.
- Source commit `ce04ebfc16346cfdc359decfce902756bf3d2695`.
- Source release `/zhome/10/4/206201/Bachelor/mosaic/results/releases/20261204T115336Z-vae-size-krylov-backtracking-01-source`, manifest SHA-256 `a7d86d40582092295daabe945bc9cab00878b65ee7fae9ce99ca47fc53ae75f0`.
- Archive `/zhome/10/4/206201/Bachelor/mosaic/results/releases/20261204T115336Z-vae-size-krylov-backtracking-01-source.tar.gz`, SHA-256 `24dda941f38a2efeab33baa13cbd19532557d6b703fbac1559a596cbad147d0e`.
- Input 3MXF SHA-256 `534dcb8ea9fa29956249b5133b22187c3867363b16a6b98dd8219c18c5d3250f`. Frozen VAE archive SHA-256 `7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
- General settings come from `/zhome/10/4/206201/Bachelor/mosaic/results/releases/20261203T123138Z-vae-size-krylov-v100-02-source/configs/vae-size/fixed-seed-17/general.yaml`.
  Effective YAML configs and hashes are included in the release manifest.
- Runtime uses the checkout's existing Python environment and Protenix cache
  via release symlinks. The interpreter receipt is `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/runtime.txt`.
- Requested 12 elements, one V100 per element, four CPU slots, and a 75-minute
  wall limit. Five parent elements hit the 30-minute limit. Backtracking
  can increase the number of scorer evaluations.

## Exact submission command

Run from the DTU HPC checkout. The sealed release is the worker directory.

```bash
bsub -q gpuv100 -W 01:15 -J 'mosaic-vae-size-bt[1-12]' \
  -cwd "/zhome/10/4/206201/Bachelor/mosaic/results/releases/20261204T115336Z-vae-size-krylov-backtracking-01-source" -oo "/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/lsf.%J.%I.out" -eo "/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/lsf.%J.%I.err" \
  < "/zhome/10/4/206201/Bachelor/mosaic/results/releases/20261204T115336Z-vae-size-krylov-backtracking-01-source/experiments/brd4/vae-stage1-variable-size/hpc/run-array.lsf" > "/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/submission.txt" 2>&1
```

## Evidence

Scheduler receipts and per-element outputs live in `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01`. The launcher
was statically checked and the 12 YAML pairs were checked against the parent
inputs. The scientific outcome is pending.

## Submission and handoff

Requested at 2026-12-04T11:56:06Z. LSF accepted array 30583218 on gpuv100, confirmed at 2026-12-04T11:56:27Z. 12 of 12 elements were pending at 2026-12-04T11:56:27Z. No start or terminal outcome was observed. A 75-minute wall-time limit was confirmed for all 12 elements. See `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01/scheduler-first.txt`.

## Observed start and terminal outcome

At 2026-12-07T11:34:59Z, all 12 LSF logs reported successful completion. The first element started at 2026-12-04T12:56:34+01:00. The last result was reported at 2026-12-04T19:52:49+01:00. Each arm contributed 101 saved states. See the per-element logs in `/zhome/10/4/206201/Bachelor/mosaic/results/brd4/vae-stage1-size-backtracking/20261204T115336Z-vae-size-krylov-backtracking-01`.

## Viewer handoff

HPC export job 30631077 created the saved-data payload under `/zhome/10/4/206201/Bachelor/mosaic/results/visualizations/20261207-vae-size-backtracking-viewer`. The workspace HTML is `results/vae/html-downloads/brd4-vae-krylov-backtracking-sweep.html`. It includes atom counts and accepted backtracking step scales. No model experiment ran during the visualization export.
