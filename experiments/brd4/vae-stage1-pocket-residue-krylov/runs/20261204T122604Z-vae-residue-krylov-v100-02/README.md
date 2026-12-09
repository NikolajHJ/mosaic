# 20261204T122604Z-vae-residue-krylov-v100-02

Scheduler-only replacement for the [original submission](../20261204T122416Z-vae-residue-krylov-v100-01/README.md).
The first optimization submission passed its launcher as a shell argument, so
LSF allocated default memory rather than the directives in the launcher.
All original elements were canceled pending. The replacement explicitly
requests four CPU slots, 4 GiB per slot and one V100. Same 75-minute
limit, configuration, source, arm mapping and scientific output paths.
Submission commands, replies and status are kept in scheduler-retry-02
under the original results directory. No model ran during this correction.

Accepted at 2026-12-04T12:26:33Z. V100 optimization 30583502, CPU Vina 30583503, V100 PAE 30583504.

## Trajectory-only handoff

At 2026-12-04T12:29:36Z, confirmed all elements of Vina array 30583503 and PAE array 30583504 were canceled before starting at the user request. Optimization array 30583502 retains all 15 trajectories. See scheduler-retry-02/trajectory-only-status.txt.

## Completion and viewer handoff

Observed at 2026-12-07T11:37:29Z. All 15 optimization logs reported success, with 101 saved states per run. Reused the saved-trajectory exporter from results/visualizations/20261207-vae-size-backtracking-viewer, enabling fixed-size playback, in interactive allocation 737438.hnode41. The payload and export log are in results/visualizations/20261207-vae-residue-krylov-viewer. Standalone HTML copied to results/vae/html-downloads/brd4-vae-residue-krylov-sweep.html in the local workspace. No experiment was rerun.
