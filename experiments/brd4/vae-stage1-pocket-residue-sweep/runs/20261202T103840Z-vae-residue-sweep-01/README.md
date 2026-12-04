# 20261202T103840Z-vae-residue-sweep-01

Prepared for Codex on 2 December 2026. Parent protocol is the fixed-size LR 1
VAE run from array 30389409, with the current residue-aware loss.
The [experiment](../../README.md) records the protocol. Array elements 1 to 5
map to 0, 25, 50, 75, and 100 percent. Each requests a V100, four CPU cores,
and 15 minutes. Runtime is the checkout's existing Python 3.12.15 environment.
The sealed source and archive identities are stored in `results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/source.sha256`.
No experiment executed during preparation.

From the HPC checkout root:

```bash
release="$PWD/results/releases/20261202T103840Z-vae-residue-sweep-01-source"
out="$PWD/results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01"
bsub -cwd "$release" -oo "$out/lsf.%J.%I.out" -eo "$out/lsf.%J.%I.err" < "$release/experiments/brd4/vae-stage1-pocket-residue-sweep/hpc/run-array.lsf" > "$out/submission.txt" 2>&1
```

Per-arm output goes to `residue-P/stage1/` in that attempt directory.
The optimization records all raw graph states. Vina, PAE and interface
confidence require separate readout work.

## Submission

LSF accepted job 30542162 at 2026-12-02T10:40:37Z. The distinct downstream scoring jobs are pending setup.

## Readout handoff

The scheduler recorded 0 and 25 percent as DONE with 101 saved states each.
The 50 and 75 percent arms were running at the last check; 100 was pending.
See the [readout attempt](../20261202T104400Z-vae-residue-readouts-01/README.md) for dependent jobs.
