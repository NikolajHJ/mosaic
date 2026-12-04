# 20261126T100720Z-vae-stage1-viewer-01 — visualize the saved Stage 1 VAE run

- Parent [completed Stage 1 run](../20261126T095015Z-vae-stage1-03/README.md)
- Actor Codex
- Scope Saved-artifact rendering and viewer tests on a DTU CPU slot
- Prepared 2026-11-26T10:07:48+00:00
- Submission, start and completion pending at preparation
- No new model execution or optimization is part of this attempt

The original run evidence manifest has SHA-256
`d9f3d6a900dff1819c111a015ec959af6e1dd7bc597a6e8faa4d677019d4a7a9`.
The base commit is `9d3a001ec767164379f99a48720421c1465127e0` with
working-tree viewer changes identified in [viewer sources](viewer-source.sha256).
The viewer keeps all saved states and leaves absent RDKit checks and hard
contact scores unavailable. Its molecule drawings use RDKit 2D coordinates.

## Planned command

Working directory `/zhome/10/4/206201/Bachelor/mosaic` and Python 3.12.15.

```bash
bsub -q hpcint -J mosaic-vae-stage1-viewer-01 -n 1 -R 'rusage[mem=2GB]' -cwd "$PWD" \
  -oo "results/visualizations/20261126T100720Z-vae-stage1-viewer-01/lsf.%J.out" -eo "results/visualizations/20261126T100720Z-vae-stage1-viewer-01/lsf.%J.err" <<'LSF'
#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
timeout 5m .venv/bin/python -m unittest discover -s visualizations/tests -v
timeout 5m .venv/bin/python visualizations/scripts/build.py results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/stage1 --output results/visualizations/20261126T100720Z-vae-stage1-viewer-01/library
cp visualizations/scripts/serve.py results/visualizations/20261126T100720Z-vae-stage1-viewer-01/library/serve.py
LSF
```

The generated library and build logs go to `results/visualizations/20261126T100720Z-vae-stage1-viewer-01/`.

## Submission, start and outcome

LSF job 30389290 in hpcint was submitted at 10:07:56 UTC. It started
at 10:07:58 UTC on n-62-29-6 and completed at 10:08:04 UTC with DONE.
The actual invocation added `> results/visualizations/20261126T100720Z-vae-stage1-viewer-01/submission.txt 2>&1`
before the heredoc. Scheduler receipt `results/visualizations/20261126T100720Z-vae-stage1-viewer-01/scheduler-first.txt`.

All 14 visualization tests passed. The library exports every one of the
101 trace states. Verified the full soft-contact trace and 21 saved raw
contact scores and sanitization marks against the original data. Missing
readouts remain unavailable. No experiment executed.

`results/visualizations/20261126T100720Z-vae-stage1-viewer-01/evidence.sha256` has SHA-256 `b5766d616935dc44c8df3edf26a8c30e203958cd0826883880aff92fee55ef2a`.

## Viewer handoff

The 12 exported files and evidence manifest matched the workspace copy.
The local viewer served the full library. Browser QA confirmed that the
slider shows the starting graph at epoch 0, keeps RDKit status unknown at
epoch 51, and shows the recorded rejection and graph at epoch 100.
The contact plot displayed the soft curve and saved raw argmax series.

To start the copied library again, run from its library directory:

```text
python serve.py . --port 0 --open
```
