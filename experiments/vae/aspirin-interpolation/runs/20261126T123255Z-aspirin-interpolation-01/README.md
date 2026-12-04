# 20261126T123255Z-aspirin-interpolation-01

Prepared on 2026-11-26 UTC. No experiment ran during preparation.
Inputs are the five saved posterior means and the verified aromatic VAE release
`results/releases/20261126T121135Z-aromatic-vae-01-source`. Runtime uses the checkout's existing Python environment.
Input and source digests are recorded in `results/vae/aspirin-interpolation/20261126T123255Z-aspirin-interpolation-01/inputs.sha256`.

From the DTU HPC checkout root:

```bash
output="$PWD/results/vae/aspirin-interpolation/20261126T123255Z-aspirin-interpolation-01"
bsub -cwd "$PWD" -oo "$output/lsf.%J.out" -eo "$output/lsf.%J.err" \
  < "results/releases/20261126T123255Z-aspirin-interpolation-01-source/run.lsf" > "$output/submission.txt" 2>&1
```

The job writes `index.html` and four per-path NPZ files to that output directory.

## Submission

LSF accepted job 30390836 at 2026-11-26T12:35:30Z. Run outcome pending at handoff.
