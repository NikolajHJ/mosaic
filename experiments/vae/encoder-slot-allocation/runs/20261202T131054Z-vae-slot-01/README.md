# 20261202T131054Z-vae-slot-01

Prepared 2 December 2026 by Codex. The study uses only frozen CPU encoder
inference with seed 17 and the previous aromatic-study sealed VAE source
`results/releases/20261126T121135Z-aromatic-vae-01-source`. The epoch-45 checkpoint SHA-256 is
`7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
The attempt copies the scripts and input panel to its source folder and hashes
them alongside the provider and model. No experiment ran during preparation.

From the Mosaic checkout root on DTU HPC:

```bash
output="$PWD/results/vae/encoder-slot-allocation/20261202T131054Z-vae-slot-01"
bsub -cwd "$PWD" -oo "$output/lsf.%J.out" -eo "$output/lsf.%J.err" < "$output/source/run.lsf" > "$output/submission.txt" 2>&1
```

LSF accepted job 30547201 in hpcint at 2026-12-02T13:12:45Z.

Started 2026-12-02T13:12:46Z on n-62-29-7.

Job 30547201 started at 2026-12-02T13:12:46Z and ended DONE at
2026-12-02T13:13:16Z. All ten graphs encoded through all 50 layouts per
graph. Identical repeats matched exactly. All 480 changed layouts differed.
The five designed fixtures produced the expected SANITIZE_PROPERTIES status.
Results and artifact hashes are in `results/vae/encoder-slot-allocation/20261202T131054Z-vae-slot-01`.
