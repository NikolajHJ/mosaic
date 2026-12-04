# 20261203T095637Z-vae-vina-highlights-over-04-01

Apply the user-requested strict >0.40 logged atom-contact cutoff to the ten
best distinct dockable optimized molecules. Plot only qualifying molecules.
Use the same neutral JQ1 control and Gaussian background as the original
highlight attempt. Retain the same ranking and contacts protocol.

Reuse CPU job 30564267 and its selection file in the
[original run](../20261203T095228Z-vae-vina-highlights-01/README.md). Plot job 30564268 was canceled
before running due to the cutoff change. Launch the replacement from the
DTU HPC checkout root with the existing Python 3.12 environment.

```bash
bsub -q gpuv100 -J mosaic-vae-highlight-over-04 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 0:15 -w 'done(30564267)' -o 'results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/plot.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/plot.%J.err' env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLCONFIGDIR='results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/.mpl' PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/releases/20261202T133926Z-vae-vina-contact-01-source/experiments/brd4/vae-prior-vina-contact/scripts:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' .venv/bin/python -u 'results/releases/20261203T095637Z-vae-vina-highlights-over-04-01-source/experiments/brd4/vae-prior-vina-contact/scripts/plot_highlights.py' 'results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/selected.json' 'results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01' 'results/brd4/vae-prior-vina-contact/20261202T133926Z-vae-vina-contact-01' 'results/releases/20261202T133926Z-vae-vina-contact-01-source/experiments/brd4/vae-stage1-pocket-lr-sweep/configs/lr-1.yaml' 'results/releases/20261202T133926Z-vae-vina-contact-01-source/tests/data/brd4_3mxf/3MXF.pdb' 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix'
```

The replacement records the filtered highlight scores, the highest dockable
atom-contact score and the amended PNG in `results/brd4/vae-prior-vina-contact/20261203T095637Z-vae-vina-highlights-over-04-01/`. The selection
digest is recorded after the CPU dependency completes. No experiment ran
during preparation of this replacement.

## Submission

Accepted at 2026-12-03T09:58:21Z. V100 job 30564285 depends on CPU job 30564267.

## Completion and handoff

The replacement started at 11:03:40 and finished at 11:05:34 Copenhagen
time on 3 December 2026. One optimized molecule qualified. Its Vina score
was -5.121 kcal/mol, with atom and residue contact probabilities 0.415229
and 0.217360. Neutral JQ1 scored -8.990 kcal/mol, with probabilities
0.235994 and 0.146946. The three-panel PNG was copied to the local workspace.
