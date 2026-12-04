# 20261203T095228Z-vae-vina-highlights-01

Compare neutral crystallographic JQ1 and the ten highest-atom-contact dockable
optimized molecules with the 1,000 Gaussian VAE samples. Rank the original
relaxed atom-contact trace scores over all 101 states per run, including the
original LR 60 run, fixed-rate and half-step sweeps, and the five residue-weight
arms. Reuse recorded argmax checks and apply the same check to unsaved readouts.
Keep each canonical connected SMILES once, using its best ranked state. Advance
past unsuccessful dockings. The JQ1 stereochemistry comes from the pinned CCD
InChI in the previous release, with its extra protonation removed because
Mosaic's contact graph supports neutral atoms. Both scores use that form.

Use the prior report's Vina 1.2.7 settings, including ETKDGv3, 3MXF A pocket,
seed 17 and exhaustiveness 4. Reuse finite same-protocol Vina results by exact
SMILES where available. Score both 8-angstrom contact means in frozen
Protenix-Tiny under the prior run's model key for seed 17. Score the optimized
molecules on their retained relaxed graphs and JQ1 on its hard 31-heavy-atom
graph. This comparison uses each molecule's native graph size.

Run from the control account's DTU HPC checkout root with the existing
Python 3.12 environment. The controller paths below are checkout-relative.
The working package, model cache and 3MXF inputs come from the sealed
20261202T133926Z-vae-vina-contact-01 release. Source and exact input digests and stage list are in
`results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/source-and-inputs.sha256` and `sources.txt`.

```bash
bsub -q hpc -J mosaic-vae-highlight-dock -n 8 -R 'span[hosts=1] rusage[mem=2GB]' -W 0:20 -o 'results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/dock.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/dock.%J.err' bash 'results/releases/20261203T095228Z-vae-vina-highlights-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_highlights.sh' dock
# Set dock_job to the ID reported by the preceding command.
bsub -q gpuv100 -J mosaic-vae-highlight-plot -n 2 -gpu 'num=1:mode=exclusive_process' -R 'rusage[mem=8GB]' -W 0:15 -w "done($dock_job)" -o 'results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/plot.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/plot.%J.err' bash 'results/releases/20261203T095228Z-vae-vina-highlights-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_highlights.sh' plot
```

The contacts and plotting job depends on successful selection and docking.
It writes highlights.json and the amended PNG in `results/brd4/vae-prior-vina-contact/20261203T095228Z-vae-vina-highlights-01/`.
Preparation used source and archived output inspection. No model or docking
ran during preparation.

## Submission

Accepted at 2026-12-03T09:54:59Z. CPU job 30564267 docks the candidates and JQ1. V100 job 30564268 scores contacts and produces the PNG after successful docking.

## Cutoff change

Plot job 30564268 was canceled pending. The [replacement](../20261203T095637Z-vae-vina-highlights-over-04-01/README.md) reuses the original CPU job and applies the strict atom-contact cutoff.

## Observed start

CPU job 30564267 started at 10:55:01 Copenhagen time on 3 December 2026. Job 30564268 subsequently exited without starting after cancellation.

## Docking outcome

Job 30564267 finished at 11:02:31 Copenhagen time on 3 December 2026.
The ranked evidence is selected.json. The ten retained candidates had
successful Vina scores. One exceeded 0.40 logged atom contact and was
used in the replacement plot.
