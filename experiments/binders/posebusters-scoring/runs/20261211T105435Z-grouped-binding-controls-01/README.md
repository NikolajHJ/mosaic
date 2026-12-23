# 20261211T105435Z-grouped-binding-controls-01

Score one positive and ten experimentally tested negatives per protein
from the [BindingDB control search](../20261211-bindingdb-controls-03/README.md).
The selected panel has 351 distinct proteins, seven original PoseBusters
proteins and 344 additional targets. It contains 3,861 molecule assignments.
Prefer matching measured constructs and endpoints when choosing negatives.

Use the positive co-crystal to define the shared receptor and pocket.
Retain the prior site's score definitions and inference settings.
Reuse one receptor preparation and one Vina map set across each target.
Keep one Protenix model instance and run Boltz on a batch of up to 11
molecules for that target. Ligand-dependent structure inference runs per
molecule. Original benchmark positives use their archived scores.
Run Protenix on V100 and the existing BF16 Boltz runtime on A100.
The scorer records missing values and preparation failures.

All commands execute from the authorized DTU project checkout.
The selection and two pilot targets have their own job receipts under
`results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01`. The optimized full run uses a spatial index to locate
contacts, resolves missing ligand IDs by matching CCD chemistry, and
streams the collected rows to the TSV and JSONL.
Pilot verification job 30727377 releases full preparation only after
both pilot comparisons contain all seven measures.

```bash
bsub -q hpc -J mosaic-binding-control-selection -n 1 -R 'rusage[mem=4GB]' -W 0:10 -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/select.%J.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/select.%J.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' select --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --controls 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/final' --database 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/bindingdb.zip' --sifts 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/sifts.tsv.gz' --scored 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05'
sel=30727365
bsub -q hpc -J 'mosaic-control-prep-pilot[1-2]' -n 1 -R 'rusage[mem=4GB]' -W 0:45 -w "done($sel)" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/prep.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/prep.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' prepare --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --scored 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05' --original-docking 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01'
prep=30727369
bsub -q gpuv100 -J 'mosaic-control-protenix-pilot[1-2]' -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 1:15 -w "done($prep)" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/protenix.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/protenix.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' protenix --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix'
bsub -q gpua100 -J 'mosaic-control-boltz-pilot[1-2]' -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 0:50 -w "done($prep)" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/boltz.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/boltz.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' boltz --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
bsub -q hpc -J mosaic-binding-control-pilot-check -n 1 -R 'rusage[mem=2GB]' -W 0:05 -w 'done(30727371) && done(30727372)' -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/pilot-check.%J.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/pilot-check.%J.err' env PYTHONPATH='results/releases/20261211T105435Z-grouped-binding-controls-01-source/experiments/binders/posebusters-scoring/scripts' .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-gate-source/experiments/binders/posebusters-scoring/scripts/check_control_pilot.py' 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01'
bsub -q hpc -J 'mosaic-control-prep[3-351]%24' -n 1 -R 'rusage[mem=4GB]' -W 1:15 -w "done(30727377)" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/prep.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/prep.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-full-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' prepare --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --scored 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05' --original-docking 'results/binders/posebusters-scoring/20261203T122113Z-posebusters-known-binders-01'
prep=30727386
bsub -q gpuv100 -J 'mosaic-control-protenix[3-351]%12' -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 1:45 -w "ended($prep[*])" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/protenix.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/protenix.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-full-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' protenix --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --cache 'results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix'
bsub -q gpua100 -J 'mosaic-control-boltz[3-351]%8' -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 1:15 -w "ended($prep[*])" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/boltz.%J.%I.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/boltz.%J.%I.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-full-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' boltz --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01' --boltz-runtime '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
p=30727389
b=30727390
bsub -q hpc -J mosaic-binding-control-collect -n 1 -R 'rusage[mem=4GB]' -W 0:12 -w "numended($p, == 349) && numended($b, == 349)" -o 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/collect.%J.out' -e 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/collect.%J.err' env PYTHONPATH='results/releases/20261202T133926Z-vae-vina-contact-01-source/src:results/brd4/vae-stage1-pocket-residue-sweep/20261202T103840Z-vae-residue-sweep-01/readout-deps:results/releases/20261202T104400Z-vae-residue-readouts-01-source' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -u 'results/releases/20261211T105435Z-grouped-binding-controls-01-full-source/experiments/binders/posebusters-scoring/scripts/score_control_groups.py' collect --output 'results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01'
```

Pilot preparation array 30727369 had started and both targets had
successful Vina scores. GPU pilot arrays 30727371 and 30727372, full
arrays 30727386, 30727389 and 30727390, and collector 30727391
were submitted. No model evaluation ran during preparation.

## Completion and figures

Collector 30727391 completed at 13:56:21 Copenhagen time on 12 December
2026. The table contains 3,861 assignments across 351 proteins. Score
availability ranges from 1,728 Boltz measurements to 3,575 contact
measurements. CPU render job 30794064 completed at 09:44:33 on 16 December.
The two PNGs were copied to the local workspace. Histograms normalize by
class and scatterplots use pairwise available values. No scoring rerun
was needed for the figures.

## Vina display through 0 kcal/mol

CPU render job 30794096 ran from 09:50:25 to 09:50:31 Copenhagen time on
16 December 2026 and completed successfully. Its figures, input hashes,
command and job logs are in `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/vina-to-zero/`. The two PNGs were copied to the
workspace. Seven Vina scores lie above the displayed range. No scoring
experiment was rerun for these figures.

## Within-protein binder ranks — 20261216T091310Z-binder-ranks-01

Prepared on 16 December 2026 in the DTU project checkout for one CPU
render of the grouped collector's saved `scores.tsv`. Each protein with a
scored binder and at least one scored control contributes once per metric.
Ties count as half a win. Vina, Boltz affinity and PAE prefer lower scores.
Artifact and command/hash/job evidence: `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261216T091310Z-binder-ranks-01/`.
No models or scoring experiments ran during preparation.

CPU render job 30794626 was submitted at 10:13:47, started at 10:13:49
and completed at 10:13:51 Copenhagen time on 16 December 2026. All seven
panels rendered, with 159–324 proteins per metric. The PNG was copied to
the workspace and visually checked. No scoring experiment reran.

## Within-protein binder rank histograms — 20261216T091941Z-binder-rank-histograms-01

Prepared a CPU render of the existing grouped scores. The protein ranks use
all available scored controls and ties count as half a win. The histograms
use 11 bins with a uniform reference at 1/11. Artifact, command, input
hashes and job evidence are in `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261216T091941Z-binder-rank-histograms-01/`. No scoring experiment reran.

CPU render job 30794754 was submitted at 10:19:54, started at 10:19:55
and completed at 10:19:57 Copenhagen time on 16 December 2026. All seven
histograms rendered and their bin counts are in the job log. The PNG was
copied to the workspace and visually checked. No scoring experiment reran.

## Within-protein binder score gaps — 20261216T093133Z-binder-score-gaps-01

Prepared a CPU render of the grouped collector's saved scores. Each protein
contributes its binder's signed score gaps to its median and strongest
available control per metric. Positive gaps favor the known binder. Both
panels for each metric use the same bins and axes. The commands, hashes,
job evidence and PNG are in `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261216T093133Z-binder-score-gaps-01/`. No scoring experiment reran.

CPU render job 30795034 was submitted at 10:31:47, started at 10:31:48
and completed at 10:31:53 Copenhagen time on 16 December 2026. The PNG
was copied to the workspace. No scoring experiment reran.

## Within-protein binder ensemble ranks — 20261216T094530Z-binder-ensemble-ranks-01

Prepared a CPU render of the existing grouped scores. The four ensembles
use equal weights or 60% weight on one of Boltz affinity, Boltz binder
probability and Vina and 20% each on the others. All panels use within-protein
midranks of the same ligands with all three scores. Commands, input hashes,
job evidence and the PNG are in `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261216T094530Z-binder-ensemble-ranks-01/`. No scoring experiment reran.

CPU render job 30795227 was submitted at 10:45:43, started at 10:45:45
and completed at 10:45:49 Copenhagen time on 16 December 2026. All panels
use the same 112 proteins and 1,093 controls. The PNG was copied to the
workspace and visually checked. No scoring experiment reran.

## Experimental affinity comparison — 20261223T095945Z-experimental-affinity-01

Prepared a CPU render of the existing grouped scores and exact (=) positive
finite experimental assay values from groups.json. Plot Boltz log10 IC50 in
micromolar against exact IC50, Kd and Ki separately identified. For Vina only
exact Kd values are converted to standard free energy at 298.15 K using
RT ln(Kd / 1 M). Join on UniProt and ligand ID with SMILES identity checks.
Plot, selected values, hashes, command and job logs are in `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261223T095945Z-experimental-affinity-01/`.
No model was rerun for plotting.

CPU render job 31057024 completed at 11:00:07 Copenhagen time. Exact
assay evidence exists for 339 assignments (85 Kd, 182 Ki and 72 IC50).
The Boltz panel has 150 paired measurements (56 Kd and 94 Ki); none of the
exact IC50 rows have finite Boltz affinity. The Vina/Kd panel has 40 paired
measurements. The PNG and selected TSV were copied to the workspace.

## Exact affinity figure binder label — 20261223T100251Z-experimental-binder-label-01

All 339 exact assay rows and every paired plot point are positive binders.
Prepare a render with an explicit known-binder title. Use the same exact
assay selection and source values. Figure evidence: `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/figures/20261223T100251Z-experimental-binder-label-01/`.
No model was rerun for plotting.

CPU render job 31057191 completed at 11:03:15 Copenhagen time and the
labeled PNG was copied to the workspace. All plotted points are binders.
