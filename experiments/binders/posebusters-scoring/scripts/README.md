# Scoring driver

`score_panel.py` prepares the benchmark inputs, computes Vina and Protenix
scores, calls the pinned official Boltz CLI, and collects the pair records.
The Protenix stage is a separate process within the allocation to release
GPU memory before Boltz starts. Preparation uses four CPU workers.

`find_binding_controls.py` matches the scored pocket chains to SIFTS and
selects experimentally reported affinity controls from a BindingDB release.

`score_control_groups.py` scores the binder and negatives of each selected
target with shared pocket and receptor preparation. `check_control_pilot.py`
validates the two pilot comparisons before dispatching production scoring.

`plot_grouped_scores.py` draws class-normalized score histograms and
the pairwise matrix from the grouped collector's saved results.
Its optional `--vina-max` argument sets the top of the visible Vina range.

`plot_binder_ranks.py SCORES.tsv OUTPUT.png` plots the within-protein rank of
each known binder against its scored negative controls. Each control counts
as one win if the binder scores better and half a win when their scores tie.
The histograms use 11 bins centered from 0% to 100%. The uniform reference
is one eleventh per bin. It is the expected rank distribution with 10
scored controls when scores are exchangeable and there are no ties.

`plot_binder_gaps.py SCORES.tsv OUTPUT.png` plots signed score differences
to the median and strongest available negative control for each protein and
metric. Positive gaps favor the known binder. For Vina, Boltz affinity and
PAE the strongest control has the lowest raw score. Each pair of histograms
uses the same bins and plot scales.

`plot_binder_ensemble_ranks.py SCORES.tsv OUTPUT.png` compares four weighted
ensembles over Boltz affinity, Boltz binder probability and Vina. It combines
within-protein midranks using equal weights or 60% weight on one metric and
20% on each other metric. All four use the same ligands with scores for all
three metrics, and the same bins and reference line as the rank histograms.

`plot_experimental_affinity.py SCORES.tsv GROUPS.json OUTPUT_DIR` compares finite Boltz affinities with exact BindingDB endpoints and Vina with standard binding free energy derived from exact Kd at 298.15 K.
