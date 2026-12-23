# Protenix-Base rescoring driver

`score_base.py` selects eligible assignments, scores them with the shared
PoseBusters scoring functions, and collects the Base values and contact
details. The experiment README points to the exact run commands.

The optional `plan --target-limit N --batch-size 1` selects N proteins with
both classes, spanning the prepared protein lengths, for one target per job.

`plot_base_scores.py SCORES.tsv OUTPUT.png` reuses the grouped score matrix
renderer with Base contact and PAE columns, Vina and both Boltz scores.
Scatterplots use pairwise available values and the title reports Base coverage.
To incorporate the retry, pass `--additional-scores RETRY.tsv`. Finite
retry Base values replace the same assignment's earlier Base values and the
combined plot inputs are saved beside the PNG.

`benchmark_triangle_chunks.py` compares chunk sizes 16, 32 and 64 on the
previously failing protein against the 80 GB run. It records process GPU
memory once per second, wall time and per-molecule score differences.
