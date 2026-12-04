# Scoring driver

`score_panel.py` prepares the benchmark inputs, computes Vina and Protenix
scores, calls the pinned official Boltz CLI, and collects the pair records.
The Protenix stage is a separate process within the allocation to release
GPU memory before Boltz starts. Preparation uses four CPU workers.
