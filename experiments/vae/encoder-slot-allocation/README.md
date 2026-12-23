# DBMol VAE encoder slot allocation

Test the posterior mean from the frozen epoch-45 encoder for five named
parent compounds and five intentionally valence-invalid connected graph fixtures
with 15–25 heavy atoms. The fixtures are graph inputs with supported labels.
RDKit is used to report the expected sanitization status. The raw integer
encoder entry point is used to keep canonicalization from erasing the slot change.

For each graph, compare a compact reference against one identical repeat and
16 seeded layouts each for compact atom-order shuffling, noncontiguous occupied
slots with original order, and both changes together. Atom labels, neutral
charge labels, and symmetric bond labels move together. Compare exact equality,
L2 and maximum coordinate differences. See the [run record](runs/20261202T131054Z-vae-slot-01/README.md)
for execution and evidence.

`molecules.json` contains the inputs, `encode_slots.py` runs the analysis, and
`run.lsf` runs the encoder on DTU HPC CPU. The output contains
`summary.json`, `comparisons.csv`, and `posterior_means.npz` in CSV row order.
