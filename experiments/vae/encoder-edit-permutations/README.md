# DBMol VAE paired edits across atom orders

Ask whether one local graph edit produces similarly directed latent changes in
different atom orders. Use the five known neutral parent structures from
the [encoder slot-allocation test](../encoder-slot-allocation/README.md).
For each molecule, choose ten distinct random nonidentity permutations of
the compact occupied prefix with NumPy seed 17. Encode the original and the
two RDKit-sanitized edits in every layout. Each edit stays fixed across
the ten permutations. Atom correspondence follows that of the original
graph. The fluorine always goes in the next unused compact slot.

For the bond edit, reduce a ketone C=O where available. Otherwise, reduce
a carboxylic-acid C=O or change the O–CH2–CH2–N segment in doxylamine to
O–CH=CH–N. Use the first match on the canonical 2D reference.
For the addition, replace an implicit aromatic C–H with a C–F bond at the
first eligible atom. These are sanitized graph edits.

Measure the L2 size of each difference vector. Compare the cosine of the
45 layout pairs per edit and the cosines between the two edits for matched
and unmatched layouts. The comparison across edits is descriptive. These
layout pairs share vectors. `measure.py` runs the frozen encoder in one
allocated DTU HPC interactive CPU shell. See the [run record](runs/20261203T133040Z-vae-edit-pairs-01/README.md).

Results are in `results/vae/encoder-edit-permutations/20261203T133040Z-vae-edit-pairs-01`. The NPZ axes for `z` are molecule, layout,
graph variant, and latent coordinate. The delta axes use bond-order and
fluorine edit order. The `layouts` arrays store the original atom at each
slot. The cosine planes contain the two same-edit matrices and the
bond-to-fluorine cross-edit matrix. `comparisons.csv` lists the 50
paired layouts and `summary.json` contains per-molecule statistics.
