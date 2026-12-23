# ChEMBL35 paired binder scoring with fixed-shape Protenix-Base

Score the 146 proteins retained by the [0.8 Tanimoto, 10 µM threshold sweep](../chembl35-controls/runs/20261223T111914Z-chembl35-threshold-sweep-01/README.md).
For each target retain the strong (all reported pChEMBL ≥ 6) and weak
(all reported pChEMBL ≤ 5) pair that seeded the original diversity
selection. Preserve the measured endpoints and novelty scores.

Use the supplement's representative PDB and chain. Identify contacting
crystallographic ligands with at least eight heavy atoms; select by highest
fingerprint similarity to the strong binder, then number of chain contacts.
The reference ligand's coordinates define the 8 Å pocket and Vina box for
both molecules. Score the accession-mapped observed chain and exclude the
reference ligand from the receptor. Missing structural inputs or no eligible
reference pocket are explicitly recorded. The selected strong ligand need
not itself have a crystal structure in the supplement.

Use cached ColabFold unpaired protein alignments (128 unique sequences at
most) for both neural models. Partition prepared targets in length order
across five workers in the revised attempt. Each Protenix worker loads Base once, pads all its native
atom and token features to the maxima for that worker with native masks,
and uses fixed MSA depth, repeating available homolog rows evenly if needed.
Keep the profile from the actual alignment. Chunk triangle attention by 32.
Use a single combined JIT for both contacts and PAE, with one traced shape
per worker enforced by Equinox. Gather real atom and residue scores outside
JIT. Use the same one-cycle contact trunk and 20-step PAE sampling protocol
as the prior Base experiment. Padded diffusion uses fixed-shape random draws.
Vina shares the receptor and grids within each target. Boltz batches each
worker's 2×N ligands in one resident CLI call using the prior affinity protocol.

[Driver scripts](scripts/README.md) own the preparation, inference, and
submission. See the [run record](runs/20261223T175308Z-chembl35-padded-scoring-01/README.md)
for the exact commands, execution location and evidence. This new scoring
protocol is separate from previous query-only scoring results.

The [five-split revision](runs/20261223T180134Z-chembl35-padded-scoring-02/README.md)
reuses the first attempt's selection and CPU preparation array, replaces
its pending GPU and planning arrays, and writes separate scoring outputs.
