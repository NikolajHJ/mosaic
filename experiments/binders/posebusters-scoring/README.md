# PoseBusters known-binder scoring

Compare Vina, atom and residue contact probability, Protenix PAE and Boltz-2
affinity on the fixed 100-pair shortlist. Each ligand uses its own crystal
receptor and pocket. Use the [author archive](https://zenodo.org/records/8278563)
and the 308-entry subset published with the paper.

The pocket contains standard protein residues with a crystal heavy atom
within 8 Å of a ligand heavy atom. Use contacting chains, without cofactors,
for Vina. Run query-only Protenix and Boltz on observed sequences of those
chains. When the total exceeds 640 residues, keep the interval from the
first to last pocket residue with up to 32 flanking residues on each side per
chain. Use a single pose per target and keep the ligand's archived isomeric
chemistry. Protein cofactors are excluded from all three models.

Vina redocks an ETKDGv3 conformer with seed 17 and exhaustiveness 4 using the
ligand crystal bounding box expanded by 6 Å on each face. Protenix-Tiny uses
the native hard features to represent the known ligands' elements, bonds and
charges. Mask ligand reference positions to avoid supplying the bound pose.
For each ligand atom and pocket residue, report its maximum contact
probability to the other set and the mean of those maxima in each direction.
Contact uses the same conservative distogram classes below 8 Å as the BRD4 run.
PAE is the expected directional error from valid protein frames to ligand
atoms, reported over all retained protein frames and over pocket frames.
Generate one 20-step structure sample using seed 1717 for the PAE head.
Boltz-2 2.2.1 uses query-only inputs with pocket conditioning, one 100-step
structure sample, three 100-step affinity samples and no MW correction.
Log both the affinity value and binder probability.

- [Scoring script](scripts/score_panel.py) runs preparation, Vina, Protenix,
  Boltz and collection in one allocation. It writes per-pair receipts,
  a summary TSV and JSONL with the atom and residue contact breakdowns.
- [Run record](runs/20261203T122113Z-posebusters-known-binders-01/README.md) contains the launch command and evidence.

Run on an allocated DTU HPC GPU from the project root using the staged
dependencies and caches in the run record. The staging work ran no science.

The [docked-pair follow-up](runs/20261204T120229Z-posebusters-docked-scores-05/README.md) reuses the saved Vina and
Protenix results and completes the remaining scores in separate GPU arrays.

## Protein MSA scoring (23 December 2026)

The current panel and grouped-control drivers default to protein MSAs for
both Protenix and Boltz-2. The ColabFold MMseqs2 service supplies unpaired
alignments for the exact prepared chain sequences. The shared
`src/mosaic/protein_msa.py` module caches them by sequence hash and supplies
the same A3M files to both models. By default, retain up to 512 unique rows
per sequence including the query. Set `--msa-depth` to change this limit and
`--msa-cache` to select shared writable storage for all scoring jobs. Use a
fresh output directory for the MSA protocol. Grouped positives are rescored
with the same MSA as the controls. Vina continues using the prepared receptor.
If the search fails or supplies no homolog, scoring reports an error.
`--no-msa` reproduces the historical query-only protocol. The new pathway
has been prepared; GPU inference with MSAs has yet to be verified.
