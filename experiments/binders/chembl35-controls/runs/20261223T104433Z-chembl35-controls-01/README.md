# 20261223T104433Z-chembl35-controls-01

Prepared 2026-12-23 to inspect the published ChEMBL35 external affinity
benchmark (Zenodo record 18669539) and count positive and weak-affinity
negative controls with chemical novelty relative to ChEMBL34. Use measured
endpoint annotations and compare activity values within matching targets.
Source datasets S1, S2, S5 and S6 and hashes are staged in `results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/`.
The original benchmark checked overlap against ChEMBL34 and older public
sources; exact inclusion in all Boltz or Protenix training datasets is unknown.
No model evaluation is planned for this search.

Verified the downloaded supplement checksums against Zenodo. Use S1 and S2
for candidate selection. Dataset S2 contains measured pChEMBL values, so
classify all consistent Kd/Ki/IC50 records for a pair as strong if pChEMBL
is at least 6, or weak if at most 5. Filter reported maximum ChEMBL34
Tanimoto to 0.70. Require proteins with a PDB ID. Seed each matched target
with the most dissimilar strong/weak pair and greedily retain molecules
with within-target ECFP4 Tanimoto at most 0.70. Tabulate an additional subset
with pre-cutoff PDB protein identity at most 70%. Weak measurements indicate
operational negative controls, rather than confirmed absolute nonbinding.

```bash
bsub -q hpc -J mosaic-chembl35-controls -n 1 -R 'rusage[mem=2GB]' -W 0:05 -o 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/select.%J.out' -e 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/select.%J.err' env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/select_controls.py' 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01'
```

LSF remained processing the request without returning a job ID; the client
submission was interrupted. The same driver completed on an existing
allocated DTU interactive Linux node in an isolated output directory:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/select_controls.py' 'results/binders/chembl35-controls/20261223T104433Z-chembl35-controls-01/interactive'
```

Source input links in the interactive directory refer to verified S1/S2 files.
The selection found 8,394 chemically novel pairs (7,362 strong; 1,032 weak),
including 4,098 pairs on 129 matched proteins. Per-target chemical diversity
filtering retained 2,121 pairs on 128 matched proteins (1,560 strong, 561
weak), 13 with at least ten weak controls. Only one of these proteins had
reported PDB sequence identity at most 70% (nine strong and one weak).
The exact values support measured weak controls, with no explicit inactive
assay annotations in the supplement and no weak pair consistently at or above
100 micromolar. The three tables and two summaries were copied into the
local workspace. No model evaluation ran. Exact training inclusion and
structural PDB ligand overlap were not independently audited.
