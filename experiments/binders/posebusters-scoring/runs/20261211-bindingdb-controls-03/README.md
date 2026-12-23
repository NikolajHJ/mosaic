# Final BindingDB control search

CPU job 30726327 augments the [refined search](../20261211-bindingdb-controls-02/README.md)
with an RCSB identity fallback for renamed chains and co-crystallized
positive examples with IC50 at most 1 µM. The fallback requires all
RCSB polymer entities to identify the same single UniProt accession.
The original panel's negative candidates retain the recorded Kd or Ki
lower bound and estimated coverage of the scored pocket sequence.

Run from the DTU project root. Evidence and input hashes are under
`results/binders/experimental-binding-controls/20261211-bindingdb-202612/final`. No scoring experiment ran during preparation.

```bash
bsub -q hpc -J mosaic-bindingdb-final -n 1 -R 'rusage[mem=4GB]' -W 0:10 -o 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/final/search.%J.out' -e 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/final/search.%J.err' .venv/bin/python -u 'experiments/binders/posebusters-scoring/scripts/find_binding_controls.py' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/bindingdb.zip' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/sifts.tsv.gz' 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/final' --assay-dir 'results/binders/experimental-binding-controls/20261211-bindingdb-202612' --rcsb-check 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/rcsb-unmapped-check.json'
```

Job 30726327 ran from 11:31:15 to 11:32:52 Copenhagen time on
11 December 2026. The final search found 411 pocket-sequence-supported
controls across 13 of the original 55 complexes and selected 500 new targets
with a measured binder co-crystal and a negative assay bound. Both evidence
manifests and the summary were copied to the local workspace. No scoring ran.
