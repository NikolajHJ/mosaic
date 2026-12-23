# Refined BindingDB control search

CPU job 30726207 added a pocket sequence coverage check, removed negatives
with a linked co-crystal, and admitted sub-10 µM Kd or Ki positives when
BindingDB linked a measured binder co-crystal. It ran at DTU HPC from
11:29:26 to 11:31:02 Copenhagen time on 11 December 2026.
Results and the submission receipt are under `results/binders/experimental-binding-controls/20261211-bindingdb-202612/refined`.
No model scoring or docking ran.

```bash
bsub -q hpc -J mosaic-bindingdb-refine -n 1 -R 'rusage[mem=4GB]' -W 0:10 -o 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/refined/search.%J.out' -e 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/refined/search.%J.err' .venv/bin/python -u 'experiments/binders/posebusters-scoring/scripts/find_binding_controls.py' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/bindingdb.zip' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/sifts.tsv.gz' 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/refined' --assay-dir 'results/binders/experimental-binding-controls/20261211-bindingdb-202612'
```
