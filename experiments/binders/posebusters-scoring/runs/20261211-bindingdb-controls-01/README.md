# BindingDB experimental controls, 11 December 2026

Find assay-bounded lower-affinity compounds for the docked PoseBusters panel
and additional targets with structural coverage and measured positive and
negative examples. Use the December 2026 BindingDB release and the SIFTS
chain map dated 6 December 2026.

Map the pocket chains of each existing complex to UniProt. Require
agreement across the mapped chains to assign a single target. Query
single-chain Swiss-Prot BindingDB assay rows. A negative candidate has a
reported Kd or Ki lower bound of at least 10 µM. Exclude target–ligand
pairs with conflicting Kd or Ki evidence below 10 µM in the release.
An additional target needs a positive Kd or Ki of at most 1 µM and a
PDB structure linked to its UniProt accession. Prioritize a structure
linked to the specific measured binder and a positive/negative comparison
on the same reported sequence and endpoint.

The original-panel output lists up to ten examples per mapped complex and
the number of unique qualifying compounds available. The additional list
contains one positive and one negative example per selected UniProt target.
Evidence includes the BindingDB reaction and assay IDs and publication
references where supplied. Assay bounds apply to the reported conditions.

From the DTU project root:

```bash
bsub -q hpc -J mosaic-bindingdb-controls -n 1 -R 'rusage[mem=4GB]' -W 0:10 -o 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/search.%J.out' -e 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/search.%J.err' .venv/bin/python -u 'experiments/binders/posebusters-scoring/scripts/find_binding_controls.py' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/bindingdb.zip' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612/sifts.tsv.gz' 'results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05' 'results/binders/experimental-binding-controls/20261211-bindingdb-202612'
```

CPU job 30725979 handles the database extraction. Input hashes, job logs
and evidence manifests are under `results/binders/experimental-binding-controls/20261211-bindingdb-202612`.
No docking, prediction, or scoring experiment ran during preparation.
