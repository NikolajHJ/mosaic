# Scoring scripts

`score.py` selects one measured pair per target, prepares the crystal pocket,
docks both ligands, caches protein MSAs, plans the GPU shards, calls Boltz,
and collects all seven scalar scores plus individual contact probabilities.
`padded_protenix.py` implements the fixed-shape, masked Base GPU worker and
reuses the existing triangle-chunk and masked-trunk implementations.
`run.sh` stages the permitted archived runtime for each stage. `submit.sh`
submits the CPU and GPU arrays, their dependencies, and collection.
