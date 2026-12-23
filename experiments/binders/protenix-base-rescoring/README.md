# Protenix-Base rescoring

Measure whether Protenix-Base changes contact probability and predicted
alignment error for the grouped binder and negative-control panel.
Include every assignment with finite saved Vina, Boltz affinity and Boltz
binder probability. Reuse its original protein, pocket and prepared ligand
without changing the ligand or supplying the bound ligand coordinates.
Keep the Tiny scoring protocol's contact definition, trunk iteration, seeds
and 20-step PAE sampling. Preserve the baseline scores alongside Base outputs.

The driver in [scripts](scripts/README.md) runs selection and collection
with stdlib Python. Scoring runs on an allocated DTU HPC GPU using the
verified `protenix_base_default_v1.0.0` checkpoint and existing native assets.
See the [run record](runs/20261217T141512Z-protenix-base-rescoring-01/README.md) for commands, evidence and status.

The current scoring driver uses the parent panel's cached protein MSAs by
default. Pass `--msa-cache` to share a persistent alignment directory and
`--msa-depth` to control the depth (default 512). Create a fresh output
directory for the MSA results. `--no-msa` enables the historical query-only
protocol; the triangle-chunk benchmark explicitly selects that protocol
for comparability with its saved unchunked reference. No MSA inference has
yet been run.
