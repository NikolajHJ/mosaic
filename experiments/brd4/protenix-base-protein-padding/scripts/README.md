# Protein padding comparison scripts

`run.sh` selects the archived environment and verifies the staged inputs.
`score_padding.py` builds BRD4–JQ1 once and reuses the grouped panel scorer
with a process-local masked trunk. Run from the repository root on an
allocated GPU using the [run record](../runs/20261223T161812Z-brd4-protein-padding-01/README.md).

The optional second launcher argument `ligand` selects the [ligand test](../runs/20261223T171803Z-brd4-ligand-padding-01/README.md).
This adds masked atom and token rows and controls diffusion noise. Omitting
it retains the original protein comparison.
