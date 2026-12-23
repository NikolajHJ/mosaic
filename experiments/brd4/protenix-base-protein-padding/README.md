# Does protein or ligand padding change Protenix-Base scores for BRD4–JQ1?

Compare the unmodified [grouped scorer](../../binders/protenix-base-rescoring/README.md)
with 1, 5 and 50 absent residue positions inserted after BRD4 and before
JQ1. Use 3MXF chain A, the 6 Å crystal JQ1 pocket and the archived JQ1
SMILES. The bound coordinates select the pocket only. Keep real metadata,
the atom array, feature values, pocket and ligand fixed. Remap atom owners
and representative indices so gathers select the same physical atoms.
Use Protenij token and pair masks through the trunk, diffusion and confidence
calculation. An all-present atom mask enables safe means for empty tokens.
The protein comparison tests token padding alone.

The [ligand comparison](runs/20261223T171803Z-brd4-ligand-padding-01/README.md) instead leaves BRD4
unchanged and appends 1, 5 or 20 absent JQ1 atom rows and corresponding
tokens. The real atom noise sequence is shared across sizes. The original
31 ligand atoms and 19 pocket positions determine the readouts. Neither
comparison measures JIT cache reuse.

Use frozen Base v1, one trunk pass, contact cutoff 8 Å, one 20-step structure
sample and seeds 17 and 1717. No updates. Compare both contact means and
interface and pocket PAE with the native unmasked baseline. Save per-atom
and per-pocket-residue contacts and raw score differences, without a pass
threshold. Missing or nonfinite scores fail the job.

[Scripts](scripts/README.md) own the experiment-specific code. See the
[attempt record](runs/20261223T161812Z-brd4-protein-padding-01/README.md) for staging, exact command,
status and output locations. Execution is on an allocated DTU HPC GPU.
