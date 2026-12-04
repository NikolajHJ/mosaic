# 20261202T104400Z-vae-residue-readouts-01

Prepared on 2 December 2026 for the [five V100 optimizations](../20261202T103840Z-vae-residue-sweep-01/README.md).
Readouts run independently of optimization. Vina 1.2.7 redocks the saved
sanitized, connected argmax SMILES into a rigid 3MXF chain A receptor using
JQ1 bounds and 6 angstrom padding, seed 17 and exhaustiveness 4. Invalid or
failed cases are recorded as null with status. Scoring uses Meeko 0.7.1,
PDBFixer 1.12.0, OpenMM 8.4.0, and Gemmi 0.7.4 from the separate target
dependency directory. Receptor preparation is pinned to Git source 9e464aa.

PAE uses the historical experimental Protenix-Tiny diagnostic from 7671185
with current imports. It retains valid BRD4 pocket protein alignment frames,
the geometry-off argmax graph, one diffusion sample with 20 steps and seed
1717. It records directional per-pair and mean PAE in angstroms. A smoke job
on a saved pilot state precedes the PAE array. Official protein-protein ipSAE
is not part of this readout release. Score jobs emit JSONL indexed by update.

Staged sources and receptor hashes are in `results/brd4/vae-stage1-pocket-residue-sweep/20261202T104400Z-vae-residue-readouts-01/source-and-inputs.sha256`.
Exact scheduler commands are in the submission receipt alongside the outputs.
No trajectory optimization ran as part of readout preparation.

The first PAE array used an incorrectly escaped command. Prepared a checked gate script for its scheduler-only replacement.

## Submission and handoff

The Vina array 30542398 was accepted on the CPU hpc queue. Its first
arm was running at handoff. The pilot Vina smoke score was finite.
The PAE smoke job 30542387 and the corrected PAE array 30542406 were
accepted on gpuv100. Each array element depends on its matching optimization.
The PAE array also depends on the smoke job and checks for a finite readout.
The earlier PAE array 30542399 was cancelled before dispatch. The
scheduler snapshot and submission/cancellation receipts are in the output.
The protein-ligand interface metric remains pending a choice of definition.
