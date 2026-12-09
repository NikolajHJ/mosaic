# 20261204T122416Z-vae-residue-krylov-v100-01

Fifteen matched arms from the [experiment protocol](../../README.md).
Derived from the sealed 20261204T115336Z safeguarded Krylov release.
Source, run inputs and the arm lookup are bound in
`results/brd4/vae-stage1-pocket-residue-krylov/20261204T122416Z-vae-residue-krylov-v100-01/source-and-inputs.sha256`. Launch from the DTU HPC checkout root.
Scheduler command receipts record exact resource and dependency arguments.
The optimizer requests 75 minutes on V100 as in the safeguarded size sweep.
V100 PAE and CPU Vina depend on successful optimization of the same arm.
Only static preparation ran. No model or docking was executed during setup.

## Submission and handoff

Accepted at 2026-12-04T12:25:48Z. V100 optimization array 30583498, CPU Vina array 30583499, and V100 PAE array 30583500. Exact argv and status are in the results directory.

The first submission was canceled pending. See the [replacement](../20261204T122604Z-vae-residue-krylov-v100-02/README.md).
