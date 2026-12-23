# 20261223T171803Z-brd4-ligand-padding-01

Codex prepared the ligand arm of the [BRD4–JQ1 comparison](../../README.md)
from 17:18:03 UTC on 23 December 2026. No scoring ran during preparation.
Use the [protein run](../20261223T161812Z-brd4-protein-padding-01/README.md) as the source for
the grouped scorer, environment and checkpoint manifest. Retain the same
3MXF A pocket, JQ1 SMILES, frozen Base v1, seeds 17 and 1717 and one 20-step
diffusion sample. Run a fresh native baseline. Append 1, 5 or 20 absent
ligand atoms and tokens with separate atom, token and pair masks. Keep
real feature values, indices and scoring sets fixed. For the padded arms
generate noise using the unpadded atom shape and native step key sequence,
then append zeros. This tests masked inference with matched noise.

Stage this attempt's two scripts and the parent's unchanged score_base.py
and score_panel.py under `$out/source`. The two SHA256 manifests in the
output directory identify source, input and model files. Execute from the
project root with its Python 3.12 venv on an allocated DTU HPC GPU using
the existing account-bound release paths.

```bash
out=results/brd4/protenix-base-protein-padding/20261223T171803Z-brd4-ligand-padding-01
bsub -q gpua100 -J brd4-ligand-pad -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 0:45 -o "$out/job.%J.out" -e "$out/job.%J.err" bash "$out/source/run.sh" "$out" ligand
```

Evidence includes `submission.txt`, `job.*.out`, `job.*.err`, `target.json`,
`pad-*/prepared.json`, `pad-*/protenix.json` and `scores.tsv`. Compare atom
and residue contact probabilities and interface and pocket PAE against zero
padding. Retain signed differences and individual contact probabilities.

Submitted 23 December 2026 at 17:19:40 UTC as LSF job 31072366 on gpua100.
At 17:19:49 UTC the job was pending. Start, end, exit code and agreement
remain unknown at handoff. Shell syntax and Python parsing passed and the
input and dependency hashes matched the previous run.
Source and input manifest SHA256
`672bb10c0ffe2e533a8a096f5b205e291bcac3fddcd9d992fd1a998965e7b02f`.
Checkpoint manifest SHA256
`45986b21865649bd2362c8cf7b08ec9206b2b244bf3f29eee8508dc8448b5f24`.
