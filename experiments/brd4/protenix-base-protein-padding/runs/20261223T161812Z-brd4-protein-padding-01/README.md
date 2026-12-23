# 20261223T161812Z-brd4-protein-padding-01

Codex prepared the [BRD4 protein padding test](../../README.md) on 2026-12-23
from 16:18:12 UTC. One JQ1 input and four conditions. No model evaluation
ran at preparation. Inputs and environment are account-bound DTU HPC archives.
The output directory below owns `source/`, `source-inputs.sha256`,
`checkpoint.sha256`, job logs, `target.json`, `pad-*/prepared.json`,
`pad-*/protenix.json` and `scores.tsv` (deltas relative to padding zero).

Stage the two scripts from this experiment in `$out/source` alongside
`score_base.py` and `score_panel.py` from the saved 20261223T094912Z-base-triangle-chunks-01
source. Reuse its Base v1 checkpoint manifest and the archived VAE prior
source, LR1 pocket config and 3MXF fixture. Only the chain and pocket settings
are used from that YAML. JQ1 comes from the 20261203T095637Z highlights.
Use the project Python 3.12 venv. Run from the DTU project root.

```bash
out=results/brd4/protenix-base-protein-padding/20261223T161812Z-brd4-protein-padding-01
bsub -q gpua100 -J brd4-protein-pad -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -W 0:45 -o "$out/job.%J.out" -e "$out/job.%J.err" bash "$out/source/run.sh" "$out"
```

Submitted as LSF job 31070651 at 16:20:52 UTC on 23 December 2026.
`submission.txt` records acceptance. The job was PEND at 16:21:00 UTC.
Start, end, exit code and score agreement remain unknown at handoff.
The source and input manifest SHA256 is
`04eb08681cc294411e3a2fff81d731a0a24f375fdd68f3e4792ddad2f2731ecc`.
The checkpoint manifest SHA256 is
`45986b21865649bd2362c8cf7b08ec9206b2b244bf3f29eee8508dc8448b5f24`.
Python parsing and shell syntax checks passed before submission.

## Completed on 23 December 2026

LSF job 31070651 ran from 16:25:53 to 16:44:55 UTC on n-62-12-23.
`job.31070651.out` records successful completion in 1,142 seconds.
The scorer used 127 observed BRD4 residues, 19 pocket residues and 31
JQ1 atoms. All four settings returned both contacts and both PAE values.
Across the three padded inputs, maximum absolute changes from zero padding
were 1.64e-7 for atom contact, 1.42e-7 for residue contact, 2.10e-5 Å for
interface PAE and 2.48e-5 Å for pocket PAE. All atom and residue labels
matched and no individual contact probability changed by more than 1.52e-6.
This comparison covers one complex and token padding only.

The local copy of `scores.tsv` in the same results path matched the HPC
SHA256 `f798c747e47edb8e2972978ee372e55d8145003b0447da18e6a43cf279374260`.
No experiment was rerun for this review.
