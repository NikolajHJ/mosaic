# 20261223T175308Z-chembl35-padded-scoring-01

Prepared 23 December 2026 for the 146 paired targets selected by the 0.8
Tanimoto and 10 µM threshold condition. The [experiment README](../../README.md)
specifies pocket selection, MSA, padding, chunking and scoring. Source and
input manifests and all outputs are under
`results/binders/chembl35-padded-scoring/20261223T175308Z-chembl35-padded-scoring-01/`.
Reuse the account-bound archived runtime and Base checkpoint identity from
the previous [Base rescoring](../../../protenix-base-rescoring/README.md)
chunk benchmark run `20261223T094912Z-base-triangle-chunks-01`.
Stage a sealed snapshot of the current experiment and imported scripts plus
the shared protein MSA module. Launch from the DTU project root.

```bash
out=results/binders/chembl35-padded-scoring/20261223T175308Z-chembl35-padded-scoring-01
# Selection runs on an allocated interactive node.
bash "$out/source/run.sh" "$out" select
bash "$out/source/submit.sh" "$out"
```

Expected evidence includes `groups.json`, `plan.json`, `jobs.txt`, scheduler
logs, target preparation receipts, MSA paths, `protenix-shape-*.json`, per-pair
score files, and `scores.tsv`, `scores-and-contacts.jsonl`, `summary.json`.
No numerical scoring ran during preparation.

## Submitted 23 December 2026

Selection completed on the allocated interactive node n-62-27-21 at
approximately 17:55:50 UTC, with 146 targets and 292 assignments.
Manifest SHA256 values are source
`be9d69153f6730b7886c8e1da2778c4d44dd2713f3aed84f3e5f2caff00514e2`,
inputs `b158a9470be1688c60d98e9be99c9784a5185e37619b8f4c8a95fc0b1f2a3efa`,
checkpoint `45986b21865649bd2362c8cf7b08ec9206b2b244bf3f29eee8508dc8448b5f24`,
and groups JSON `56ccfa85c33784e8f49206ceee3acc84aa65410340eea924439ac820d0763ce5`.
Python parsing, shell syntax and source/input manifest checks passed.

| Stage | LSF job | Queue | Allocation | Status at 17:56 UTC |
|---|---:|---|---|---|
| Preparation, MSA, Vina | 31073546 | hpc | 19 elements, 4 concurrent, 2 h | First 4 running |
| Size-sorted plan | 31073547 | hpc | 10 min | Pending |
| Protenix-Base | 31073549 | gpua100 | 16 elements, 6 concurrent, 3 h | Pending |
| Boltz-2 | 31073550 | gpua100 | 16 elements, 6 concurrent, 2 h | Pending |
| Collection | 31073551 | hpc | 15 min | Pending |

The production padded MSA inference is unverified at submission. Actual
score coverage and terminal outcomes are pending. The first preparation
workers have downloaded reference structures and CCD entries. At the first
progress check, three targets had completed preparation with MSAs and one
lacked a usable preparation result. The layout check found previously
existing compatibility/link/shell issues; the new long-path link was corrected.

## Five-split revision

The pending plan, Base, Boltz and collection jobs were requested to be
terminated at 18:03:14 UTC on 23 December. Preparation 31073546 continued
and its outputs are inherited by the [five-split run](../20261223T180134Z-chembl35-padded-scoring-02/README.md).
No GPU scoring from this attempt had started.
LSF confirmed all 34 superseded elements and scalar jobs were terminated.
