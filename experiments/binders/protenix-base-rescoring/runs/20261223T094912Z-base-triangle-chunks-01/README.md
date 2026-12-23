# 20261223T094912Z-base-triangle-chunks-01

Prepared 2026-12-23 to benchmark Protenij triangle attention chunk sizes
16, 32 and 64 on Q04609 (597 prepared residues), using all 11 assignments
(one binder and ten controls) from the completed [80 GB reference](../20261222T083853Z-base-80gb-ten-proteins-01/README.md).
Each arm is a separate exclusive 40 GB A100 allocation. The worker replaces
the TriangleAttention call in its own process after loading Base, retaining
the global triangle bias, chunking row-dependent bias and attention, and
joining all row outputs. No precision, seed, weight or pocket changes.
Record process GPU memory every second using nvidia-smi and overall elapsed
wall time including model load and compilation. Compare all four scalar
scores per ligand to the saved reference. Report exact absolute differences,
missing scores and job exit status. A sampled peak may miss brief transients.

Results, reference and prepared input hashes, commands and driver copies:
`results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/`. Reference scores: `results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/scores.tsv`.
Checkpoint: `/work3/s235058/mosaic/cache/protenix/81a257b61a82a17c41a7c20638460c04c29d97ad/protenix_base_default_v1.0.0`.

```bash
bsub -q gpua100 -J 'mosaic-base-triangle[1-3]' -n 4 -gpu 'num=1:gmodel=NVIDIAA100_PCIE_40GB:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 2:00 -o 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/benchmark.%J.%I.out' -e 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/benchmark.%J.%I.err' bash 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/run.sh' benchmark
# Set array_id to the job ID from the previous command.
bsub -q hpc -J mosaic-base-chunk-collect -n 1 -R 'rusage[mem=2GB]' -W 0:05 -w "numended($array_id, == 3)" -o 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/collect.%J.out' -e 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/collect.%J.err' bash 'results/binders/protenix-base-rescoring/20261223T094912Z-base-triangle-chunks-01/run.sh' collect
```

No numerical evaluation ran during preparation.

Submitted three 40 GB A100 jobs as array 31056200 and CPU collector 31056203.
Array indices 1, 2 and 3 use chunks 16, 32 and 64 respectively. All three
were pending at handoff. Collector waits for all arms to end and writes
`summary.json` and `score-comparison.tsv`. Each arm stores its memory trace
and wall-time receipt. No new scores or memory results had been observed.

## Interim comparison on 23 December 2026

Array element 31056200[1] ran 11:24:37–12:24:53 CET and exited successfully.
Chunk 16 completed all 11 Q04609 pairs. The worker receipt in
`chunk-16/benchmark.json` reports 3612.67 s and 8650 MiB peak across 3437
samples. LSF logged 3615 s in `benchmark.31056200.1.out` versus 3033 s for
the same 11 unchunked pairs in the reference `score.30959947.1.out`. The
GPUs differed in capacity and no reference peak VRAM measurement is available.
Comparing each saved `protenix.json` to the reference TSV by pair ID gave
maximum absolute differences of 2.79e-8 for atom contacts, 1.12e-8 for
residue contacts, 2.10e-5 Å for interface PAE and 1.34e-5 Å for pocket PAE.

Element [2] started at 15:24:41 CET and was running at 15:46 CET. Element
[3] and collector 31056203 were pending. No new experiment ran for this check.

## Completed comparison

The saved HPC `summary.json` reports successful exits and all 11 scored
assignments for each of the three chunk sizes. Runtime includes model
loading and compilation. GPU memory is sampled, not an allocator trace.
LSF confirms array 31056200[2] ran 15:24:41–16:20:10 CET, [3] ran
16:25:04–17:20:36 CET, and collector 31056203 ran 17:20:38–17:20:39 CET
on 23 December 2026. All completed successfully.

| Chunk | Wall seconds | Peak MiB | Max atom contact difference | Max residue contact difference | Max interface PAE difference (Å) | Max pocket PAE difference (Å) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3612.67 | 8650 | 2.79e-8 | 1.12e-8 | 2.10e-5 | 1.34e-5 |
| 32 | 3327.41 | 8650 | 4.28e-8 | 1.49e-8 | 1.14e-5 | 1.34e-5 |
| 64 | 3329.68 | 8650 | 3.73e-8 | 9.31e-9 | 2.86e-5 | 2.86e-5 |

The unchunked reference ran in 3033 seconds on an 80 GB GPU. Its peak was
not measured. No additional inference was needed to report these results.
