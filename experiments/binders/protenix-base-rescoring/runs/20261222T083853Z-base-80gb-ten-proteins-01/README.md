# 20261222T083853Z-base-80gb-ten-proteins-01

Prepared on 22 December 2026 as a hardware retry of the [initial Base run](../20261217T141512Z-protenix-base-rescoring-01/README.md).
The first pilot used a 40 GB A100 and failed to allocate GPU memory for the
597-residue protein. The retry explicitly requests the verified LSF GPU model
`NVIDIAA10080GBPCIe` with 80 GB of device memory. Select ten proteins with
both classes of scored ligands across the prepared protein length range,
including the longest and shortest. Keep all eligible assignments for each.
Run one independent array element per protein without a shared failure gate.
The model checkpoint, prepared inputs, seeds, scoring formulas and runtime
are the previous attempt's; the source scorer is copied from that attempt.

Results, selection, frozen drivers, exact commands and logs are under
`results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/`. The selection reads `results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/scores.tsv`.
The verified Base prefix is `/work3/s235058/mosaic/cache/protenix/81a257b61a82a17c41a7c20638460c04c29d97ad/protenix_base_default_v1.0.0`.

```bash
bash 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/run.sh' plan
bsub -q gpua100 -J 'mosaic-base-80gb-ten[1-10]%4' -n 4 -gpu 'num=1:gmodel=NVIDIAA10080GBPCIe:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 1:15 -o 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/score.%J.%I.out' -e 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/score.%J.%I.err' bash 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/run.sh' score
# Set array_id to the job ID from the previous command.
bsub -q hpc -J mosaic-base-80gb-collect -n 1 -R 'rusage[mem=2GB]' -W 0:06 -w "numended($array_id, == 10)" -o 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/collect.%J.out' -e 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/collect.%J.err' bash 'results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/run.sh' collect
```

Status at preparation: no model evaluation had run for this retry.

Selected 10 proteins with 107–597 prepared residues and 110 assignments
(10 positive binders and 100 negatives). The selection includes the input
that exhausted the prior GPU. Array 30959947 was accepted with ten elements
requesting an 80 GB A100 and a four-element concurrency cap. Collector
30959948 was accepted and waits for all ten elements to end. At handoff,
all ten GPU jobs were pending. No new scores had been observed.

## Completion and pairwise plots — 20261223T093759Z-base-retry-pairwise-01

Collector 30959948 completed on 22 December at 22:05:10 Copenhagen time.
All 110 assignments (10 binders and 100 negatives) have all four Base
scores. Prepare an updated pairwise matrix by merging finite retry Base
values into the initial 1,215-assignment score table, keyed by protein
and ligand ID. Also render all seven measures just for the retry cohort.
The two figures, merged plot data, source hashes and render logs are in
`results/binders/protenix-base-rescoring/20261222T083853Z-base-80gb-ten-proteins-01/figures/20261223T093759Z-base-retry-pairwise-01/`. No model was rerun for plotting.

CPU render job 31055688 completed at 10:38:39 Copenhagen time on 23 December.
Both PNGs were copied to the workspace. The merged matrix includes 111
complete Base assignments of the original 1,215. The matched matrix uses
all 110 assignments for each measure. No model was rerun for plotting.
