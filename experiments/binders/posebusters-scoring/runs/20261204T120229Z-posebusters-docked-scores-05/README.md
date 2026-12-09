# 20261204T120229Z-posebusters-docked-scores-05

Continue the [timed-out benchmark](../20261203T123341Z-posebusters-known-binders-02/README.md)
using 55 pairs with finite Vina scores. Reuse 55 Vina receipts and 23 complete
Protenix results. Score the 32 remaining complexes in eight size-balanced
Protenix groups of four. Score all 55 independently in six Boltz groups of up
to ten. Use the same models, pocket definitions and inference settings.
Pass Protenix weights as JIT arguments and keep the compilation cache across
complexes within each worker. Each array allows up to four concurrent jobs.

Execute from the DTU project root using the existing Python and Boltz runtimes.
Exact commands, inputs, software hashes and scheduler receipts are in
`results/binders/posebusters-scoring/20261204T120229Z-posebusters-docked-scores-05`. Collection writes the joined TSV and JSONL there.
No scoring ran during preparation.

## Submission

Accepted at 2026-12-04T12:05:01Z. Protenix job 30583289, Boltz job 30583290 and dependent collector 30583292. Exact worker arguments are recorded by LSF and in the sealed source and array receipts.

## Status at handoff

At 2026-12-04T12:08:45Z both arrays remained pending due to GPU host job-slot limits. No new scores had been produced.

## Completion and figures

Collector 30583292 finished on 7 December 2026 at 13:35:36 Copenhagen
time. The summary confirms all seven measures for all 55 docked pairs.
CPU plot job 30632202 ran from 13:44:45 to 13:44:56. The two PNGs were
copied to the local workspace. The exact render command, source and input
hashes, scheduler logs and figure checksums are in the figures directory.
No scoring experiment was rerun for this report.
