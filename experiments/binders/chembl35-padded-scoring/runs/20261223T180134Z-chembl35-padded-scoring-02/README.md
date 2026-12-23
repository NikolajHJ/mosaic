# 20261223T180134Z-chembl35-padded-scoring-02

Prepared 23 December 2026 at 18:01 UTC at the user's request to use five
scoring splits instead of sixteen. Reuse the selected 146 target pairs and
the CPU preparation array 31073546 from the [first attempt](../20261223T175308Z-chembl35-padded-scoring-01/README.md).
The new plan waits for the existing preparation array to finish, copies the
prepared target evidence, and partitions eligible targets into five size-sorted
groups. The scoring protocol, MSA depth, chunk size and models are inherited.
The larger per-worker workload requests four hours for Base and three for
Boltz. Results and sealed scripts are under
`results/binders/chembl35-padded-scoring/20261223T180134Z-chembl35-padded-scoring-02/`.

```bash
prior=results/binders/chembl35-padded-scoring/20261223T175308Z-chembl35-padded-scoring-01
out=results/binders/chembl35-padded-scoring/20261223T180134Z-chembl35-padded-scoring-02
bash "$out/source/submit.sh" "$out" "$prior" 31073546
```

No additional model scoring ran during preparation. Replace the first attempt's
pending plan, scoring arrays and collector after the new jobs are accepted.

## Submitted 23 December 2026

The source manifest SHA256 is
`d8d6242ba9d927ea65227e1fceef97092d743f6dfb5efb80fdbbd0fd881ad8ca`.
The inherited groups JSON SHA256 is
`56ccfa85c33784e8f49206ceee3acc84aa65410340eea924439ac820d0763ce5`.
Python parsing and shell syntax checks passed before submission.

| Stage | LSF job | Status at 18:03 UTC |
|---|---:|---|
| Inherited preparation | 31073546 | Running and partially completed |
| Plan | 31073722 | Pending |
| Base (5 elements) | 31073724 | Pending |
| Boltz (5 elements) | 31073726 | Pending |
| Collection | 31073727 | Pending |

At 18:03:14 UTC requested termination of superseded pending jobs
31073547, 31073549, 31073550 and 31073551. The preparation job was retained.
LSF subsequently confirmed all 34 superseded elements and scalar jobs in
EXIT state, and all 12 replacement elements and scalar jobs pending.
