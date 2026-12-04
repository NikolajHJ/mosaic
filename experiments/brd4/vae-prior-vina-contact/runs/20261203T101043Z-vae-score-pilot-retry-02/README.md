# 20261203T101043Z-vae-score-pilot-retry-02

Retry group 1 of the [matched score campaign](../20261203T100206Z-vae-prior-affinity-ipae-01/README.md) using
one-element LSF arrays. Non-array jobs export LSB_JOBINDEX=0 even when the
launcher receives a positional group. iPAE job 30564381 stopped before model
inference for this reason. Affinity job 30564382 was canceled pending.
The worker, protocol, input IDs and output group remain unchanged. The two
replacement submissions prevent group zero by supplying array index one.

Accepted at 2026-12-03T10:11:13Z. iPAE job 30564416 and affinity job 30564417. Exact commands appear in their scheduler output; submission receipts are in results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/pilot-retry-02.
