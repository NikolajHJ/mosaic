# 20261203T103000Z-vae-affinity-queue-retry-03

Recover the [matched score campaign](../20261203T100206Z-vae-prior-affinity-ipae-01/README.md) from an
A100 reservation wait. The A100 queue had not started any batch elements when
the controller rejected switching queues in place. Elements 28-51 of array
30564537 were canceled while pending. Requeue only those groups on L40S
and leave groups 2-27 on A100. No available scores were replaced. The Boltz
version, precision and inference flags remain unchanged. Preserve all original
scheduler receipts and use the same group-specific output paths.

The original matrix job 30564538 depends on the full A100 array and is
canceled pending. Its replacement waits for 26 successful A100 groups, the
24 L40S groups, and the complete V100 array. Exact receipts are in
`results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/affinity-queue-retry-03/`.

Accepted at 2026-12-03T10:30:27Z. L40S array 30564771 and CPU collector 30564772.

## Completion

Both affinity queues delivered all requested predictions. Collector 30564772 succeeded at 21:50:05 UTC on 3 December 2026.
