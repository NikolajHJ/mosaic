# Coordinated decoder bond-repair comparison

The two new arms start from the same coordinated checkpoint at absolute update
648374 used by the earlier full loss bundle. Compare with that bundle at
1,536 updates. All three use the same optimizer state, molecular data stream,
fresh Gaussian draws, replay teacher, aromatic training bank and loss weights.
The experimental change is the target search inside the verified repair loss.

- `--repair-mode valence` adds spare-valence bridges, edge deletions, edge
  reroutes and focused bond-order decreases around atoms flagged by the verifier.
- `--repair-mode joint` also proposes complete bond-label assignments within
  small ring systems, plus local corrections for off-cycle aromatic bonds.

The bridge filter uses a lower bound on current bond orders. Both arms accept
an edit only if the resulting full graph passes the existing chemistry and
connectivity checks. Atoms, charges and occupancy remain fixed inside the
repair. Single moves and compatible pairs of moves are considered within a
48-check search budget. Fused ring systems up to 14 edges can be proposed as
one move. Saturating a ring is a fallback. If the new search fails on a
sanitization error, the earlier verified bond-order search still runs.

The primary endpoint is raw argmax validity on 16,384 matched fresh Gaussian
latents. Inspect disconnection and sanitization counts, paired rescues and
regressions, held-out exact reconstruction and diversity. The evaluations at
0, 512 and 1,536 updates allow us to compare early responses and final results.
The training logs include the family of every accepted repair target. The
new arms finish after decoder evaluation.

Replay the target search without training with
`python -m experiments.vae.replay_joint_repairs --checkpoint ... --draws ...
--audit ... --output ...`. The replay rechecks saved failures and verifies
that every proposed target yields a valid connected molecule.

On the stratified replay of saved failures from the current and coordinated
repair-trained decoders, the new search found verified targets for 63 of 64
valence failures. The previous search found 6. The joint search found
verified targets for 64 of 64 cyclic kekulization failures with its fallback
enabled, versus 62 previously. Both searches found bridges for all 64 sampled
disconnections. These are repair-target coverage measurements.

DTU queued the valence arm as `30564344` and the joint arm as `30564346`.
Both request a 32 GB V100 with an eight-hour allocation.
Outputs are under `/work3/s234818/mosaic/coordinated-joint-repair-20261203a/`.
