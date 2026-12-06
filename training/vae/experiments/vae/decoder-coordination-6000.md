# Matched decoder comparison from checkpoint 647862

The two A40 jobs each run up to 6,000 decoder updates. They use the same parent checkpoint,
frozen canonical encoder, saved AdamW state, 60M training permutation, 240 real graphs and
240 fresh prior latents per update. Both accumulate in microbatches of 16. The checkpoints
and outputs are independent. The parent stays available for other studies.

The control keeps four atom/triangle rounds, three typed rounds and two incident-bond
attention blocks. The coordinated decoder runs one initial atom round, followed by three
cycles of atom/triangle attention, incident-bond attention with opposite-pair bias, exchange
through eight persistent 96-wide graph tokens, and typed messages to atoms. Two more typed
rounds finish the decoder. The paired run reuses compatible trained blocks and their AdamW
moments. Reordering those blocks changes their outputs. The new arm checks identical parent
logits at update zero and blends the old and new hidden states for the first 128 updates.
At 128 it switches entirely to the coordinated route. The checkpoint stores the transition
state so an independent evaluation uses the same decoder.

Both optimize graph-matched atom, charge and bond reconstruction, fast random-prior
valence projection (weight 0.375, maximum eight edits), and the existing occupancy
and conditional teacher terms. The frozen encoder makes the posterior KL constant.
Fixed parent aromatic margin targets are applied every fourth update at weight 0.03.
Starting after 512 updates, the amide mask removes contradictory teacher single-bond
supervision at verified student amide carbonyls. Historical batch motif and encoder
round-trip penalties are excluded in both arms.

The primary outcome is the fraction of all prior latents decoding to connected,
sanitized raw argmax molecules. Use `motif-panel/quality-panel.jsonl` for reconstruction
and the breakdown of chemical and disconnection failures, `argmax-yield-*.json` for valid
motifs per 1,000 draws and distinct molecules and scaffolds by size, and `draws-*.json`
for paired comparisons by latent index. The fixed panel runs at 0, 512, 1,536, 3,072 and
6,000 updates. Evaluation at 6,000 adds 16,384 previously unused latent draws in
`motif-panel/fresh/`. A drop of more than two percentage points in raw argmax or categorical
validity, or half a point in held-out exact reconstruction, stops that arm and saves its
checkpoint. Compare against the parent and between arms at common offsets.

The recipe is in `decoder-coordination-6000.json`, the runner is `decoder_coordination_pilot.py`,
and the DTU submission entry point is `submit_decoder_coordination.py`. Each submission writes
a receipt and checks for a previous submission before calling LSF.

DTU accepted the current-decoder control as job `30516193` and the coordinated decoder
as job `30516194` on 2026-12-01. Results are under
`/work3/s234818/mosaic/vae-decoder-coordination-6000-20261201a/{current,coordinated}/`.
The submitted archive SHA-256 is `24eff4be5561a356a8f05077f55022cb4c0c11f5be80823e9e9ea2aac9ad8c75`.

The current decoder continuation (30540708) saved its fixed and fresh evaluations at
absolute update 653862. The resume launcher treated the 6,000-update budget as
additional updates. The worker therefore passed the intended endpoint. Its latest
checkpoint at the time of detection was 653934. The exact endpoint is available
in the evaluation records.

Replacement job 30555569 resumes the coordinated decoder at 648374 for 5,488
updates. The launcher calculates the remaining segment length from the restored
cursor and the absolute endpoint, 653862. Both jobs from the previous
continuation submission were sent termination requests after the replacement
was accepted.
