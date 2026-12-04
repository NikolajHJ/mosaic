# 20261126T104110Z-aspirin-viewer-01 — aspirin probabilities and graph viewer

- Parent [original aspirin sampling](../20261126T102640Z-aspirin-vae-01/README.md)
- Actor Codex
- Scope Dense frozen decode of saved rays and portable browser visualization
- Prepared 2026-11-26T10:45:07+00:00

Compute d = 0 to 16 by 0.25, with one shared center and 65 positions per
direction. Reuse the saved center and directions and check exact agreement
of the latent arrays and raw argmax labels at all 81 original samples.
Export the full atom and conditional bond softmax as FP32 with every slot
included. Graph drawings use 2D coordinates on the occupied argmax slots.

The parent evidence SHA-256 is `f7a5effe183c01ed2fff476670ce088908851958229b824634313b24fdfae17d`.
The base commit is `9d3a001ec767164379f99a48720421c1465127e0`.
Staged source `results/releases/20261126T104110Z-aspirin-viewer-01-source`. Archive `results/releases/20261126T104110Z-aspirin-viewer-01-source.tar.gz` SHA-256
`d9737eeaff491ec62754a76e5da6a8951b7f9bb34a9e640bc0583ff775708eaf`. Its source manifest SHA-256 is `d5edb4b506a186a3ca7bbcd04e868673932aedcebed9a60a1d229d5188475813`.
The job uses the original epoch-45 checkpoint and CPU Python environment.

## Planned submission

From the checkout root on DTU HPC:

```bash
attempt="$PWD/results/vae/aspirin-latent-directions/20261126T104110Z-aspirin-viewer-01"
source_root="$PWD/results/releases/20261126T104110Z-aspirin-viewer-01-source"
bsub -cwd "$source_root" -oo "$attempt/lsf.%J.out" -eo "$attempt/lsf.%J.err" \
  < "$source_root/experiments/vae/aspirin-latent-directions/hpc/viewer.lsf" > "$attempt/submission.txt" 2>&1
```

Artifacts at `results/vae/aspirin-latent-directions/20261126T104110Z-aspirin-viewer-01/`. The library is a self-contained `viewer/index.html`
with `viewer/probabilities.npz` available for independent use.

## Submission and start

CPU job 30389664 was submitted to hpcint at 2026-11-26T10:45:08Z and started at 2026-11-26T10:45:10Z on n-62-29-6.

## Terminal outcome

Job 30389664 reached DONE at 2026-11-26T10:45:59Z with 641 unique CPU
decodes. All 81 original latent and argmax arrays matched exactly. Verified
all 650 displayed probability frames byte-for-byte against the exported NPZ,
with matching distances and occupied-slot coordinates.

Portable HTML and arrays at `results/vae/aspirin-latent-directions/20261126T104110Z-aspirin-viewer-01/viewer/`. Evidence manifest SHA-256 `fe58896d4cacc10118fa889d33102a798fc7b74ca38c490ba327245877e457ee`.

## Handoff

Verified the workspace copy and JavaScript syntax. Browser checks exercised directions 1 and 10, distance 0 and 16, an atom selection and a bond selection. The graph and its selected FP32 probabilities updated together. The standalone HTML embeds all data and assets.
