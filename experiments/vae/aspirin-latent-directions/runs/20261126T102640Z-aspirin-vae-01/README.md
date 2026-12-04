# 20261126T102640Z-aspirin-vae-01 — aspirin VAE latent sampling

- Experiment [aspirin latent directions](../../README.md)
- Actor Codex
- Authorized scope CPU-only frozen VAE encoding and decoding
- Prepared 2026-11-26T10:29:11+00:00
- Submission, execution and outputs pending at preparation

Source base `9d3a001ec767164379f99a48720421c1465127e0`. The run adds its
config, driver and CPU launcher. Source root `results/releases/20261126T102640Z-aspirin-vae-01-source`.
Archive `results/releases/20261126T102640Z-aspirin-vae-01-source.tar.gz` SHA-256 `fe8b2279d5b17e6c6913e352da72618f4d129141342cb2f2f737e18b634c5654`.
Source manifest SHA-256 `2e030a3b720079f8bc252d8f8177e51b156a5fbcda557160ea6b930baa4e9add`.
The archived file manifest binds the runner, checkpoint and input config.
Checkpoint SHA-256 `7ee7f010b62b15ed829f1956c6707ddc4361a1500fea50219d75dd85257291e2`.
Runtime uses the checkout's Python 3.12.15 and CPU Torch 2.11.0+cpu.
The single-slot job requests 4 GB of memory in `hpcint`.

## Exact planned submission

Submit from `/zhome/10/4/206201/Bachelor/mosaic`.

```bash
attempt="$PWD/results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01"
source_root="$PWD/results/releases/20261126T102640Z-aspirin-vae-01-source"
bsub -cwd "$source_root" -oo "$attempt/lsf.%J.out" -eo "$attempt/lsf.%J.err" \
  < "$source_root/experiments/vae/aspirin-latent-directions/hpc/run.lsf" > "$attempt/submission.txt" 2>&1
```

Artifacts go to `results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/`. The config sets seed 17 and
one center plus eight distances for each of the 10 rays.

## Submission

LSF accepted job 30389467 in hpcint at 2026-11-26T10:29:46Z. The submission hook set
a 15-minute wall limit. See `results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/submission.txt`.

## Start

CPU job 30389467 started at 2026-11-26T10:29:47Z on n-62-29-6.

## Terminal outcome

Job 30389467 completed DONE at 2026-11-26T10:30:27Z. Verified all 81 CSV
positions, the counts in the per-distance summary, the five saved array shapes,
and the PNG dimensions. The center exactly reconstructed aspirin with one
aromatic ring. Every direction still decoded to aspirin through distance 2.
At distance 4, three directions decoded to changed, connected, aromatic
molecules. At distances 8, 12, and 16, respectively 8, 4, and 0 connected
sanitizable decodes contained an aromatic ring.

Artifacts in `results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/samples/`. The evidence manifest SHA-256 is `f7a5effe183c01ed2fff476670ce088908851958229b824634313b24fdfae17d`.

## Handoff

Copied and verified all 12 artifacts in the workspace results folder. Inspected the 2D grid. Blank sample cells correspond to failed sanitization.
