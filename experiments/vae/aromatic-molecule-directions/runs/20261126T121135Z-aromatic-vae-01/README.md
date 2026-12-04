# 20261126T121135Z-aromatic-vae-01 — four additional aromatic molecules

- Parent [aspirin sampling](../../../aspirin-latent-directions/runs/20261126T102640Z-aspirin-vae-01/README.md)
- Actor Codex
- Scope Four CPU-only frozen VAE runs and a five-molecule viewer
- Prepared 2026-11-26T12:13:27+00:00

| Job index | Molecule | Result directory |
| ---: | --- | --- |
| 1 | Ibuprofen | `ibuprofen/` |
| 2 | Doxylamine | `doxylamine/` |
| 3 | Indomethacin | `indomethacin/` |
| 4 | Fenofibrate | `fenofibrate/` |

Staged source `results/releases/20261126T121135Z-aromatic-vae-01-source`. Base commit `9d3a001ec767164379f99a48720421c1465127e0`.
Archive `results/releases/20261126T121135Z-aromatic-vae-01-source.tar.gz` SHA-256 `90e7e6aa7b7cb0365c4fa23dd90073b78b87c8c2d16741bae47b46aea8632015`.
Source manifest SHA-256 `85490fe0442d940f5ae94b1f7219d34b189caa5aa295239714d6c4a86a860ef5`. The manifest binds the scripts,
configs and epoch-45 VAE checkpoint. The standard output is a neutral
2D decoder graph. Each job requests one CPU and 4 GB of memory in hpcint
and uses the checkout's existing Python 3.12.15 environment.

## Planned submission

From the checkout root on DTU HPC:

```bash
attempt="$PWD/results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01"
source_root="$PWD/results/releases/20261126T121135Z-aromatic-vae-01-source"
bsub -cwd "$source_root" -oo "$attempt/lsf.%J.%I.out" -eo "$attempt/lsf.%J.%I.err" \
  < "$source_root/experiments/vae/aromatic-molecule-directions/hpc/run-array.lsf" > "$attempt/submission.txt" 2>&1
```

All artifacts go to `results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01/`. The original verified aspirin viewer
is reused for the aspirin entry. The four new arms export sparse reports
and dense pages and arrays.

## Submission and observed starts

LSF accepted array 30390672 into hpcint at 2026-11-26T12:13:37Z.
The submission hook set a 15-minute limit. Indexes 1 and 2 started at
12:13:38 UTC, and indexes 3 and 4 started at 12:14:08 UTC.
For each start group, the first arm used n-62-29-6 and the other used
n-62-29-7. The submission and scheduler progress logs record those events.

## Terminal outcomes and viewer assembly

| Element | Molecule | UTC completion | State |
| --- | --- | --- | --- |
| 30390672[1] | Ibuprofen | 12:14:42 | DONE |
| 30390672[2] | Doxylamine | 12:15:12 | DONE |
| 30390672[3] | Indomethacin | 12:15:10 | DONE |
| 30390672[4] | Fenofibrate | 12:15:13 | DONE |

All times are 2026-11-26. See `results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01/scheduler-terminal.txt`.
Every arm used the exact aspirin direction arrays, produced its 81 sparse
samples, and matched those 81 latent and argmax arrays in the dense replay.
Each dense viewer contains 641 unique decodes. Verified the full FP32 data
embedded in every page against its respective NPZ. Doxylamine, indomethacin
and fenofibrate exactly reconstructed their center connectivity. Ibuprofen's
center failed RDKit sanitization with `SANITIZE_PROPERTIES`.

```bash
.venv/bin/python experiments/vae/aromatic-molecule-directions/scripts/build_library.py --attempt results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01 --aspirin-scan results/vae/aspirin-latent-directions/20261126T102640Z-aspirin-vae-01/samples --aspirin-viewer results/vae/aspirin-latent-directions/20261126T104110Z-aspirin-viewer-01/viewer
```

The viewer files are under `results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01/library/`. Library manifest SHA-256
`5c87a10a5d449f587ad278b26ea1d42bd639f8a5bd0159c2f8fbb5cd34759a15`. Assembler SHA-256
`0428cb3bdc65525eb6bc1934407965d73b0f0e7fcc3523ecf521d4654173baa2`. Picker-template SHA-256
`599c9f36c676578699fd3c0473762d10a22cca2b23ddceebccd74eb30909a405`.

## Handoff

The viewer library was copied to the Windows workspace and its manifest was verified.
In the in-app browser, switching from ibuprofen to fenofibrate preserved direction 10
and L2 distance 16. The fenofibrate graph and probability controls loaded, and the
viewer was returned to aspirin at direction 1 and distance 0. Open
`results/vae/aromatic-molecule-directions/20261126T121135Z-aromatic-vae-01/library/index.html` on localhost with the adjacent `molecules/` directory.
