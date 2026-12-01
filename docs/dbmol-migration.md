# DBMol migration to Mosaic

The active graph-VAE trainer lives in [training/vae](../training/vae/README.md) on `codex/vae-training`. The DBMol commit history and research snapshots are still addressable on the Mosaic fork.

| Material | Location |
| --- | --- |
| Main DBMol archive | [dbmol/main](https://github.com/NikolajHJ/mosaic/tree/dbmol/main) |
| DBMol working-tree source, project notes, timeline, and other experiments | [dbmol/flow-guided-hallucination-worktree](https://github.com/NikolajHJ/mosaic/tree/dbmol/flow-guided-hallucination-worktree) |
| Shareable 24-milestone timeline | [VAE training timeline PDF](vae-training-timeline.pdf) |
| DiffSBDD and Protenix linked worktree histories | [dbmol/diffsbdd-vae-alternation-hpc](https://github.com/NikolajHJ/mosaic/tree/dbmol/diffsbdd-vae-alternation-hpc) and [codex/protenix-restart-search](https://github.com/NikolajHJ/mosaic/tree/codex/protenix-restart-search) |
| Portable Git history, checkout snapshots, checkpoints, PDF, logs, and results | `~/mosaic-artifacts/DBMol_exploratory-2026-11-26/` on the research laptop |
| November 26 VAE training segment, job 30387778 | Original DTU path `~/dbmol-control/vae-e48-attention-20261126a/segment/`. The local snapshot at update 632116 is under `dtu-snapshots/job-30387778` in the archive above. |
| Original pinned checkpoint and provenance for the attention branch | `~/dbmol-control/vae-e48-attention-20261125a/source/` on DTU |
| Training corpus, frozen teacher and environment | Paths in the [epoch 48 recipe](../training/vae/experiments/vae/epoch48-seven-round-generated-roundtrip.json) and [DTU launcher](../training/vae/experiments/vae/run_checkpoint_comparison.sh) |

The local archive contains a Git bundle and separate file snapshots. Use the file snapshots for uncommitted or ignored content, including output directories. The recorded worktree paths and commits are in `worktrees.txt`. Use `git clone <archive>/dbmol-history.bundle <new-path>` to restore Git history and `artifact-manifest.jsonl` to verify file hashes. Restore archival files by copying them into a disposable checkout. Python environments and interpreter/test caches can be recreated from the package dependencies.

On November 26 the DTU job used its existing sealed release. The Mosaic resume entry was checked on CPU with the downloaded, SHA-256-verified production checkpoint at update **632116**. It restored the 5,058,652-parameter architecture, all 421 saved AdamW states, six RNG streams and the cursor at row 13,588,320. Fixed decoder logits matched exactly and the latent gradient was finite. See `dtu-snapshots/job-30387778/mosaic-resume-replay.json` in the archive. An allocated-GPU resume and checkpoint write from Mosaic were still outstanding at that date.

## December 1 archive verification

The November 26 local manifest lists **83,416 files** across four working copies, totalling **30,922,985,339 bytes**. The original source-to-archive SHA-256 check recorded zero errors. On December 1 the Git bundle passed `git bundle verify`, and the repository's published archive refs were checked against the Mosaic GitHub fork.

The audit compared all manifest paths outside the four `outputs/` directories with the corresponding Git tree, allowing Windows and Git line-ending differences in text. Counts are per snapshot, so a file that appears in two working copies contributes twice.

| Archived snapshot | Matching files in Mosaic Git | Revision |
| --- | ---: | --- |
| Main DBMol working copy, including uncommitted research source captured at migration | 1,361 | `dbmol/flow-guided-hallucination-worktree`, `8311c15e` |
| DiffSBDD VAE alternation | 730 | `dbmol/diffsbdd-vae-alternation-hpc`, `1849b4fa` |
| Protenix restart search | 968 | `9f07935d`, retained in the history of `codex/protenix-restart-search` |
| Main search-status worktree | 5 | `dbmol/main`, `56054bc0` |

These are **3,064 matching files**. The six remaining non-output files are one machine-local agent configuration and five generated Python package metadata files. All six are preserved in the local archive. Historical outputs can be located by tree, path, size and digest in `artifact-manifest.jsonl`. Those results live outside Git. Later VAE experiments have separate local artifact folders under `~/mosaic-artifacts/` and `~/HPC_Archives/Mosaic/`.

The maintained local worktree used for the audit was `~/.codex/worktrees/vae-training/mosaic/`. At the time of this audit its local `training/vae/` had newer modified and untracked loss experiments and tests beyond the published `codex/vae-training` tip `545dc771`. The table verifies the historical DBMol source. Use the local working tree for ongoing changes and the dated receipts for checkpoints or results downloaded from DTU.

A second SHA-256 pass compared all four live worktrees with the November 26 manifest. It checked 84,825 entries and preserved 1,419 changed or newly included entries and symbolic links in `current-mosaic-source/live-old-worktrees-delta-20261201.tar.gz`. The compressed delta SHA-256 is `9948c519272d86d4d59ec9b513739a0ad42c36359066c993afb9e56a829db976`. The remaining original regular files matched. Three linked worktrees were clean in Git. Original outputs and drafts stay in the local archive.

The [additional VAE reports, figure sources and composition study](dbmol-archive/README.md) include scientific source and results found in the main DBMol worktree after November 26. The retired GPU deployments have a separate [Mosaic source archive](https://github.com/NikolajHJ/mosaic/tree/34df813cd68570a729c17d257979ceddda2cc8d5) with per-file hashes for the 380-file cap3/cap4 deployment and the 375-file fixed-target control. Each full compressed deployment has an exact local copy.

## Finding the DTU backups

The December 1 scan of the account home and Work3 found no DBMol Git checkout. Experiment files deployed outside Git have a separate laptop archive at `~/HPC_Archives/Mosaic/2026-12-01-dbmol-retirement/`. Start with its `README.md`. Look up an original DTU path in `verification/subtree-index.json` to find its local tar, member names and SHA-256 receipt. For a run that produced new results during the transfer, check `refresh/` for a later verified snapshot. The source inventory counts files on DTU, while the subtree receipts identify files actually recovered to the laptop.

The production checkpoint at update **649862** is in `snapshots/control-176.tar`. The archive's `checkpoint-649862-locator.json` gives the precise member name and checkpoint hash. The current runs also reference their sealed launchers, original teacher checkpoints and corpus paths under `~/dbmol-control` and the Work3 `latentmol` tree.

The old `~/dbmol-storage` directory was removed after its contents were verified locally. Its shared Boltz reference archive now lives at `~/mosaic-assets/boltz2/mols.tar`. The existing Work3 Boltz cache resolves to that file. The post-removal check opened the tar through the cache and verified the expected first member.
