# Delayed cooling from random VAE starts

Does reducing decoder temperature after 30 warm updates help rank-16 Newton or SGD discover a better valid decoded molecule over 100 updates? The [earlier pilot](cooling.md) started from a valid molecule discovered by Newton. This experiment starts all four arms from the same unoptimized latent within each seed.

Seeds 2101, 2102 and 2103 were specified before sampling. Each supplies its first independent 256-dimensional standard-normal draw using a CPU PyTorch generator, including cases with an invalid initial decode. The frozen VAE (update 633116) chooses its 25 most occupied slots once. Each seed keeps that mask and all four arms share the same frozen BRD4 Protenix scorer and key. The seed varies only the starting latent. The rank-16 Krylov block generator retains seed 17.

Both optimizers use T=1 for updates 1–30. For each optimizer a single warm prefix supplies both temperature arms, including the complete update-30 latent and next clipping radius. Through update 100 the fixed control continues at T=1. The cooled arm uses `T = 0.35 ** ((step - 30) / 70)` on updates 31–100, reaching about 0.592 at update 65 and 0.35 at 100. Each seed has 400 logical updates and executes 340 distinct optimizer updates. All four arms for one seed run on one GPU.

The relaxed-contact objective, LR 60 (SGD) and 328.47411 (rank-16 damped Newton), clipping at a maximum L2 radius of 0.5 and up to eight backtracking halvings match the previous pilot. Newton uses four blocks of four directions, native batch width four, central gradient probes at ±0.0025 and the projected eigenvalue floor of 0.5. The center, probes and trials use the same temperature within an update. Each step records the scheduled relaxed score, a T=1 rescore, the one-hot argmax score, chemistry validity, SMILES, graph identity, gradient norm and trial outcomes.

The comparison reports the best valid one-hot score including the random start, the best valid molecule first seen after update 30, the endpoint losses and validity, the number of distinct valid canonical SMILES, and accepted updates. A missing best valid score means the trajectory produced no valid molecule in that category. Endpoints also include the one-hot score for an invalid graph when applicable.

| Initialization seed | DTU job | GPU | Wall limit |
| ---: | ---: | --- | ---: |
| 2101 | 30553443 | V100 32 GB | 3 h |
| 2102 | 30553444 | V100 32 GB | 3 h |
| 2103 | 30553445 | L40S | 90 min |

DTU accepted all three allocations on December 2, 2026. CPU job `30553446` collects the completed matched results in `/work3/s234818/mosaic/runs/20261202-protenix-prior-cooling-01/comparison.csv`. The per-seed directories there contain `founder.json`, `contract.json`, all four trajectories, and the completion record. The source bundle and receipts are in `~/dbmol-control/protenix-prior-cooling-20261202a/` on DTU and `~/mosaic-artifacts/protenix-prior-cooling-20261202a/` locally. Launch each fresh seed with `run_cooling.sh CONTROL OUTPUT SEED`. [Runner](prior_cooling.py) · [Paired comparison](summarize_prior_cooling.py)
