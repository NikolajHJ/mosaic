# Batched rank-16 Newton on the LR60 seed-17 founder

Job `30470001` completed all 100 updates. Rank 16 reached relaxed loss −0.586349 in 31.91 optimizer minutes on an A100 40 GB. The full-Hessian reference reached −0.503680 in 340.25 minutes and SGD reached −0.238606 in 6.39 minutes on an L40S. The methods accepted 100, 99 and 70 updates respectively. Within the same 31.91-minute optimizer budget, the full-Hessian reference finished nine updates and reached −0.431151. The first proposed rank-16 and full-Hessian directions had cosine 0.99836. Timings sum the recorded optimizer steps and exclude queue wait and setup.

Can a 16-dimensional block Krylov approximation retain the relaxed-loss improvement of the [full damped Newton run](backtracked-rate60.md) at a smaller GPU budget? Job `30470001` uses the same saved 256-dimensional latent, 25 occupied slots, frozen checkpoint 633116, native pocket, and 100 update attempts. The completed L40S reference `30447510` reached −0.5036804 with full Newton and −0.2386058 with SGD. Both traces are reused.

Each update starts the block with the negative gradient and three deterministic Gaussian vectors (RNG seed 17). Four rounds of four orthogonalized directions build a 16-dimensional space. This has four levels of curvature expansion, whereas a sequential rank-16 solve expands one vector at a time. Each round scores four negative perturbations together and four positive perturbations together, at latent L2 offsets of ±0.0025. A nonzero gradient therefore takes eight width-four scorer calls and 32 distinct gradient probes. Single centers and line-search trials use four identical lanes and return the first. The saved records distinguish logical probe counts, native requests and lane evaluations.

The projected symmetric solve uses the LR60 eigenvalue floor of 0.5 and Hessian LR 328.47411083182004. The displacement is clipped at the current radius (maximum 0.5) and can be halved eight times. Acceptance requires a measured relaxed loss decrease greater than 10⁻⁷. The comparison includes the same-seed SGD control at LR 60. Different GPUs and scorer batch shapes can produce numerical differences.

DTU accepted the job at 16:30 CET on November 29, 2026, requesting one exclusive A100 on `gpua100` for one hour. The budget is at most 3,200 curvature probes plus 100 centers, 900 trials and two founder readouts. This is up to 1,802 native requests or 7,208 physical batch lanes including setup. The reference used 51,200 curvature probes. A small quadratic test recovered its known curvature and verified all 32 distinct perturbations.

The sealed command is `run_fixed.sh ROOT OUTPUT MANIFEST backtracked block-krylov16`. The remote control directory is `~/dbmol-control/protenix-vae-krylov16b4-20261129a/`, with local snapshot and receipts under `~/mosaic-artifacts/protenix-vae-krylov16b4-20261129a/`. The output directory is `/work3/s234818/mosaic/runs/20261129-vae-krylov16b4-seed17-01/`. At completion [compare_curvature.py](compare_curvature.py) writes `comparison.json` and `comparison.csv` there, including the same-founder direction cosine, the relaxed-loss traces and the latest loss within the rank-16 optimizer-time budget for each method. [Live comparison](http://127.0.0.1:8797/?run=block-krylov16#lr60)

DTU CPU job `30470048` applied the block solver to the local quadratic defined by each of the 100 saved symmetric LR60 Hessians and its recorded gradient. The cosine to the recorded dense direction was 0.999999 at the founder, 0.999647 at the median and 0.972515 at the minimum (update 99). Single-vector sequential rank 16 had median 1.000000 and minimum 0.999996. These measurements isolate the subspace approximation at known curvature. The A100 trajectory measures fresh gradient differences, realized relaxed loss and optimizer time. [Screen implementation](screen_block.py)

## Gradient descent on the A100

DTU job `30470827` is a separate seed-17 gradient-descent run with 100 update attempts. It uses the negative gradient at LR 60, the same relaxed objective and clipping and backtracking settings, and the four-lane scorer used for rank 16's centers and trials. It requests one exclusive A100 for up to 20 minutes. The existing L40S SGD result provides a completed comparison while the A100 run progresses.

The sealed command is `run_fixed.sh ROOT OUTPUT MANIFEST backtracked sgd-batch4`. The source snapshot and receipts are under `~/dbmol-control/protenix-vae-krylov16-sgd-20261129a/` on DTU and `~/mosaic-artifacts/protenix-vae-krylov16-sgd-20261129a/` locally. The run writes to `/work3/s234818/mosaic/runs/20261129-vae-krylov16-sgd-seed17-01/`. The report shows the A100 job's progress in the comparison table and uses its trace next to rank 16 once all 100 updates are saved. [Interactive comparison](http://127.0.0.1:8797/?run=block-krylov16#lr60)

## Replications on seeds 18 and 29

The two runs use saved founders from the three-seed full-Hessian panel. Seeds 18 and 29 were chosen because their matched clipped LR60 full-Hessian trajectories had completed when the replications were submitted. Each new run uses the original rank-16 width-four scorer, four Krylov blocks, 100 update attempts per arm, clipping at a maximum latent L2 radius of 0.5 and eight backtracking halvings. The Krylov block RNG stays fixed at 17. The founder changes for each run. Both arms run sequentially within each paired iteration with separate trial ladders and the original LRs of 328.47411083182004 for rank 16 and 60 for SGD. Each pair budgets up to 3,200 distinct curvature probes and requests one exclusive GPU for 80 minutes.

| Founder | DTU job | GPU profile | Full-Hessian relaxed loss at update 100 |
| --- | --- | --- | ---: |
| 18 | `30482612[1]` | A100 | −0.25005 |
| 29 | `30482613[3]` | L40S | −0.55324 |

Both jobs were queued at the 10:24 CET submission on November 30, 2026. The two GPU families allow separate queues. Differences in hardware or native arithmetic can influence the trajectories. The sealed launcher uses `run_fixed.sh ROOT OUTPUT MANIFEST backtracked-multistart block-krylov16`. The runs write to `/work3/s234818/mosaic/runs/20261130-vae-krylov16-multistart-01/initial-{1,3}/block-krylov16/`. Source and receipts are under `~/mosaic-artifacts/protenix-vae-krylov16-multistart-20261130a/`. [Three-seed comparison](http://127.0.0.1:8797/?run=block-krylov16#blockRepeats)

## Argmax contact-loss replay

DTU job `30537427` replayed the 600 saved post-attempt states from the three rank-16 and SGD pairs. It decoded each archived latent with checkpoint 633116 at the original temperature and 25 occupied slots. It evaluated the one-hot atom, charge and bond argmax with the same frozen Protenix contact scorer on a V100, including chemically invalid graphs. The replay checked the archived founder and sampled relaxed losses on the same GPU. Deduplication used the categorical labels in native slot order, yielding 55 graph scores across the four source runs. LSF recorded 3 min 35 s of wall time for the replay and setup.

| Seed | Rank-16 final relaxed | Rank-16 final argmax | Rank-16 gap | SGD gap |
| --- | ---: | ---: | ---: | ---: |
| 17 | −0.58635 | −0.17440 | +0.41195 | +0.02562 |
| 18 | −0.37624 | −0.34960 | +0.02665 | −0.00026 |
| 29 | −0.44159 | −0.22713 | +0.21445 | +0.11781 |

All three rank-16 terminal argmax graphs failed chemical validation. The best hard contact scores among valid visited rank-16 graphs were −0.40067, −0.34884 and −0.31845 for seeds 17, 18 and 29. The corresponding SGD scores were −0.21765, −0.22497 and −0.29830. The timed benchmarks retained relaxed scores and decoded SMILES without per-update latent states, so they lack this fixed-slot replay.

The [replay module](rescore_argmax.py) ran via `~/dbmol-control/protenix-vae-rank16-argmax-20261202a/job.sh`. Score files in `/work3/s234818/mosaic/runs/20261202-vae-rank16-argmax-01/` bind each score to the corresponding archived step SHA-256. [Interactive argmax comparison](http://127.0.0.1:8797/?run=block-krylov16#trajectory)

## Vina screening of visited molecules

The standard trajectory selector offers relaxed contact loss, argmax contact loss, Vina, ipSAE, and interface PAE. The Vina screen uses the archived 3MXF BRD4 receptor and JQ1 box, AutoDock Vina 1.2.7, exhaustiveness 1, three modes, and seed 42. Each distinct valid argmax SMILES is embedded and docked independently on local CPUs. Repeated visits use the same score. Invalid decodes and failed docking attempts leave gaps in the curves. The screen also uses valid molecules decoded by the report's frozen VAE replay for the uncapped sweep. These are exploratory docking energies in kcal/mol.

The local run scored 203 of 209 distinct valid molecules. Four failed ETKDG conformer generation and two produced nonfinite Meeko charges. Among scored post-update molecules, the best rank-16 versus SGD Vina energies were −4.569 versus −4.568 on seed 17, −5.474 versus −3.433 on seed 18, and −4.439 versus −4.917 on seed 29.

The contact trajectories did not produce structure confidence matrices. The ipSAE and interface PAE views show the missing evidence. Fresh ligand-complex prediction would provide interface PAE, and any small-molecule adaptation of protein-chain ipSAE would need an explicit definition.

Run `py visualizations/scripts/latent_progress/dock_saved.py --help` for the incremental local docking command. The score cache is `records/vina.json` in the report directory. Refreshing the report picks up the cache and binds it to the report's evidence digest. [Interactive Vina screen](http://127.0.0.1:8798/?run=block-krylov16&measure=vina#trajectory)
