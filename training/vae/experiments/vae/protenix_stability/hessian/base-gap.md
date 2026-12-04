# Protenix Base and the relaxed-to-argmax gap

**Use Protenix Base (`protenix_base_default_v1.0.0`) for new small-molecule benchmarks and results used in the final report.** Reserve Tiny for fast iteration, smoke tests and explicitly labeled historical replays. Keep existing runs and their original manifests unchanged. Report the scorer version and compare methods within the same model.

## Design

The question is whether changing bond presence or choosing steps using discrete scores improves **valid argmax contact loss** on BRD4. Contact loss is a model prediction. The earlier Tiny trajectories only supply fixed starting points and a retrospective diagnostic.

- Replay 33 saved states from Tiny rank-16 seeds 17, 18 and 29, every ten updates from 0 through 100. Score each on Base and replay Tiny separately. In `ablation.json`, the mask bits 1, 2 and 4 replace atoms, charges and bonds with their one-hot labels. Mask 0 is fully relaxed at temperature 1. Mask 7 is fully discrete. Compare all eight combinations and the bond transformation, separating valid and invalid states. These are repeated states from three trajectories.
- From each original **valid founder**, run four independent 30-attempt arms on Base. Compare guarded SGD, standard damped Newton, Newton with sharpened bonds, and Newton with discrete step selection. The interventions are separate. Use all 256 latents, frozen VAE 633116, the authenticated 25-slot geometry-off context, model key 17, 8 Å pocket contact and no repair. Use the Tiny learning rates 60 and 328.47411 as starting values. They are uncalibrated for Base. The adaptive latent step cap starts at 0.5, with up to eight halvings. Rank 16 uses 32 central probes at ±0.0025. Groups of four travel together but execute one at a time to limit GPU memory.
- For bond sharpening, let m be the L8 norm of the four bonded probabilities. Pass m² / (m² + p_none²) as bond presence, preserving the relative bond-type shares. This is a smooth approximation to comparing the strongest bond type with NONE. Differentiate the same objective at centers and probes, and use it at trials. Decode and report argmax on the original graph.
- On every fifth selection update, test scales 1, 1/2, 1/4 and 1/8. Require relaxed improvement greater than 1e-7. Prefer the valid eligible graph with minimum argmax loss, breaking ties by earlier scale. Fall back to the first improving trial if none is valid. If no scale improves, continue ordinary backtracking. Reuse hard scores of identical graphs within each step. No extra curvature builds.

Compare best valid hard loss on visited states including the founder, gain over founder, distinct valid SMILES, endpoint validity and absolute hard minus **original** T=1 relaxed loss. Each step logs trials, accepted moves, gradient norm, scorer calls and elapsed seconds. Selection gets extra forward evaluations. Keep compute costs visible and exclude rejected candidates from best-visited statistics. Do not pool raw losses across scorers or infer robustness from three selected starts.

## DTU submission on 4 December 2026

| Case | Job | Limit | Requires |
|---|---|---|---|
| Stage pinned Base weights, CPU | 30583423 | 25 min | Both SHA-256 checks |
| Trace portable main scorer, CPU | 30583497 | 10 min | Assets |
| Base replay and one accepted rank-16 bond update | 30583441 | 45 min | Assets |
| Tiny retrospective replay only | 30583442 | 20 min | Archived cache |
| Base seed 17 | 30583443 | 6 h | Base pilot success |
| Base seed 18 | 30583444 | 6 h | Base pilot success |
| Base seed 29 | 30583445 | 6 h | Base pilot success |

One exclusive 32 GB V100 per GPU job. Scheduler limits exclude queue time. Each GPU launch checks a 3.5 GiB Work3 reserve plus 64 MiB for output. The [pinned assets](https://huggingface.co/nickrb/protenij/tree/81a257b61a82a17c41a7c20638460c04c29d97ad) use a separate home cache. The legacy worker selects and authenticates Base weights in its own process. Context metadata retains the original Tiny provenance. The loaded scorer identity and digest in `contract.json` are authoritative.

The DTU bundle, submission scripts, receipts and logs are in `~/dbmol-control/protenix-basegap-20261204a`. The manifest SHA-256 is `75e61c9d73c784788a40388ef41034dbeb0b551de6ff0626f044d82e9db511ba`. Output is under `/work3/s234818/mosaic/runs/20261204-base-gap-01`. Check `finished.json` and job status before using results. Never restart an existing job to switch models.

Run `python summarize_base_gap.py /path/to/20261204-base-gap-01` on completed outputs. Channel contributions average the incremental loss change over all six orders of hardening. They sum to the signed hard minus relaxed gap per state. The script also reports absolute magnitudes so opposite signs across states do not cancel. Update timings and logical evaluation counts exclude setup and founder scoring.

## Preflight outcome

Both Base asset hashes passed. CPU job 30583497 lacked `mosaic.common` in its partial upload. Retry 30583513 used the full package from main commit b6af743 and completed. It loaded actual Base weights and traced a scalar float32 loss with (25, 6) atom and (300, 5) bond derivatives on the portable BRD4 context. Shape tracing does not establish numerical accuracy, GPU memory fit or performance of the research decoder. The GPU pilot remains the release gate. The portable CPU smoke test, 24 configuration checks and two synthetic gap tests passed.
