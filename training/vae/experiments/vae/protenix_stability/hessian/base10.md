# Ten matched Protenix Base and Tiny starts

## Active submission on 6 December 2026

DTU accepted seed 1 as `30612132[1]` and the other seeds as `30612133[2-10]%8` after the previous pilot stopped at the storage check before scoring. The remaining seeds require a successful first-seed audit. All earlier submission IDs below are historical. The v2 output path, seeds, methods and source manifest are unchanged.

New logs, receipts and pilot approval live under `/work3/s234818/mosaic/cohort-retry-20261206a/brd4-base10x60-v2` to limit home-directory writes. Each launch checks for 3.5 GiB of reserve plus 256 MiB for both studies. The local v2 folder includes `dec06-pilot.receipt.json` and `dec06-array.receipt.json`.

## Earlier retry on 5 December 2026

The v1 pilot failed before scoring because the launch command omitted the required plan SHA-256. DTU prohibits user changes to dependencies. After verifying replacement submissions, we cancelled the permanently blocked v1 array. The earlier pilot was `30594248[1]` and the dependent array is `30594249[2-10]%8`. Use `brd4-base10x60-v2` for the control, local and Work3 paths in place of v1. Receipts are `pilot.receipt.json` and `array.receipt.json`. New manifest SHA-256 is `965c23370acfba4c7deb550ad562e0a84164e5916b222961cfc31eccfd0cf981`. Only the launcher and worker checksum handling changed in the bundle. Original settings and pilot checks are unchanged. The v1 submissions below are historical.

DTU accepted `30583717[1]` and `30583718[2-10]%8` on 4 December 2026. Each slot requests an exclusive 32 GB V100 for up to four hours. The first counts toward the ten. The other nine require its successful audit of 60 updates, nonzero movement, probe counts, safeguards, Base identity and clean shutdown. They verify the pilot evidence hash before starting. Neither submission changes or depends on the Tiny campaign or the separate bond study.

The Base comparison uses the first ten slots of the [Tiny cohort](cohort.md), selected before outcomes. Slot i uses the first valid standard normal draw in the 256-seed block starting at 10000 + 256(i−1). The actual initialization seed is recorded when the task starts. Match the seed, 25 occupied slots, founder SMILES and exact latent bytes before comparing each pair. Distinct seeds do not guarantee distinct SMILES.

Run only damped block Krylov Newton on `protenix_base_default_v1.0.0`. Retain the sealed Tiny optimizer, decoder 633116, BRD4 pocket, key 17, temperature 1, rank 16, difference spacing ±0.0025, learning rate 328.47411, gradient cap 1, adaptive displacement cap 0.5 and at most eight backtracking halvings. No cooling, bond modification, repair, Vina or argmax selection. The four-probe groups execute serially on Base to limit device memory. Tiny vectorizes four. Rates are fixed across scorers and have not been tuned independently.

Compare change in relaxed loss from each model's own founder by attempted update, best valid argmax gain, endpoint validity, hard minus soft gap, accepted moves, clipping and step lengths. Include the founder in best-visited statistics. Scorer calibration and GPU batching may differ. Report missing pairs.

Prepare with `python prepare_base10.py TINY_CONTROL NEW_CONTROL BASE_CACHE`. The worker authenticates the frozen cache and logs the full scorer identity. The manifest SHA-256 is `4cad02e6f67aefd764017cc3de08ad465fb6f8fad32719f9013560e6a5d95020`. Receipts, submission script and bundle are in `~/dbmol-control/brd4-base10x60-v1` on DTU and `~/mosaic-artifacts/brd4-base10x60-v1` locally. The Work3 launch guard requires 3.5 GiB reserve plus 20 MiB. Outputs are `/work3/s234818/mosaic/runs/brd4-base10x60-v1/slot-NNN/triplet.json.gz`. The legacy filename contains only the Newton arm.
