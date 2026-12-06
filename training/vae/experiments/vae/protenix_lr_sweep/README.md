# Protenix learning-rate sweep

Does the loss decrease in many small steps, or do a few jumps account for most of the improvement? Compare ten log-spaced learning rates from 0.01 to 100 for 500 updates each from one shared seed. This is an exploratory single-seed experiment with a frozen VAE and frozen Protenix BRD4/JQ1 contact scorer.

The [configuration](config.json) uses seed 17, 25 fixed atom slots, temperature 1, chemistry weight 1, and zero injected noise. A common latent displacement limit of 10 bounds extreme steps. The report shows cap frequency, contact and total loss, all signed changes, the share of cumulative decreases from the five largest drops, and detached repair-target switches. The rates use the existing direct latent SGD update without a descent gate.

DTU job **30389410** uses one A40 allocation with four CPU slots and a 2 h 30 min limit. It pins VAE checkpoint **633116**, SHA-256 `f7c90b933325b972480c8fa44352f0f8329f080f27b693990a86c19a972d6f21`. The seed-17 starting graph passed the local fixed-slot validity check. The source capsule uses the wider-attention training source and the existing frozen Protenix runner. The trained VAE leaves this experiment unchanged.

The allocation runs the ten arms into `~/dbmol-control/protenix-vae-lr-sweep-20261126a/run/`, then writes `index.html` and `summary.json`. Keep the per-arm metric histories for any follow-up. A saved run can regenerate the report with `python -m experiments.vae.protenix_lr_sweep.report --run RUN_DIR --output NEW_REPORT.html --molecules`. Molecule playback reads the saved argmax labels for every step and preserves invalid graphs. The renderer also accepts a partial run directory.
