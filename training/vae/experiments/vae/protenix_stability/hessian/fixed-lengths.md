# Fixed latent step lengths and relaxed-loss stability

All five elements were canceled in the queue with zero committed updates. The [proportional learning-rate sweep](proportional-rates.md) supersedes this design.

DTU array `30422511[1–5]` compares the safeguarded full-Hessian direction with the negative gradient at five fixed latent L2 distances. Each pair starts from the same seed-17 saved 256-dimensional latent with frozen VAE checkpoint 633116, frozen Protenix-Tiny, a fixed BRD4 pocket, 25 occupied ligand slots, temperature 1 and zero noise. Both arms follow their own centers. Each element requests one exclusive V100 with 32 GB for up to 22 hours and performs 200 paired updates.

| Array index | Latent L2 per update | Total path after 200 updates |
| ---: | ---: | ---: |
| 1 | 0.001 | 0.2 |
| 2 | 0.01 | 2 |
| 3 | 0.05 | 10 |
| 4 | 0.20 | 40 |
| 5 | 0.75 | 150 |

The archived learning-rate sweep observed relaxed-loss rises of 0.01228 at displacement 0.0428 and 0.17357 at displacement 0.716. Its LR 4.64159 calibration put a gradient-clipped mean step near 0.145 and a radius-capped mean near 0.216. The two smallest levels also overlap the previous same-center direction tests. Historical values come from `~/mosaic-artifacts/protenix-vae-lr-sweep-20261126a/{spike-analysis,step-clipping-calibration}.md` on the workstation.

## Update and readout

Each Hessian uses 512 fresh native latent-gradient evaluations at coordinate offsets ±0.0025. We use the same symmetrization, diagonal shift and radius 0.5 for solving the direction at every level, then rescale the resulting direction to the experimental length. The largest level therefore extrapolates the direction beyond its solve radius. The gradient control takes the negative native contact gradient normalized to the same length. Its effective scalar learning rate is the requested length divided by the current gradient norm.

Both updates use the relaxed contact objective alone and keep every finite scored move, including uphill moves and crossings of hard-graph validity boundaries. This makes instability observable on the committed trajectory. FP32 endpoint displacements are checked against their target and each other within 0.5% before the joint record is published. An undefined direction or a scoring failure stops that element explicitly. There is no adaptive shrinkage. Compare final and minimum loss with the frequency of rises greater than 0.01, largest single-step rise, and mean absolute loss change over equal iteration counts. One founder supports a within-trajectory comparison.

The budget is 516 native calls per pair iteration, including two centers, 512 Hessian probes, and two endpoints. Each element also uses two founder checks per worker start. The raw matrix, gradient, direction, spectrum, and probe offsets and losses are saved under the job segment. The report's **Step sweep** section tracks committed pairs and exports per-step CSV data. [Runner](fixed_length.py) · [Launch script](run_fixed.sh)

## Evidence

- Launch, checksums, capacity and submission receipt on DTU in `~/dbmol-control/protenix-vae-fixedl2-20261127a/`.
- Trajectories in `/work3/s234818/mosaic/runs/20261127-vae-fixedl2-01/level-{1..5}/pairs/step-*.json`.
- Local launch files and receipt in `C:/Users/nikol/mosaic-artifacts/protenix-vae-fixedl2-20261127a/`. The [interactive report](http://127.0.0.1:8796/#fixed-sweep) collects the five trajectories with **Refresh from DTU**.
