# 20261203T100206Z-vae-prior-affinity-ipae-01

Extend the BRD4 prior-sample comparison with Boltz-2 predicted affinity and
Protenix-Tiny interfacial PAE. Score the same 1,000 dockable prior draws,
neutral JQ1 and the dockable optimized molecules above 0.40 logged atom contact
from the [highlighted comparison](../20261203T095637Z-vae-vina-highlights-over-04-01/README.md).
Keep the original molecule IDs and use the exact Vina-input identities.

Use the official Boltz-2 2.2.1 predictor in an independent Python 3.12
and CUDA PyTorch runtime in authorized DTU work storage. The setup job only
stages dependencies, CCD and model weights. Score the 3MXF BRD4 chain A as a
single sequence without submitting it to an external MSA service.

Protenix-Tiny uses raw argmax graphs, 20 diffusion steps, one sample and seed
1717, matching the prior protein-frame PAE diagnostic. iPAE is the mean
expected PAE from valid BRD4 pocket-residue frames to the ligand atom tokens.

The final analysis will join affinity and iPAE to Vina and both contact
probabilities and build a five-metric pair plot with diagonal histograms.

Commands run from the DTU HPC checkout root. The following setup is
account-bound to the allocated run's authorized work storage:

```bash
bsub -q hpc -J mosaic-boltz-runtime -W 0:30 -n 2 -R 'rusage[mem=4GB]' -o 'results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/runtime.%J.out' -e 'results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/runtime.%J.err' bash 'results/releases/20261203T100206Z-vae-prior-affinity-ipae-01-source/experiments/brd4/vae-prior-vina-contact/hpc/stage_boltz_runtime.sh' '/work3/s235058/mosaic/boltz2-2.2.1-cu124-20261203T100206Z-vae-prior-affinity-ipae-01'
```

Preparation copied the runtime script and documented the scoring protocol.
No experiment ran during preparation.

Runtime staging job 30564313 was submitted at 2026-12-03T10:02:59Z.

## Scoring and collection entry point

Run `bash results/releases/20261203T100206Z-vae-prior-affinity-ipae-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_score_matrix.sh inputs` to prepare 51 groups of up to 20 molecules.
The affinity worker uses three recycles, one 100-step structure sample, and
three 100-step affinity samples. Disable optional CUDA kernels for this runtime.
The quantitative output is Boltz-2's predicted log10(IC50 relative to 1 µM).
The companion binder probability is retained in the CSV.
Use the worker modes `ipae GROUP` and `affinity GROUP` on GPU allocations
and `matrix` on a CPU allocation after both groups of scores are present.
The exact scheduler submissions and asset and source hashes live under
`results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/`. The final outputs are `all-scores.csv` and `score-matrix.png`.

## Pilot submissions

At 2026-12-03T10:06:50Z input job 30564379, iPAE pilot 30564381 and affinity pilot 30564382 were accepted. Both pilot groups include JQ1, the sole qualifying optimized molecule and the first 18 prior samples.

## iPAE batch

The replacement pilot ran successfully and produced 20 iPAE scores. The remaining 50 groups were submitted as V100 array 30564476 at 2026-12-03T10:15:09Z. Runtime setup job 30564313 finished and recorded the Boltz weights and package hashes.

```bash
bsub -q gpuv100 -J 'mosaic-score-ipae[2-51]%8' -W 0:08 -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=8GB]' -o 'results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/ipae.%J.%I.out' -e 'results/brd4/vae-prior-vina-contact/20261203T100206Z-vae-prior-affinity-ipae-01/ipae.%J.%I.err' bash 'results/releases/20261203T100206Z-vae-prior-affinity-ipae-01-source/experiments/brd4/vae-prior-vina-contact/hpc/run_score_matrix.sh' ipae
```

## Affinity batch and matrix

The same 20 pilot molecules have Boltz affinity and Protenix iPAE. A100 array 30564537 and dependent CPU matrix job 30564538 were accepted at 2026-12-03T10:20:04Z.

Job <30564539> is submitted to queue <gpua100>.
Job <30564540> is submitted to queue <hpc>.

## Completion and handoff

The replacement collector 30564772 ran from 22:49:52 to 22:50:05 Copenhagen
time on 3 December 2026 and produced 1,002 matched rows. The 1,000 prior samples,
JQ1 and the sole qualifying optimized molecule each have Boltz affinity and
Protenix iPAE. Per-worker start and finish times are in scheduler-terminal.txt.

On 4 December 2026, the score-matrix PNG and complete CSV were copied to the
local results folder with matching SHA-256 digests. No experiment was rerun.
