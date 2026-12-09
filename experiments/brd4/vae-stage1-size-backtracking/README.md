# Stage 1 BRD4 VAE sizing with safeguarded Krylov updates

Compare four atom-sizing policies with the same latent optimizer and
paired random starts. The [parent size sweep](../vae-stage1-variable-size/README.md)
used the earlier Krylov update without backtracking.

## Protocol

Each policy starts from the same three independent standard-normal
latent samples, with seeds 53, 67, and 83. Every arm starts at 25 atoms
and uses learning rate 1 and 100 Stage 1 updates. The objective is
Protenix-Tiny contact probability in BRD4 chain A's JQ1 pocket. The
reference JQ1 defines the pocket and is excluded from scoring.

| Policy | Settings |
| --- | --- |
| Fixed control | 25 atom slots |
| Threshold | Keep slots with absence probability below 0.50, with a two-atom minimum |
| Add/remove | Compare the unchanged slots, the best addition, and the best removal at each latent trial |
| Add/remove with penalty | Same candidates, with 0.001 times the squared difference from 25 atoms |

Krylov uses rank 16, an L2 gradient cap of 1.0, an L2 step cap of
0.5, and backtracking. The acceptance check compares the best proposed
molecule's total loss to the previous molecule's total loss.

## Files and execution

[protocol.yaml](configs/protocol.yaml) fixes the optimizer, policies, and
seeds. [make_configs.py](scripts/make_configs.py) derives all YAML pairs
from the verified parent template. The source release reuses the
[parent array launcher](../vae-stage1-variable-size/hpc/run-array.lsf).
It reads each arm from the release's `configs/vae-size/arms.txt` and runs
the Stage 1 CLI inside its allocated DTU HPC GPU job.

See the [run index](runs/README.md) for the exact commands, release
identity, queue and wall time, results location, and scheduler receipts.
The trace records atom counts, size penalties, and backtracking
diagnostics. The packed variable-size trajectory retains the selected
slots and probabilities per saved state.
