# Raw argmax validity sweep

The starting checkpoint is update 649910 of the coordinated decoder. It gave
15,352/16,384 valid graphs on the previous held-out prior panel. Of the 1,032
failures, 531 were valence errors, 166 were aromatic failures, and 335 were
disconnected. In 493 of the valence failures, at least one atom already had
too many neighbors if all of its bonds were counted as single.

All arms restore the same AdamW state, minibatch cursor and RNGs. The encoder
stays frozen, and the 240 real/240 random batch, shared motif objectives and
occupancy/conditional terms remain in place. Training draws fresh priors.
The evaluation panels are seeded separately from training and the original audit.

| Arm | Change to the control |
|---|---|
| `control` | Joint bond-repair margin on 16 priors with training-mode dropout. |
| `eval16` | Use eval-mode logits for the same 16-prior supervision. |
| `wide64` | Use the first 64 fresh priors, pooling all accepted targets. |
| `balanced` | Use 64 priors and separate means for valence, connectivity and aromatic repairs. |
| `degree` | Balanced supervision plus pressure on excess occupied neighbors at valence-failing atoms. |
| `orders` | Balanced supervision plus a bond-order budget to also reach failures involving multiple bonds. |
| `retention` | Balanced supervision with priority for verified bridges from the frozen starting decoder. |
| `no_projection` | Balanced supervision with the old approximate projection loss weight set to zero. |

Every repair target must sanitize and produce a single component. The
separate family means split the existing margin weight of 0.1 with relative
weights of 0.50 valence, 0.30 connectivity, 0.20 aromatic and 0.10 other for
families present in the update. The two capacity arms add a 0.02 penalty on
confirmed valence failures. They use detached atom identities, charges,
occupancy and hard edge masks. Aromatic bonds count as one in this lower
bound. The bridge arm verifies endpoint labels and reruns the full graph check.

Evaluate at 0, 256 and 512 updates on 8,192 fixed Gaussian draws and 2,048
held-out real molecules. Use a second matched set of 8,192 fresh Gaussian
draws at the endpoint. Score the direct argmax in eval mode. Track paired
validity transitions, RDKit failure types, disconnected graphs, exact
graph reconstruction, capacity pileup, valid diversity, aromatic rings and
amides per attempted draw. The same saved outputs support comparisons of
which failure types regress. The sweep reports quality regressions across the
common 512-update horizon. Numerical, checkpoint integrity and CUDA ownership
checks remain active.

From the sealed experiment root:

```bash
PYTHONPATH="$PWD:$PWD/src" python -m experiments.vae.coordinated_validity_report /path/to/sweep
```

## Submission

The eight arms were accepted by DTU LSF on 2026-12-03. Each requests a
32 GiB V100, four CPU cores and up to five hours. The corresponding job IDs
are 30576633 through 30576640 in table order. The run root is
`/work3/s234818/mosaic/coordinated-validity-sweep-20261203a`.

The local checks covered gradient direction, bridge verification,
family weighting, chunk replay, checkpoint restore and attention expansion.
In a CPU smoke replay from the actual checkpoint, 61 of 64 fresh latents
decoded to valid graphs. Both valence failures and the one disconnected
graph produced verified targets, and replay reached the decoder parameters
with finite gradients. That smoke replay measures target availability.

A separate CPU replay used the 192 valence failures in the previous audit.
The approximate projection produced 168 connected, valid graphs. The other
24 had 17 residual valence failures, five disconnections after sanitization
and two Kekulé failures. The old projection made zero edits in 16 of the 192
graphs. None of those 16 had an aromatic bond at the flagged valence site.
The verified joint search found a valid training target for all 192.
One graph had different labels on the same edited edge. These are replay
counts on frozen predictions. The matched jobs measure what training does
to fresh raw argmax predictions.

## Results on 2026-12-04

All eight launch receipts show exit code zero, and every arm reached
update 650422 after 512 updates. The common fixed panel started at
7,707/8,192 valid, with 267 valence errors, 150 disconnections and 68
aromatic failures. The table uses the **fresh endpoint** panel.

| Arm | Valid / 8,192 | Valence | Disconnected | Aromatic failures | Exact recon / 2,048 | Aromatic graphs / 8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Wide 64 | 7,867 | 158 | 102 | 65 | 1,922 | 80 |
| No old projection | 7,856 | 154 | 128 | 54 | 1,921 | 75 |
| Control | 7,852 | 44 | 228 | 68 | 1,923 | 159 |
| Eval mode, 16 | 7,829 | 165 | 147 | 51 | 1,924 | 121 |
| Excess-neighbor penalty | 7,759 | 46 | 227 | 160 | 1,920 | 301 |
| Balanced repair | 7,697 | 93 | 227 | 175 | 1,919 | 228 |
| Bridge retention | 7,692 | 53 | 398 | 49 | 1,937 | 105 |
| Bond-order penalty | 7,047 | 267 | 836 | 42 | 1,932 | 81 |

Wide 64 gained 259 valid graphs and lost 244 relative to control at the same
latent coordinates. Its 15-graph net gain is small given the number of
discordant pairs. The fixed panel also ranked wide 64 above control at the
endpoint, with 7,872 versus 7,823 valid. The control reduced valence errors
from 267 to 57 on the fixed panel, while disconnections rose from 150 to
243. On the fresh panel, the neighbor penalty reduced valence errors from
93 to 46 relative to the balanced arm. It still had 160 aromatic failures,
compared with 68 in the control, and stayed below the control on total
validity. All valid graphs in each fresh panel were distinct and no graph
hit the 50-slot cap.
