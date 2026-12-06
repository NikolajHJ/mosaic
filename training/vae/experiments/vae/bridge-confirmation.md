# Single-decoder and fallback validity confirmation

DTU accepted the first stage on 2026-12-04. The study directory is
`/work3/s234818/mosaic/coordinated-bridge-confirmation-20261204a`.
The source archive SHA-256 is
`b45fc2f44ae94e0b3200419269dfa595c08ea868a67f370bda02b7381d118378`.
The submission script pins checkpoint hashes and records each scheduler command.

| Job | Task |
|---|---|
| 30580787 | Evaluate the frozen control, wide64 and degree checkpoints on 50,000 new Gaussian latents |
| 30580788 | Continue the control for 1,500 updates |
| 30580789 | Same continuation plus bridge supervision at 0.01 |
| 30580790 | Same continuation plus bridge supervision at 0.03 |
| 30580791 | After the three runs complete, select one challenger and queue the repeats and holdout |

## What counts as valid

Each [raw decode](../../src/latentmol/representation.py) takes the argmax of
the atom, charge and symmetric bond logits, masking padding and self-edges.
The [checker](../../src/latentmol/chemistry.py) sanitizes with RDKit, requires
one connected component and rejects radicals. Canonical SMILES identify the
valid products. RDKit can normalize the chemical representation during
sanitization. The score counts all attempted latents in the denominator.

The two- and three-model fallback checks complete graphs in the fixed order
control, wide64, degree. It returns the first valid graph for that latent.
If every model fails, the draw counts as a failure, with the control's
reason and size in the fallback file. Individual files retain every model's
status. Size bins for successes use the selected graph's atom count.
Selection adds an inference step. All three share the coordinated decoder
architecture and have different learned parameters.

## Training and confirmation

The [continuations](bridge_confirmation.py) restore the same control
checkpoint at update 650422, optimizer state and real-data cursor. The encoder
is frozen. The common aromatic bank and selective reference are initialized
at the shared parent. Each arm retains the original joint margin on the first
16 priors, projection, reconstruction and motif terms.

The [extra loss](../../src/latentmol/guidance/bridge_supervision.py)
examines the next 64 of the same 240 fresh priors in evaluation mode.
For disconnected graphs it tests up to eight single edges with available
capacity, ordered by logit cost. It supervises the first edge yielding a
connected, chemically valid graph. A 0.5 logit margin is averaged over
accepted graphs. Other rows receive zero extra loss. This target search runs
only during training.

Fixed evaluation uses 8,192 draws and 2,048 PubChem validation rows at
updates 0, 256, 512, 1,000 and 1,500. The
[callback](submit_bridge_confirmation.py) uses fixed-panel endpoint validity
to select the better of the two bridge arms, breaking ties by exact
reconstruction and then the weaker weight. It repeats the challenger and
control twice even if the control wins the screen. Only dropout, posterior
noise and fresh training priors vary between the repeats. The real-data
order and motif bank stay paired. The follow-up holdout waits for all four
repeats and reports all three seed pairs on the same 50,000 new latents.

Evaluation seeds are 26120421 (fixed), 26120422 (endpoint validation),
26120431 (frozen fallback) and 26120441 (single-decoder confirmation).
Reports include the Wilson 95% interval per decoder, paired differences,
failure reasons, counts by size, aromatic/amide yield, diversity and scaffold
counts. The single-decoder target requires a lower bound above 99%.
Review all seeds, reconstruction, motifs and diversity before promotion.
The intervals measure latent sampling uncertainty conditional on each
checkpoint. The protocol makes no automatic production change.

## First seed results, 2026-12-04

All three runs completed 1,500 updates. These are first-failure counts on
the matched fresh panel of 8,192 raw argmax outputs per decoder.

| Arm | Valid | Disconnected | Valence | Aromatic | Exact reconstruction / 2,048 |
|---|---:|---:|---:|---:|---:|
| Control | 7,632 | 212 | 182 | 166 | 1,910 |
| Weak | 7,448 | 53 | 536 | 155 | 1,902 |
| Strong | 7,389 | 39 | 706 | 58 | 1,906 |

Both bridge weights increased valence failures enough to outweigh the
connectivity gains. The fixed panel ranked control first and weak second.
The callback selected weak as the challenger and queued jobs 30586847–30586850
for the paired repeats and 30586851 for the dependent confirmation.
