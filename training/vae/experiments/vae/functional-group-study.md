# Functional groups in Gaussian generation

The study targets amides, esters, and carboxylic acids or carboxylates.
It uses the frozen compact VAE and the locked learned aromatic head from
the [bond-group study](learned-ring-study.md). The frozen comparator and
all experimental arms receive paired Gaussian draws. Rates count whole
molecules with each motif, with invalid outputs included in the denominator.
SMARTS for the target motifs come from the earlier training-data audit.

## RunPod pilots

The pilots used a secure A40, seed 26130841, 1,536 Gaussian draws and
384 real inputs. None of the recorded raw graphs receives a repair
after argmax.

### Fit a prior to real encodings

[The prior runner](compact_group_distribution.py) compares a full
covariance moment fit and a small learned flow to Gaussian starts. The
fit sees only compact posterior samples from real training rows with
16–28 heavy atoms. An empirical posterior mixture is a diagnostic
for what local neighborhoods of training encodings contain.

| Start | Valid / 1,536 | Amide | Ester | Acid or carboxylate | Exact fit-bank copies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard Gaussian | 1,528 | 361 | 22 | 1 | 0 |
| Full covariance | 1,510 | 242 | 23 | 0 | 0 |
| Learned flow | 1,493 | 216 | 21 | 0 | 0 |
| Empirical posterior mixture, 1.5× noise | 1,116 | 486 | 109 | 103 | 1,096 |

Real held-out posterior means and stochastic posterior draws each
reconstructed 380/384 exactly. The posterior sample had 242 amides, 44
esters and 24 carboxylates. The held-out panel covers four different
size bands. The mixture gives real local chemistry and almost always
copies its fit bank when valid. The moment fit and flow failed to
recover the relevant generation frequencies and reduced raw validity.

### Learn to restore real masked graphs

[The restoration runner](compact_group_restoration.py) compares
uniform and motif-prioritized masking on the same 3,072 training
graphs over 450 updates per arm. The bond-only head uses the existing
bond correction network. A second pilot extends the output to coupled
bond, atom and charge updates with a fixed set of occupied slots.
The heads receive soft input during training and evaluation. The learned
correction is bounded and gated to the Gaussian generation path.

Both recipes reduced the masked training objective and preserved
380/384 exact held-out reconstructions. The bond-only motif head at
strength 0.35 fell to 1,207/1,536 valid graphs, with 276 amides and
15 esters. The atom/charge/bond version fell to 1,172/1,536 valid graphs,
with 268 amides. Dense corrections learned from synthetically corrupted
real graphs transferred poorly to Gaussian-generated graphs.

### Learn from small edits on actual Gaussian outputs

[The local-edit runner](compact_group_edits.py) proposes categorical
bond changes based on the frozen decoder's logits and graph topology.
The scorer checks either one edit or a pair sharing an atom.
RDKit provides supervised safety and gain labels only while constructing
the fit bank. These labels preserve connectedness, aromatic ring count
and already-present target motifs. The trained scorer proposes at
most one edit group per graph. Its selected bond logits change before
argmax. No chemistry oracle runs to approve individual generated
graphs at inference. The later structural guard uses a conservative
bond-order budget before the scorer and retains all parent connections
and aromatic neighborhoods.

The initial 2,048-draw bank had a valid motif gain in 157 cases,
including 102 potential amide gains, 50 ester gains and nine
carboxylate gains. At threshold 4, the scorer improved the three
counts from 361/22/1 to 428/38/5 on the matched screen. Validity
fell from 1,528 to 1,510, so the first fit was too permissive.
The next fit balanced positive sampling across the three groups and
mined unsafe edits that scored highly. In isolation those changes did
not produce a passing threshold. Most regressions were over-valence
errors and disconnections.

The structural guard retained the score calibration and training
recipe while removing deletion candidates and testing the combined
bond-order change at shared endpoints. It selected threshold 0 on the
1,536-draw screen. That threshold passed on 4,096 independent draws.

| Arm | Valid | Aromatic | Amide | Ester | Acid or carboxylate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen comparator | 4,057 | 3,065 | 1,019 | 43 | 5 |
| Guarded two-edit head | 4,057 | 3,065 | 1,214 | 175 | 18 |

The raw validity rate was 99.05% in both arms. No individual validity
outcome changed. Each arm reconstructed 380/384 held-out graphs
exactly. Distinct nonempty scaffolds increased from 3,814 to 3,836.
There were 1,431 molecules containing three-membered rings compared
with 1,336 in the frozen arm. Of 1,370 changed valid graphs, 152 had a
larger ring count. Those 152 contributed one amide, one ester and no
acid or carboxylate gains. A fixed-connectivity guard is therefore a
follow-up test for removing the additional rings while preserving the
group improvements.

## Receipts

The study uses
`C:/Users/nikol/mosaic-artifacts/vae-functional-groups-20261207a` locally
and `/work3/s234818/mosaic/vae-functional-groups-20261207a` on DTU.
RunPod's first-pilot archive `first-results.tgz` has SHA-256
`0f9f119c165637d48e90cacbd63b09ad247cbe44cc7ea095fbd97322e9790f02`.
The verified `followup-results.tgz` archive has SHA-256
`91f1b3926df6c3453d17446632159f257b45eae7651ce269dd1c52c01b3ca83f`.
The two temporary A40 pods were removed. The estimated cost was
USD 0.37, including the first pod that failed SSH authentication.

| DTU run | Job | What it compares |
| --- | ---: | --- |
| Guarded single edit | 30639507 | Score one categorical bond edit |
| Guarded adjacent pair | 30639506 | Also consider a group of two edits with a shared endpoint |
| Guarded adjacent pair with fixed topology | 30639529 | Change bond order while preserving every connection |

Each allocation uses one L40S, four cores, a 90-minute
wall time, 16,384 fit draws and 4,500 updates. Each threshold is
screened on 8,192 new draws. A passing setting advances to 50,000
fresh draws. Criteria include a 99% screen validity floor, at most
0.1 percentage points of validity loss, at least 98% of the frozen
aromatic yield, no loss in any of the three target counts, a positive
aggregate motif gain and zero exact reconstruction regressions on
the selection panel.
