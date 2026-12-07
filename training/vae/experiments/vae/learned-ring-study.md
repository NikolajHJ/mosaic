# Learned bond groups for the compact VAE

The 7 December study sets **greater than 40% valid raw argmax aromatic
molecules** as the new minimum. Raw validity and exact reconstruction are
measured separately, with the frozen compact VAE as the reconstruction
reference. The [whole-ring study](compact-aromatic-yield-study.md) gives
the previous, chemistry-shortlisted control.

Raw argmax here means argmax of the final decoder logits. The learned
head can change those logits before argmax. RDKit checks and records the
resulting hard graph, and no search repairs or filters it after argmax.

## What the model learns

- The [proposal head](../../src/latentmol/models/learned_group.py) learns
  from observed edit outcomes which atoms are promising starts and which
  decoded bonds are worth grouping. Beam search expands simple paths
  along the frozen decoder's current graph. The walk budget permits
  three to eight atoms. Atomic elements, charges, degrees, and edge
  categories are inputs to the scorer. The path search has no
  element-specific or degree-specific shortlist.
- A second head scores the safety and aromatic gain of a full proposal.
  The selected group gets one shared bond margin before the final
  argmax. Closing the path and changing its perimeter to aromatic bonds
  are explicit operations in this experiment. Path selection is discrete.
  Gradients propagate through the selected proposal's
  score and bond logits.
- One arm uses only the neural scores. One also requires training
  evidence for similar local environments. That support consists of
  empirical counts of tested configurations and adverse outcomes. It
  is learned from the bank. Chemistry checks label examples during
  training. Training labels also treat edits that remove existing amides
  or alter formal charge as unsafe. The evaluation retains every raw
  argmax, including failures. The frozen generator still includes its
  existing aromatic and amide heads.
- Initial examples use generic exploratory walks on frozen Gaussian
  outputs. A second recipe also learns to restore masked aromatic
  structures observed in real training molecules. A third draws hard
  cases from its own beam and then adapts the scorer with those new
  outcomes and richer one- and two-hop context. These variants share the
  same [runner](compact_learned_ring.py).

Selecting a variable-length subset of the input slots follows the general
motivation of [pointer networks](https://arxiv.org/abs/1506.03134). The
implemented proposal search ranks graph walks and scores their whole-group
edits. Research next steps include learning the edit itself and allowing
branched groups through the same prediction interface.

## Controls and receipts

Each screen arm sees the same Gaussian points and real graphs as its
control. SHA-256-pinned weights are locked for confirmations. Screening
draws are kept separate from the 50,000-draw confirmation. Exact graph
reconstruction uses the same canonical holdout and tracks per-input
gains and regressions. Training examples use separate seeds and the
real-molecule training split. Scaffold and motif measurements use the
same report code as the earlier study.

| Study | DTU job | What it checks |
| --- | --- | --- |
| Latent-tail ablation | 30637757 | Setup and paired effects of zeroing six coordinates |
| Self-discovery screen | 30637856 | Larger from-scratch graph-walk fit using frozen generated inputs |
| Locked RunPod head | 30637932 | Replay the frozen supported 0.55 setting and check 50,000 fresh draws |
| Locked denoising head and 250 coordinates | 30638101 | Check a second head on fresh draws and compare full versus zero-padded input |
| Locked neural-only head | 30638122 | Confirm two edit rates on 50,000 fresh draws with the support table removed |
| Independent enriched training | 30638241 | Refit from a new seed with real masking, wider search and hard-negative mining. This replaced pending A40 job 30638125 after it was confirmed terminated. |
| Extra random walks control | 30638175 | Match the mined fit's Gaussian seeds, context, update budget and path budget with random walks for adaptation |
| Neural-only 250-coordinate comparison | 30638223 | Compare both locked neural settings with a 250-coordinate input on a second seed |
| Matched real-restoration priority | 30638258 | Reserve 65% of the positive-sampling slots for verified real restorations and compare against 30638241 |

The DTU release root is
`/work3/s234818/mosaic/vae-learned-edits-20261207a`.
The local artifact directory is
`C:/Users/nikol/mosaic-artifacts/vae-learned-edits-20261207a`.
The saved RunPod head's SHA-256 is
`2221cf3fc29679c97aa6c4cb02d688198ca617c48ae1b46f1a53b45a939dff5e`.
The temporary A6000 was removed after approximately 13 minutes. The
estimated compute cost was USD 0.15.
At the end of the session, the additional denoising-head evaluation
30638101 was still eligible and waiting for an A40.

## First RunPod screen

The first neural head was trained on 3,072 Gaussian examples, with 20
unrestricted graph walks attempted per input. The verified control uses
the earlier carbon scorer. Of 4,096 screening draws, the supported
0.55 arm produced 2,254 aromatics (55.03%) and 4,057 valid outputs
(99.05%). The earlier scorer produced 2,124 aromatics and 4,059 valid
outputs. The learned arm produced 2,065 distinct aromatic scaffolds
and 982 amide molecules, compared with 1,038 amides from the joint
control. All 503 exact matches on 512 held-out graphs were preserved.

The ordinary neural score at the 0.45 setting produced 1,645 aromatics
and 3,926 valid outputs. Most new failures were Kekulization errors.
With training support, the 0.55 arm introduced two validity regressions.
On newly aromatic outputs, the final graph contained aromatic rings
of sizes three, four, five and six. This broadens the learned output
space. The corresponding shape and motif shifts remain part of the
evaluation, including the reduction in amide yield.

The verified archive `cloud-learned-smoke.tgz` has SHA-256
`c49104c12d38c73bfd5982da82a19902f3890b0bec7a2947308c335f94f3dd04`.

## Real-molecule denoising on RunPod

The matched two-round models saw the same Gaussian bank. The denoising
arm also saw 2,800 examples of masked rings from real training molecules.
Both arms excluded invalid parent graphs from the edit-safety labels.

| Arm on the same 4,096 draws | Aromatic | Valid | Amide | Exact / 512 |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint control | 232 | 4,059 | 1,038 | 503 |
| Gaussian only, supported 0.55 | 2,187 | 4,059 | 979 | 503 |
| Gaussian only, supported 0.65 | 2,582 | 4,059 | 976 | 503 |
| Gaussian and real motif masking, supported 0.55 | 2,230 | 4,059 | 1,035 | 503 |
| Gaussian and real motif masking, supported 0.65 | 2,509 | 4,055 | 1,034 | 503 |

Real motif masking preserved nearly all of the amide yield. The 0.55
setting exceeded 40% with the joint control's exact reconstruction
and validity counts. It advanced to the locked 50,000-draw comparison.
The matched archive `cloud-denoise-smoke.tgz` has SHA-256
`fe584fed76b0d9a691022f7a5322dcb658bca5b34e062445cc62ed0645e7aa37`.

## Neural proposal scores trained on their own difficult cases

The enriched head added two rounds of residual exchange between group
members and one- and two-hop graph context. The first fit used 3,072
generated graphs. The second incorporated the proposals that its own beam
ranked highly on 2,304 additional generated graphs, including proposals
that failed the training chemistry check. The replay used a fresh panel
of 4,096 Gaussian draws and no empirical support table at inference.

| Arm on the same 4,096 draws | Aromatic | Valid | Amide | Exact / 512 |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint control | 232 | 4,059 | 1,038 | 503 |
| Neural, 0.55 calibration coverage | 2,253 | 4,058 | 1,037 | 503 |
| Neural, 0.75 calibration coverage | 2,932 | 4,057 | 1,036 | 503 |

This pilot changed the context features and the training exposure
together. It does not isolate a contribution from either change. The
coverage setting determines a threshold on a separate calibration panel.
It is not a target aromatic yield.

The neural-only export has SHA-256
`4f5b06d8d6c54fcb99ee89d0f2e58863b14c0c321f37c22f1ead0ca362c358b8`.
It contains only learned parameters, constructor settings and the two
locked thresholds. A local smoke passed on six Gaussian starts
with matching restored logits on six slot permutations, 31 changed
undirected aromatic logits and a finite nonzero latent gradient norm
of 18.72 for the selected bond-logit objective. Selection can change
discretely when the search ranking changes.

## Locked support-table confirmation on DTU

| Arm on the same 50,000 draws | Aromatic | Valid | Amide | Exact / 7,765 |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint control | 2,869 | 49,580 | 12,712 | 7,657 |
| Earlier verified ring scorer | 26,200 | 49,589 | 12,689 | 7,657 |
| Learned scorer with support, 0.55 | 27,631 | 49,544 | 12,045 | 7,657 |

The supported scorer gave 55.26% aromatic yield and 99.09% raw validity
(95% Wilson interval 99.001% to 99.168%). It fixed six failures and
introduced 42 relative to the joint control. The dominant new error was
Kekulization. Aromatic scaffold count rose from 21,254 under the earlier
verified scorer to 23,945. Amide yield fell by 1.33 percentage points
relative to the joint control.

The bundle `locked-cloud-walks-results.tgz` has SHA-256
`4acf80aff75ba0ba011d1e9d268bb0a5a1378f895dd802161ca3438d926cc3fd`.

The simpler independent self-discovery screen did not meet both gates.
Its neural 0.55 arm produced 4,119 aromatics on 8,192 draws (50.28%)
and 7,901 valid outputs (96.45%). The support-table arm reduced the
validity gap and reached only 1,554 aromatics (18.97%). This establishes
that a wider training bank of exploratory walks alone was insufficient
in the tested configuration. The paired adaptation control is designed
to assess whether the way difficult proposals are sampled explains the
improvement in the richer head.

The self-discovery archive `self-discovery-screen-results.tgz` has
SHA-256 `2fddbfee77e6e19e28dbb2e45ef32a50b0f4e89d42bc799a0c69ff6dff2c9250`.

The extra random-walk control used the same enriched architecture,
Gaussian draws, update count and candidate budget as the mined pilot.
It reached 2,919 aromatics, 4,053 valid graphs and 1,031 amides on the
4,096 screening draws at 0.75 coverage. The mined pilot reached 2,932,
4,057 and 1,036, respectively. The 0.55 coverage arms produced 2,208,
4,054 and 1,032 with random-walk adaptation versus 2,253, 4,058 and
1,037 with mined examples. This suggests that richer graph context
and a second fit explain much of the gain. This control is a single
matched seed, with the fits run on different GPUs, so small
discordances in validity and amide yield are provisional.
The control bundle `matched-random-walks-results.tgz` has SHA-256
`c86a88499bd7b1ab32866cf18f832a2b7fb0690441529ae810aca00b20b84e89`.

## Locked neural-only confirmation on DTU

| Arm on the same 50,000 draws | Aromatic | Valid | Amide | Exact / 7,765 |
| --- | ---: | ---: | ---: | ---: |
| Frozen joint control | 2,869 | 49,580 | 12,712 | 7,657 |
| Earlier verified ring scorer | 26,200 | 49,589 | 12,689 | 7,657 |
| Neural, 0.55 calibration coverage | 27,640 | 49,558 | 12,687 | 7,657 |
| Neural, 0.75 calibration coverage | 35,776 | 49,544 | 12,666 | 7,657 |

The higher-coverage arm yielded 71.55% aromatics, 99.09% raw validity
(95% Wilson interval 99.001% to 99.168%) and 31,731 distinct aromatic
scaffolds. The frozen control's amide yield changed from 25.42% to
25.33%. The arm fixed two failures and introduced 38 relative to the
joint control. Kekulization explained most of the new failures.
Ether yield changed from 65.24% to 57.80%. Urea, cyclic urea, ester,
nitrile and sulfonamide counts each moved by at most nine draws.

The learned proposals substantially shifted ring composition. Among
the first 4,096 saved graphs, the higher-coverage arm had 2,916 molecules
with at least one fully aromatic ring in RDKit's symmetrized ring set.
244 of those molecules contained a three- or four-membered aromatic
ring. There were 2,536 five-membered aromatic rings and 350 six-membered
ones. The old scorer had 74 and 2,194, respectively. Removing every
molecule with an uncommon aromatic ring size still leaves 2,672 of the
4,096 draws (65.23%). The yield is real on this assay, and the ring-size
and heteroatom distributions still need attention. The full panel's
heteroaromatic SMARTS reports molecules with at least one aromatic
heteroatom. That annotation and the fully aromatic ring count are
separate measures and can disagree in fused ring systems.

The five-membered aromatic rings on the higher-coverage arm most often
had one nitrogen (1,154 rings) or one oxygen (807 rings). Six-membered
all-carbon aromatic rings numbered 151, compared with 147 in the joint
control. In a separate stratified audit, each 1,024-molecule held-out
group (11–20 or 21–30 heavy atoms) had more than twice as many six-
as five-membered aromatic rings. The learned head finds more candidate
groups, and the most permissive setting mainly expands heteroaromatic
chemistry. See `ring-family-audit.json` and `motif-totals.json`.

The bundle `locked-neural-walks-results.tgz` has SHA-256
`14ca3ab256e460676d06b86081bea06c1b5f7bc97029aa79484624d47612d42a`.
The separate ring-size results are in `aromatic-ring-size-audit.json`.

The real-restoration priority arm changes which already verified training
targets are sampled. Both arms use the same source molecules, walks,
candidate budgets, architecture, optimizer and update counts. The priority
arm reserves 65% of the 128 biased positive slots per step for restoring
a masked aromatic group that was present in a real molecule. The uniform
384 sampled candidates per step remain in both arms. This tests whether
more exposure to the distribution of observed aromatics improves the
generated ring distribution without a size-specific rule. The CPU
smoke completed both fits and the saved-panel evaluation.

On the matched 8,192-draw screen, the uniform denoising arm yielded
6,085 aromatic, 8,117 valid and 2,058 amide-containing molecules.
The priority arm produced 6,113, 8,118 and 2,058, respectively.
The same ring-family audit counted 502 versus 834 six-membered rings
and 416 versus 682 molecules with carbocyclic aromatics. Molecules
with three- or four-membered aromatic rings increased from 76 to 142.
Both arms retained all 2,018 exact reconstructions on 2,048 validation
inputs. These screening results use a separate seed from the first
locked neural checkpoint.

The uniform denoising arm confirmed 37,200 aromatic molecules
(74.40%) on a fresh panel of 50,000, with 33,109 distinct aromatic
scaffolds. It tied its joint control at 49,523 valid outputs, with two
fixes and two regressions. All 7,657 exact reconstructions on the test
set were preserved. Amide count was 12,823 versus 12,846 in the joint
control. The raw-validity estimate was 99.05% with a 95% Wilson
interval from 98.96% to 99.13%.

The bundle `independent-rich-training-results.tgz` has SHA-256
`21c66c8339e038b9caa0119fc4bbec28efc88e02b55a8c2960d049d52a92fb6f`.

The priority arm confirmed 37,489 aromatics (74.98%), 49,519 valid
outputs (99.04%), 12,811 amides and 33,519 distinct aromatic scaffolds.
All 7,657 exact reconstructions were preserved again. On the same
50,000 draws, the change versus uniform sampling was +0.578 percentage
points for aromatics (paired 95% interval +0.28 to +0.88) and −0.008
points for validity (paired 95% interval −0.019 to +0.003). This
compares output draws conditional on the trained checkpoints. It does
not estimate variation across repeated training seeds. The priority
arm's absolute raw-validity Wilson interval was 98.95% to 99.12%.

The first 4,096 confirmation draws repeated the ring-family shift.
The priority arm generated 419 six-membered rings versus 266, and
336 molecules with carbocyclic aromatic rings versus 222. It reduced
the number of five-membered aromatic rings from 3,022 to 2,869.
The number of molecules containing unusual three- or four-membered
aromatic rings rose from 48 to 90. Five-membered heteroaromatics still
account for much of the yield. The higher-priority recipe is promising
for ring composition, with a tradeoff in unusual ring sizes.

The priority bundle `matched-real-positive-priority-results.tgz` has
SHA-256 `f06da7903ca513a88a12477b9512ead733a02b80f02d587e8472e1391055c03c`.
The 50,000-row paired comparison is `real-priority-paired-difference.json`.
Both exports omit the support table and store the selected threshold
and beam width. `neural-real-denoising-head.pt` has SHA-256
`5c966d1fdef4a3436c6a1d4a0bde00ba7b4899edb28f7394b6dd66120254fc0d`.
`neural-real-priority-head.pt` has SHA-256
`0e88d5696d31984616f412d862e5c68f16f3454338dacc500b7ba5934433e99f`.
The export replay smoke restored beam width 80 and walk length 8 from
the checkpoint and completed both raw-argmax panels. Sixteen targeted
unit and regression tests passed.

## Next-generation VAE

The released compact encoder uses 50 atom slots with five coordinates
each. Its 250-coordinate slot representation is padded to 256 on the
reconstruction path. The earlier generation trunk receives the full
256-coordinate Gaussian vector, including the six padded encoder
coordinates. The padded posterior mean and log variance are both zero.
A sampler that draws all 256 posterior coordinates would therefore give
those six unit-variance noise with no encoded chemical information.
A 250-coordinate interface with exact zero padding preserves the input
used by the current posterior-mean reconstruction path. Test stochastic
posterior draws separately.

The first GPU sensitivity probe used a reproducible projection of the
generation probabilities. The tail's gradient RMS was 0.00160,
compared with 0.00168 across the first 250 coordinates. One coordinate
accounted for most of the tail norm on those eight draws. This shows
the tail participates in generation even though the compact encoder
provides constants there.

On the 2,048-draw screen, zeroing only that tail retained the same
valid molecular identity in 245 cases. Zeroing the first six instead
retained seven. Raw validity was 2,028/2,048 with the tail zeroed and
2,029/2,048 for the unmasked control. All 503 exact reconstructions on
512 real inputs were identical under tail ablation. The last six
coordinates affect which molecules are generated even when the aggregate
validity remains similar.

On a 128-molecule stratified check, mean reconstruction and stochastic
posterior reconstruction each recovered the same 125 valid graphs
exactly, including after zeroing the tail of the posterior draw. The
median weight on the generation path was about `4e-10` on posterior
draws and `1.0` on Gaussian prior draws. On the paired 128 Gaussian
draws, only 15 came back as the same valid molecule once the tail was
zeroed. See `posterior-tail-audit.json` in the local results. This
small test directly identifies the different routes exercised by
encoded and Gaussian starts.

DTU job 30637757 repeated the base checkpoint comparison. On 8,192
Gaussian draws the full checkpoint produced 8,125 valid outputs, the
last-six ablation 8,122 and the first-six control 8,121. On 2,048 real
inputs the last-six ablation preserved all 2,024 exact reconstructions.
Removing the first six preserved none. The bundle
`latent-tail-results.tgz` has SHA-256
`fc97888ac667d2a5f3976ddebdc71d47854acdf243831465a6b8a47c55210c12`.

DTU job 30638223 tested the same two neural thresholds on 8,192
Gaussian draws using another seed. With the last six coordinates
zeroed, the higher-coverage arm produced 5,863 aromatics (71.57%)
and 8,122 valid graphs (99.15%). The 256-coordinate arm produced
5,890 aromatics (71.90%) and 8,110 valid graphs (99.00% rounded).
Every arm preserved the same 1,003 exact reconstructions out of
1,024 held-out molecules. Only 750 Gaussian draws kept the same
valid graph under the 250-coordinate ablation. The 250-coordinate
interface can preserve aggregate yield while changing which molecules
individual starts generate. Start-index comparisons between the two
interfaces must account for those identity changes.

The 250-coordinate bundle `neural-coordinate-ablation-results.tgz` has
SHA-256 `97da34e3cdcc95882746002f2b1d0d4a00e6e6d8cda6fa2029727eab4c1a42f7`.

First test a 250-coordinate boundary with zero padding inside the old
decoder. If generation deteriorates, adjust its input projection and
learned readout while freezing the compact reconstruction weights.
Distill useful bond and atom probabilities from the current model and
include real-molecule reconstruction in the adaptation test. Recheck
exact matches because the shared decoder can mix the paths.

A clean next-generation design uses 250 active coordinates, one trainable
posterior and one shared decoder for reconstruction and generation. Keep
the compact per-atom slots and symmetric bond logits as a starting point.
Give the decoder a learned group-edit readout that can choose edges and
their bond categories jointly. Train it to restore masked bond groups
from real graphs as well as reconstruct complete graphs. This gives
aromatic rings and amides useful supervision through the same mechanism.
Keep graph reconstruction and KL as the base objectives. Masked
molecular graph modeling uses conditional reconstruction of atom and
bond categories, and DiGress trains a graph transformer to undo
categorical edge and node corruption. A one-pass decoder can borrow
that training signal while retaining a continuous path from logits
to the latent vector. [Masked graph modeling for molecule generation](https://www.nature.com/articles/s41467-021-23415-2)
[DiGress](https://arxiv.org/abs/2209.14734)

Compare a warm start and a clean start on the same data and update budget
if the adapted current model leaves a gap. Track held-out exact matches
by size, fresh Gaussian validity, aromatic and heteroaromatic yield,
functional groups, scaffold diversity and the agreement between decoded
and re-encoded molecular graphs. Include an encoded-versus-random
gradient or search comparison before choosing a larger training run.
