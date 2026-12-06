# What could improve raw Gaussian validity?

**First test whether training can preserve more of the graphs that
already pass.** Keep one decoder, standard Gaussian inputs, one
forward pass and one argmax per draw. Allow verified targets during
training. At evaluation, count every attempt without editing, filtering,
resampling or choosing between decoders.

## What the Mosaic evidence says

* On the [frozen comparison](single-decoder.md), the control passed
  47,892 of 50,000 draws. Even fixing all 1,367 first-reported
  disconnections with zero regressions would reach only 98.52%.
  Wide 64 gained 49 valid outputs overall and lost 429 valid aromatic
  outputs. First-failure counts can hide overlapping problems.
* On the fixed 8,192-draw panel in the same study, continued control 0
  fixed 248 failures but broke 444 valid graphs. The first-seed
  [weak bridge arm](bridge-confirmation.md) cut disconnections from
  212 to 53 on the fresh panel, while valence failures rose from 182
  to 536. Simply rewarding more edges is risky.
* In an [earlier training campaign](motif-refresh-pilot.md), suppressing
  a specific teacher conflict gained 724 distinct valid argmax amides
  and 10 valid draws out of 16,384, with two fewer exact reconstructions
  out of 2,048. Full ring refresh lost 3,462 valid draws. These results
  motivate targeted protection. They use a different parent.

## Three proposed tests

These are hypotheses for Mosaic. None of the cited papers establishes
that the proposal will preserve motifs or reach 99% on this model.

1. **Adapt the cost of forgetting.** On identical batches, compare
   fixed penalty weights with weights updated from moving averages of
   constraint violations, following [Rezende and Viola, GECO,
   Algorithm 1](https://arxiv.org/pdf/1810.00597). Keep the verified
   repair loss. Set separate training budgets for reconstruction loss
   on real training molecules and loss of original label margins on
   valid prior graphs, including aromatic and amide groups. Increase
   each weight when its budget is exceeded. Compare with the
   [protected update](validity-lab.md), which constrains individual
   optimizer steps. Check whether regressions fall without an equal
   loss of fixes. Meeting a soft loss budget cannot guarantee a hard
   motif or reconstruction rate.

2. **Protect fragile connections on valid draws.** For each occupied
   pair, score the best nonempty bond label minus the absent-bond score.
   With at least two occupied slots and no ties, the argmax graph is
   connected exactly when the weakest score in a maximum spanning
   tree is positive. On valid training draws, penalize loss of this
   margin below a capped fraction of its baseline value. Recompute
   the tree so an alternate path can take over. Compare with ordinary
   edge preservation at fixed occupancy and retain the valence and
   whole-target losses. Reject a gain that trades disconnections for
   other failures. The tree exists only in the loss. This adapts
   [maximin affinity learning for image segmentation](https://papers.nips.cc/paper/3887-maximin-affinity-learning-of-image-segmentation.pdf).
   Mosaic's [existing forest](../../src/latentmol/guidance/valence_projection.py)
   protects edges while constructing targets for over-valent graphs.

3. **Move the training posterior toward the Gaussian.** First use
   the [size-matched prior diagnostic](validity-lab.md). If held-out
   posterior draws retain substantially more validity and motifs at
   the same sizes, try a short joint encoder–decoder continuation with
   a multiscale maximum mean discrepancy penalty between training
   posterior draws and Gaussian noise. Compare with the same
   continuation without the penalty. [Wasserstein Auto-Encoders](https://arxiv.org/pdf/1711.01558)
   tested distribution matching on images. Here the inference prior
   stays fixed. A smaller discrepancy alone is insufficient, and
   changing encoder coordinates may affect downstream latent models.

## How to judge the result

[Ma et al., Tables 1–3](https://arxiv.org/pdf/1809.02630) raised prior
validity with graph constraints from 83.2% to 96.6% on nine-node QM9
and from 29.6% to 34.9% on 38-node ZINC. Neither benchmark matches
Mosaic's 50-slot model, training distribution and checker.
[Junction Tree VAE](https://proceedings.mlr.press/v80/jin18a.html)
uses incremental substructure assembly, a different decoding endpoint.

Predeclare acceptable losses in exact reconstruction and valid aromatic
and amide yields. Track yields per attempt, size distributions, distinct
nonempty scaffolds and paired fixes and regressions. Count SMILES
reparse failures separately from native graph failures. Select on a
screen, repeat training seeds and confirm on unused matched draws.
For a single frozen model, the [existing target](bridge-confirmation.md)
of a two-sided Wilson 95% lower bound above 99% requires **49,544
successes out of 50,000**. The interval covers draw variability only.
