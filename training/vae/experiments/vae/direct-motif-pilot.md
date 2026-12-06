# Direct amide and aromatic bond supervision

Does sparse supervision on plausible sites increase the number of distinct,
valid motifs without reducing reconstruction or prior validity? The control
uses the current epoch-48 recipe. Each treatment adds one local objective.
Both retain the batch motif floor, motif-neighbor preservation, chemistry
projection, frozen teacher, and generated-molecule round-trip objectives.

The amide arm inspects the first 16 priors on every fourth update. The aromatic
arm uses all 48 already-decoded priors in the first microbatch because verified
ring completions were rare in the initial local screen. Each graph contributes at
most one site. The aromatic edit requires an existing, partially unsaturated
six-membered ring, passes whole-graph sanitization, and preserves off-perimeter
bond labels. It adds a smooth worst-edge term to the mean bond-order
cross-entropy. The amide edit teaches a verified C–O single-to-double
transition. Both costs use a small margin guard on up to eight neighboring
off-site edges or nonedges. The site budgets and gradients leave atom identity,
charge and occupancy under the ordinary objective. Neither treatment adds a
decoder forward. [Implementation](../../src/latentmol/guidance/direct_motif.py)

## Matched V100 benchmark

Job **30390687** starts all three arms from a hash-verified private copy of
checkpoint **634116** of job 30387778, with 256 updates per arm and the same
recorded optimizer, RNG, data cursor and network. Run the arms sequentially on
one 32 GB V100. Keep production batches of 240 real and 240 prior points and
microbatches of 48. Measure the mean time per update after an eight-update
warmup. Job 30390687 was submitted with a 10% time limit relative to control.
The current recipe accepts up to 40% additional time per training update.
The saved per-arm timings allow both thresholds to be evaluated on the same run.
Both thresholds use the same motif, validity and reconstruction checks.

Evaluate 4,096 matched fresh prior latents and 512 disjoint held-out molecules.
Count distinct valid amides and aromatics separately for argmax and categorical
decodes. Report validity and exact reconstruction counts, scaffold diversity,
three-membered rings, and selected site coverage. The endpoint screen requires
a categorical motif gain with no observed reduction in validity or exact
reconstruction. It is one matched training seed and a bounded pilot. The
production worker has its own release and output directory.

[Pilot recipe](direct-motif-pilot.json) · [Runner and comparison](direct_motif_pilot.py)

## Local component timing

On an RTX 4060 with checkpoint 634116, the bounded objective, including
chemistry checks and backward to its bond logits, took a median 21.4 ms for
16 amide draws and 40.2 ms for 48 aromatic draws. The screen found 98/640
amide candidates and 29/1,920 aromatic candidates. These measurements exclude
the VAE forward and model backward. The allocated V100 comparison measures
end-to-end update overhead and endpoint motif yield.

## Reduced local training comparison

Three RTX 4060 arms took 48 updates from checkpoint 634116 with 32 real and
32 fresh prior examples per update in microbatches of 16. Both treatments
inspected up to 16 priors per scheduled update. The held-out 256 real examples,
1,024 evaluation latents, sampled training rows, and random streams were
matched. The experiment used the archived local PubChem train and validation
panels. V100 production batch and aromatic site coverage still need the
larger benchmark.

| Arm | Mean seconds/update | Verified training sites | Valid categorical / 1,024 | Distinct valid amides | Distinct valid aromatics | Exact reconstruction / 256 | Categorical three-membered rings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current recipe | 2.657 | 0 | 692 | 96 | 10 | 226 | 500 |
| Direct amide | 2.633 | 25 | 690 | 125 | 16 | 235 | 479 |
| Direct aromatic | 2.650 | 0 | 692 | 96 | 10 | 226 | 500 |

Timing differences under 1% are within sequential-arm variation. The amide
gain merits the larger check. The aromatic arm never selected a valid
training edit, so its identical output measures the zero-site behavior and
does not estimate the effect of an active aromatic gradient.

## Aromatic replay and coverage follow-up

The online aromatic term saw zero usable sites in 192 training draws in the
reduced pilot. A fixed, evaluation-mode scan at the same checkpoint found 54
verifiable sites in 4,096 draws and 46 in a separate 4,096-draw panel. Every
accepted edit was reapplied to the discrete bond labels and passed sanitization
with the intended aromatic perimeter.

The matched replay arm takes four candidates from the training bank every
fourth update at weight 0.1. It uses one small extra decoder pass and checks the
live graph against the site's original atom types, charges, and incident bonds
before taking the gradient. The baseline priors, real minibatches, and
optimizer state are paired. Compare 64 updates on the local GPU, with 32 real
and 32 random examples per update and a microbatch of 16. The evaluation counts
hard completion on the 46 held-out sites and motif yield on 1,024 independent
Gaussian draws. No replay bank or loss is added to the production VAE.

The separate coverage audit estimates how many more raw decodes admit an
aromatic group under broader verified edits. It compares existing five- or
six-membered rings and paths that would close such a ring with one new edge,
with at most three trials per graph for each broader proposal. These
counterfactual products measure eligibility. They are excluded from model yield.
[Replay](aromatic_replay.py) · [Coverage audit](aromatic_coverage.py)

On 1,024 independent prior draws, 928 graphs were valid and 50 already
contained an aromatic ring. The existing online rule found 22 targets. The
broader existing-ring search verified 316 counterfactuals, including 58
five-membered rings. The one-edge-closure search verified 350 counterfactuals.
These broader counts are ceilings under the proposed edits and allow more
sites than the guarded training loss accepts.

The capped training arm ranks existing five- and six-membered rings by the
native full bond logits, checks the best candidate per molecule, requires
off-perimeter bond types to survive sanitization, and trains on at most four
verified sites per scheduled update. Its loss makes no new edges. The capped
arm trained on 53 sites in the 64-update match and measured 2.737 s/update.
It lowered valid categorical output to 621/1,024 and exact reconstruction to
229/256, with 18 distinct valid aromatics against the control's 19. It failed
the quality screen.

Plain replay trained on 60 of 64 proposed sites at 2.733 s/update versus
2.700 for control. Of the 46 held-out sites, control preserved the topology
and completed 3, while replay completed 27. On fresh categorical draws,
replay increased distinct valid aromatics from 19 to 37 but reduced overall
validity from 672/1,024 to 628/1,024. Exact reconstruction was 234/256 for
control and 235/256 for replay. The replay gain did not meet the general
validity requirement.

The lower-weight replay arm used weight 0.05 and two anchors per scheduled
update from an independent bank of 113 already-valid decodes. These anchors
preserve atom, charge, present-bond and no-bond distributions from the same
starting checkpoint. It recovered 15/46 mapped aromatic sites, above
control's 3/46, and increased fresh categorical distinct aromatics to 25
versus 19. Categorical validity was 665/1,024 versus 672/1,024, argmax
validity was 898/1,024 versus 908/1,024, and exact reconstruction was
234/256 in both arms. It ran at 2.688 s/update versus 2.700 for control.
Both the replay weight and anchors changed, so this comparison does not
identify their individual effects. It still misses the strict validity screen.
