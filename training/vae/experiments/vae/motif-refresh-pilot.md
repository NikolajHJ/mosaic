# Why did aromatic and amide yield fade?

The November 27 production continuation started from checkpoint 647862. Its early gains in distinct valid categorical draws faded between updates 512 and 2,000. The following replays use the saved latents or saved molecules. The four new training arms use separate output directories under `~/dbmol-control/vae-motif-refresh-20261128a/`.

## What actually changed in the old run

DTU replay 30460793 compared the **same 16,384 prior draws** at updates 512 and 2,000. Each cell counts individual draws. A draw can keep a motif while changing molecular identity.

| Categorical outcome | Aromatic | Amide |
|---|---:|---:|
| Present at both checkpoints | 349 | 822 |
| Lost to a valid molecule without the motif | 37 | 336 |
| Lost to invalid output | 99 | 152 |
| Gained from a valid molecule without the motif | 10 | 6 |
| Gained from invalid output | 81 | 157 |

The amide deficit comes predominantly from valid-to-valid changes. On argmax draws the same two directions were 514 losses versus 7 gains. DTU job 30460812 compared the full sanitized graphs. Of 336 categorical amides replaced by valid non-amides, **333 had no carbonyl anywhere**, 89 kept the exact element- and charge-labelled heavy-atom connectivity, and 80 changed only one amide C=O into C–O. All 37 valid aromatic replacements still had a ring somewhere. This last count alone cannot identify the fate of the particular original ring. See [paired transition analysis](motif_fade_audit.py) and [bond comparisons](motif_bond_changes.py).

DTU replay 30460796 reconstructed the parent training bank on CPU using the original seed. It reproduced the 59-site bank size, 55/4 six-/five-ring split and 55/4 assignment-count split. All 59 replayed sites started eligible. At update 2,000, 27 already had the intended aromatic ring, 15 remained eligible, 12 had compatible slots but no verified edit, and 5 failed local alignment. The original loss sampled four fixed edit examples per scheduled call and divided by four even when fewer remained eligible. Positive and background replay continued. Measured activity fell from 95 eligible site draws in the first 500 updates to 34 in the last 500. Depletion of eligible targets explains part of the fading supervision. These measurements do not isolate which underlying training objective shifted the generation distribution. [Bank census](motif_bank_fates.py)

## Matched HPC experiment

| Job | Arm | What differs |
|---|---|---|
| 30460805 | Base | Inherited production objectives throughout |
| 30460806 | Fixed | Adds the original frozen-bank aromatic margin at 0.03 every four updates |
| 30460807 | Refresh | Fixed through 512, then re-mine 4,096 fresh prior latents every 256 updates for current eligible ring edits |
| 30460808 | Refresh + amide | Same refresh schedule, plus local amide bond retention once per four updates after 512 |

All arms start from 647862 with its optimizer, data cursor, RNG and 240/48 batch/microbatch. Refresh passes preserve the parent's aromatic positives and background anchors. Refreshed edit sites include their current pre-edit off-site reference. The amide bank is drawn separately from 4,096 parent prior points. For eight bank examples per scheduled call, verify the same C/O/N slots and existing C–O and C–N edges. Supervise a carbonyl double bond and amide single bond only if the resulting connected graph sanitizes, round-trips and contains the amide at those exact slots. Use a smooth log-odds margin, weight 0.03 and a fixed 16-edge denominator. This can reinforce intact amides before a categorical flip and restore compatible bond-order changes. It does not rebuild an entirely missing substructure. [Trainer](motif_refresh_pilot.py) · [Amide objective](amide_retention.py)

The dated comparison evaluates identical 16,384 prior draws and 2,048 reconstructions at 0, 512, 1,000 and 2,000 updates. Existing quality guard thresholds apply to each arm. The primary endpoint is whether **both distinct valid motif counts** improve at 2,000 against each control. The report also gives validity, exact reconstruction, scaffolds, per-draw transitions, elapsed update time including bank refreshes, and whether the three common-prefix panels agree exactly. The four arms represent one training stream. A small endpoint difference needs replication before adopting a production change.

CPU comparison job 30460809 follows all four GPU jobs. Its output is `comparison.json`. Each arm stores `motif-panel/draws-*.json`, `decision-*.json`, and training logs. If a quality guard stops an arm, the comparison rejects an incomplete horizon and the per-panel evidence remains available. [Comparison](motif_refresh_comparison.py) · [Submission](submit_motif_refresh.py)

## Teacher conflict and training-data checks

The inherited conditional prior loss uses a frozen epoch-46 teacher at the same Gaussian latent. Its bond cross-entropy has weight two inside the conditional objective. Job 30460814 reconstructed the original fixed argmax panel and randomly selected 192 parent-amide draws per outcome stratum. CPU decoding reproduced the saved parent molecules on every selected row. We inspected the first parent amide at its original C/O slots and used the actual teacher validity and occupancy gates. The comparison spans update 0 to 2,000 because those two model checkpoints were retained.

| Teacher target at the parent amide C=O | Lost amide, still valid | Retained amide |
|---|---:|---:|
| Single bond | 149 | 45 |
| Double bond | 13 | 115 |
| Teacher ineligible | 30 | 32 |

The inherited objective explicitly opposes the parent carbonyl on 92.0% versus 28.1% of eligible sampled sites. The same C/O elements occupied both teacher slots in all eligible cases. This association plus the loss formula identifies a concrete competing gradient. It does not quantify the net causal effect of that term after optimizer updates. [Teacher audit](motif_teacher_audit.py)

Additional matched V100 job **30460823** uses the fixed-bank arm as its comparator. After their common 512-update prefix, it subtracts only the teacher bond-CE terms asking for C–O single where the live, connected, round-tripping graph already contains a verified amide C=O with matching teacher elements and charges. The original CE denominator, occupancy, charge and other bond gradients are preserved. No amide reward or ring refresh enters this arm. DTU job 30460822 verified the gradient cancellation and equality on unrelated edges. Dependent CPU job **30460824** writes `teacher-comparison.json`. [Teacher loss change](amide_teacher_conflicts.py)

A deterministic sample of 2,048 actual training rows per window, recovered from the parent cursor and epoch-48 permutation, gave 1,777, 1,771 and 1,780 aromatic molecules in windows 0–512, 512–1,000 and 1,000–2,000. Amide counts were 988, 977 and 1,009. All 6,144 molecules parsed. There is no observed depletion of either motif in these training windows.

## Recovered CPU comparisons, December 1

The original CPU report jobs 30460809 and 30460824 exited with shell status 2 while parsing a quoted cleanup trap. Both failed before calling Python. Replacement jobs 30505691 and 30505692 ran the [updated comparison](motif_refresh_comparison.py) against the original saved panels. LSF ran an explicit shell script. Each replacement finished successfully. The summaries and their verified local copies are named `comparison.json` and `teacher-comparison.json`. The Work3 directory is `/work3/s234818/latentmol/ring-recovery-20261201a/motif-reports-v2`.

The base arm stopped at offset 512 and refresh plus amide stopped at 1,000. Refresh reached 2,000 and failed its terminal validity checks. The fixed control and teacher-mask arm passed all checks at 2,000. The report validates the actual evaluation membership, common training prefix, data cursor and saved guard decisions. Comparisons ending before 2,000 have no endpoint decision. A guard failure at 2,000 remains explicit.

On the 16,384 matched prior points, the teacher mask produced 724 more distinct valid argmax amides and seven fewer distinct valid argmax aromatics than the fixed control at 2,000. Ten additional argmax graphs were valid. Exact reconstruction fell by two among 2,048 held-out molecules. Full aromatic refresh produced 1,831 more distinct valid argmax aromatics but 3,462 fewer valid argmax graphs than fixed at the same horizon.
