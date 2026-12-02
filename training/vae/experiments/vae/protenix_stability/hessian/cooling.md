# Decoder cooling on the BRD4 rank-16 runs

Does making the input to Protenix closer to the one-hot decode lead to better **valid, decoded molecules**? Temperature divides the element, formal-charge and symmetric bond logits before their respective softmaxes. The 25 occupied slots, VAE checkpoint 633116 and BRD4 context are fixed. At a fixed latent, cooling preserved the argmax labels in every archived case tested.

## What cooling changed at fixed latents

DTU CPU job `30545502` evaluated all three archived rank-16 trajectories (initialization seeds 17, 18 and 29) at updates 0, 10, …, 100. At each of these 33 states it decoded at five temperatures. The table gives medians across the 33 states. Element mismatch is the mean total variation from the one-hot atom across occupied slots. Bond mismatch is the mean absolute error in bond-presence probability over the 300 unordered occupied pairs. The scorer sees expected charge and bond presence.

| Temperature | Element mismatch | Bond mismatch | Median atom sensitivity | Most sensitive atom |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 4.083% | 0.744% | 1.28 × 10⁻⁴ | 0.404 |
| 0.70 | 2.891% | 0.471% | 2.27 × 10⁻⁶ | 0.580 |
| 0.50 | 2.021% | 0.336% | 9.38 × 10⁻⁹ | 0.797 |
| 0.35 | 1.255% | 0.227% | 2.85 × 10⁻¹² | 0.926 |
| 0.20 | 0.434% | 0.118% | 3.29 × 10⁻²¹ | 0.769 |

Sensitivity is the Frobenius norm of the element-probability Jacobian with respect to the element logits at one slot. We take the median and maximum over the 25 slots before summarizing across latents. From 1.0 to 0.35 the median sensitivity fell in 33/33 latents and the maximum rose in 25/33. This measures a factor in the chain rule. The Protenix gradient with respect to all 256 latent dimensions also depends on the decoder and scorer.

A second candidate mixes the probabilities before one native scorer pass, using 90% of the T=0.35 distribution and 10% of T=1. The atom and bond mismatches for this mixture can be calculated exactly from the two fixed-latent measurements because both have the same discrete target. The medians are 1.670% and 0.272%. For an atom, the two element-softmax Jacobians are positive semidefinite, so the mixture retains at least 10% of the warm Jacobian's Frobenius norm. The resulting latent score gradient can still be small or point in a different direction.

## Matched optimizer fork

The original seed-17 rank-16 path went from a valid update-10 graph (relaxed −0.454210, one-hot −0.400673) to an invalid update-20 graph (relaxed −0.497257, one-hot −0.208708). This is a deliberately selected stress case. It supplies one shared latent and radius for all four arms.

DTU job `30545776` requests an exclusive L40S for up to 30 minutes. It replaces the never-started V100 allocation `30542591`, which was blocked by the account’s three running V100s. It compares rank-16 block-4 damped Newton and SGD at constant T=1 and with a geometric ramp from T=1 on the first update to T=0.35 on update 8. Updates 9–12 keep T=0.35. SGD uses LR 60 and Newton uses 328.47411, projected eigenvalue floor 0.5 and central gradient differences at ±0.0025. The latent displacement cap is 0.5 and the trial ladder allows eight halvings. The center, gradient, curvature probes and line search use one temperature within each update. Each step independently measures the scheduled, T=1 and one-hot losses on its resulting latent. The run stores actual gradients' norms, accepted displacements, rejected trials, validity and graph identity. At the fork it also checks the true latent gradient against a directional finite difference at five temperatures.

The primary readouts are best valid one-hot loss including the fork and endpoint validity and one-hot loss. Count distinct valid graphs to distinguish discovering an improvement from keeping the starting molecule. Compare the absolute one-hot/scheduled loss gap alongside the warm replay and hard score. Cooling alone can narrow the gap without discovering a better molecule.

### Completed seed-17 fork

Job `30545776` finished all 48 update attempts on an L40S in 8 minutes 12 seconds of allocation time. All four arms started at the same valid graph, with one-hot contact loss −0.40067. Each arm visited exactly one distinct valid graph including the fork.

| Arm | Accepted | Valid after update | Final relaxed loss at scheduled temperature | Final one-hot loss | Final decode |
| --- | ---: | ---: | ---: | ---: | --- |
| Rank-16 Newton, fixed | 12/12 | 11/12 | −0.49887 | −0.20810 | Invalid |
| Rank-16 Newton, cooled | 11/12 | 12/12 | −0.45375 | −0.40067 | Starting molecule |
| SGD, fixed | 8/12 | 12/12 | −0.47635 | −0.40067 | Starting molecule |
| SGD, cooled | 9/12 | 10/12 | −0.45520 | −0.40067 | Starting molecule |

Cooling preserved the starting graph through all 12 Newton attempts. Fixed-temperature Newton lost validity on the last update, and cooled SGD visited invalid graphs at updates 4 and 5 before returning. The best valid one-hot loss stayed at the fork score for every arm. All four arms clipped and backtracked on every attempt. At the fork, the directional finite difference at latent offset ±0.0025 was close to the native gradient norm at T=1 and 0.35. It differed substantially at T=0.7 and had the opposite sign at T=0.5. This pilot supports a smaller score gap and better Newton endpoint retention on this selected trajectory. Discovery of a better valid molecule remains unproven.

## Native scorer replay

DTU job `30545647` requests an exclusive L40S for up to 20 minutes. Each of the 33 saved latents receives one native four-lane call with warm, cold, mixed and one-hot inputs. It records scores and differentiates the first three back to the original latent. All four lanes share the native key, model and pocket. Compare absolute gaps, gradient norms and direction cosines state by state. This readout evaluates existing molecules. The optimizer fork tests the effect on the trajectory.

The replay completed on one L40S in 144 seconds of allocation time (118 seconds inside the experiment). The one-hot scores agreed with the independent earlier replay within 4.5 × 10⁻⁷.

| Input | Median absolute score gap | States closer to one-hot than T=1 | Median cosine to warm latent gradient | Median latent gradient norm relative to warm |
| --- | ---: | ---: | ---: | ---: |
| T=1 | 0.07111 | Reference | 1.000 | 1.00× |
| T=0.35 | 0.00939 | 33/33 | 0.219 | 1.79× |
| 90% T=0.35 + 10% T=1 | 0.01637 | 32/33 | 0.275 | 2.06× |

For T=0.35, gradient norm ratios ranged from 0.046× to 21.4×, and 11/33 cosine similarities were negative. The median absolute gaps for seeds 17, 18 and 29 fell from 0.3526, 0.0139 and 0.1021 to 0.0271, 0.0036 and 0.0336. The saved latents stay fixed in this test, so every change here comes from the representation. A scalar learning-rate adjustment cannot restore a rotated direction. The small warm component preserved slightly more directional alignment in the aggregate, at the cost of a larger median score gap.

Fifteen sampled states decoded to valid graphs. Their median absolute gap fell from 0.01391 to 0.00381. Among the 18 invalid decodes it fell from 0.25150 to 0.03058. At the extreme seed-17 update-100 example, the fixed-latent warm, cold and hard scores were −0.58635, −0.21906 and −0.17440. Cooling exposed most of the optimistic relaxed score while leaving that graph invalid.

## Reproduction and artifacts

The optimizer trajectories live at `/work3/s234818/mosaic/runs/20261202-vae-cooling-01-l40s/`. The native and decoder-only screens use that base path with `-native` and `-archive` in place of `-l40s`. The three staged commands and LSF receipts live under `~/dbmol-control/protenix-vae-cooling-20261202a` with no suffix for the optimizer and the screen-specific suffixes for the other two commands. The local artifact directory is `~/mosaic-artifacts/protenix-vae-cooling-20261202a/`. The CPU results are in `input-screen.json` and the rendered figure is `cooling-inputs.png`.

Run `summarize_cooling.py --archive input-screen.json --output .` to rebuild the input figure. Add `--fork PATH` and `--native PATH` for the completed GPU directories to produce the optimization curves, per-arm summary and state-by-state native scores. [Input measurements](cooling_archive.py) · [Native score and gradient replay](cooling_rescore.py) · [Optimizer fork](cooling_pilot.py)

DTU CPU job `30545784` runs the summarizer when both GPU jobs end. It writes the completed comparisons to `/work3/s234818/mosaic/runs/20261202-vae-cooling-01-summary-l40s/` and returns a failure status if either GPU completion record is missing.
