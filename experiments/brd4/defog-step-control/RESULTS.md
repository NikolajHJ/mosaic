# BRD4 contact scores with Protenix Base and DeFoG

23 December 2026 · Three matched seeds · 200 updates per trajectory · [Download the per-seed data](per-seed.csv)

**The fixed learning rate gave a mean best contact score of 0.17649.** All three trajectories reached their best valid molecule by update 15. Two of those molecules contained only carbon as heavy atoms. The score measures predicted contacts with the pocket. It does not establish binding affinity or chemical quality.

## Fixed learning rate

| Seed | Best valid score | Peak update | Final score | Valid and connected states |
|---|---:|---:|---:|---:|
| 17 | 0.17519 | 8 | 0.15890 | 200/200 |
| 23 | 0.17316 | 15 | 0.11421 | 200/200 |
| 42 | 0.18112 | 2 | 0.05319 | 199/200 |

## Matched comparison

| Update rule | Mean best valid score | Valid and connected states | Valid and connected endpoints | Mean runtime (s) |
|---|---:|---:|---:|---:|
| Fixed | 0.17649 | 599/600 | 3/3 | 280 |
| Clipping | 0.17246 | 596/600 | 3/3 | 279 |
| Backtracking | 0.17690 | 441/600 | 1/3 | 432 |
| Clipping and backtracking | 0.16730 | 598/600 | 3/3 | 439 |

Backtracking improved the mean best score by 0.00041 and took about 54% longer. We kept the fixed learning rate for the larger benchmark. Three seeds give limited evidence about how the methods compare across targets.

## How to read the data

Each run started from a fragmented 25-atom graph. The optimizer used frozen Protenix Base v1.0.0, a 19-residue BRD4 pocket, learning rate 60, connected Stage 2 projection and a detached DeFoG target with weight 0.5 at time 0.8. This pilot preceded the seven-protein MSA benchmark.

For each discrete argmax graph, the scorer takes the highest predicted contact probability below 8 Å across pocket residues for each ligand atom, then averages over ligand atoms. A molecule qualifies if RDKit sanitizes it and it has one connected component. Repeated states count toward validity. The mean best score weights each seed equally.

In the CSV, **best**, **best_at** and **smiles** describe the highest-scoring qualifying molecule. **hard** and **soft** describe the discrete and relaxed graphs at update 200. **endpoint** is 1 if the final discrete graph qualifies and 0 otherwise.
