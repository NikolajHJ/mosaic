# Training-set composition and posterior norms

## What did size balancing select?

On November 27, DTU CPU job 30415827 scanned the training view of 60 million graphs and its parent of 81,409,264 graphs. Every one of the parent's 6,113,266 molecules with at most 14 heavy atoms entered training. As a result, these molecules account for 10.19% of training and 7.51% of the parent.

The census found 12,831 simple free fatty acids in training (0.02139%) and 16,093 in the parent (0.01977%). Weighting parent frequencies by the training distribution of heavy-atom counts predicted 0.02145%. The operational definition accepts an acyclic free carboxylic acid or carboxylate with at least four carbons and exactly two oxygen atoms as its only heteroatoms.

A uniform 120,000-row sample of the parent contained 88,170 graphs retained in training. In that subset, 48.47% had amide-type carbonyls, 44.35% amines, 40.23% carbon-bound halogens and 39.53% ethers. Acyclic graphs with at least 20 rotatable bonds rose from 0.38% to 0.49%. For each measured family, the difference between the observed training frequency and the rate predicted from the heavy-atom-count mix stayed below 0.09 percentage points. Families can overlap. [Scan inputs and counts](measurements/scan.json) · [Size-adjusted estimates](measurements/comparison.json) · [Figure](measurements/family_balance.png)

The scan took 86 seconds on one allocated CPU and used RDKit 2024.09.6. Run from this directory with NumPy, RDKit and Matplotlib installed. Supply a compatible packed dataset view whose manifest locates the parent cache. Both commands require fresh output paths.

```sh
python family_balance.py --view PATH_TO_PACKED_VIEW --output new_scan
python summarize_family_balance.py new_scan
```

For a fast replay, copy [exact.csv](measurements/exact.csv) and [sample.csv](measurements/sample.csv) into an empty directory and pass that directory to the summarizer. Both scientific scripts and their imported chemistry definitions and manifest reader are included here.

## Where did encoded molecules land?

On November 26, checkpoint 635116 encoded 5,000 validation graphs drawn without replacement from 170,000 held-out rows. The Euclidean norm of the 256-dimensional posterior mean averaged **7.8457** (sample standard deviation **1.5076**). The median was 7.5425 and the 5th and 95th percentiles were 5.9042 and 10.7332. These statistics describe the encoded means under this particular checkpoint. [Summary and checkpoint digest](latent-norm-635116/summary.json) · [Per-molecule norms](latent-norm-635116/norms.csv)

The archived [measurement script](latent-norm-635116/measure.py) checks the checkpoint SHA-256 before evaluation. For replay, copy it and the [saved panel](latent-norm-635116/panel.json) into a fresh directory, add the archived file named `checkpoint-000635116.pt`, and run the script with the VAE training package installed. The [panel export script](latent-norm-635116/read_validation_panel.py) takes the packed view through `--view` and writes the panel JSON to stdout.
