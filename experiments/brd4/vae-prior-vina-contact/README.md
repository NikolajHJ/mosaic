# BRD4 VAE prior samples and Vina

Compare Vina, atom-contact probability and residue-contact probability
on the same 1,000 draws. Reuse the fixed 25-slot epoch-45 VAE decoder and
the JQ1-defined BRD4 3MXF chain A pocket from the
[residue sweep](../vae-stage1-pocket-residue-sweep/README.md).

Start with independent standard-normal latent draws and select the 25
highest-occupancy slots. Reject argmax graphs that cannot be sanitized
or are disconnected. The previous sweep's Vina 1.2.7 scorer prepares an
ETKDG conformer and redocks it into the saved rigid receptor using seed
17 and exhaustiveness 4. Replace docking failures as well. Keep repeat
valid draws and report the unique graph count.

Use the retained relaxed graphs for a single frozen Protenix-Tiny forward
per sample. Report the two best-partner means over ligand atoms and over
pocket residues at 8 angstroms. The CSV also contains the respective negative
contact losses. The three plots use contact probabilities.

- [Scripts](scripts/README.md) sample, score and plot the retained draws.
- [HPC launchers](hpc/README.md) stage CPU and V100 jobs for one attempt.
- [Run record](runs/20261202T133926Z-vae-vina-contact-01/README.md) lists commands and evidence.


The [highlight follow-up](runs/20261203T095228Z-vae-vina-highlights-01/README.md) compares JQ1 and the ten highest-contact dockable molecules from prior optimizations against the Gaussian samples.

The [cutoff follow-up](runs/20261203T095637Z-vae-vina-highlights-over-04-01/README.md) includes only dockable optimized molecules above 0.40 atom-contact probability.

The [affinity and iPAE follow-up](runs/20261203T100206Z-vae-prior-affinity-ipae-01/README.md) extends the comparison to a five-metric matrix.

The [10,000-sample extension](runs/20261204T113944Z-vae-prior-extra-9000-01/README.md) adds disjoint prior draws and preserves the scored highlights.
