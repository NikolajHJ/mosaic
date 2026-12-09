# VAE prior validity

Measure whether validity varies across the standard-normal prior of the
epoch-45 DBMol decoder. Decode 10,000 draws unconditionally. Select the same
25 highest-occupancy slots used by the BRD4 prior experiment. RDKit sanitization
and connectivity are logged independently. Both are required for validity.
No docking is part of this experiment.

The [script](scripts/README.md) saves the vectors and labels, renders a shared
PCA plot and invalid-rate map, and compares logistic regression and a fixed
32-unit MLP on the same held-out split. Shuffled test labels supply the null
distribution. A stratified test bootstrap describes uncertainty in AUROC.

The [run record](runs/20261209T122058Z-vae-prior-validity-01/README.md) gives the allocated CPU command,
input identities and output location.
