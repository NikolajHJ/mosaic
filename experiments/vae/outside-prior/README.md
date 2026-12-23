# VAE sampling outside the typical prior radius

Decode 10 independently sampled directions on each of three shells centered
at zero. Draw directions from a standard normal with seed 17 and normalize to
unit L2 length. Scale to coordinate RMS values 2, 5 and 10 in units of the prior
coordinate standard deviation. For 256 dimensions the L2 radii are 32, 80 and 160.

Reuse the frozen epoch-45 DBMol VAE and the full-vocabulary argmax decoder
from the aspirin latent-directions study in the authenticated HPC release
`results/releases/20261126T121135Z-aromatic-vae-01-source`. Each raw decoded graph
uses variable occupancy and neutral formal charges. A nonempty graph is RDKit
valid if it passes sanitization. Disconnected sanitized molecules are included
and their component counts are recorded.

[The driver](scripts/README.md) runs on an allocated DTU HPC CPU.
The [run record](runs/20261209T115424Z-vae-outside-prior-01/README.md) gives the source, command and
output. `results/vae/outside-prior/20261209T115424Z-vae-outside-prior-01/decoded-molecules.json` holds
all 30 decoded graphs, their validity and error fields, and SMILES for valid graphs.

The [extension](runs/20261209T120222Z-vae-outside-prior-02/README.md) adds 30 samples each at 0.25, 0.5, 1,
and 3 standard deviations and 20 at 2 standard deviations. It uses seed 18
for the additional samples and includes the original rows in the combined JSON.
