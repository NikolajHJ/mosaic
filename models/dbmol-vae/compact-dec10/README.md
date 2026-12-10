# Compact molecular VAE, December 10 snapshot

This is the validated checkpoint at **50,000 continuation updates**
and **12.8 million real training rows** from DTU job 30691892. The
live 60M training run continued after the snapshot. The checkpoint
uses the original 256-coordinate slot architecture. The latent mixer
is a separate experiment.

The continued decoder reconstructed **1,015 of 1,024** fixed held-out
graphs exactly. The frozen parent recovered 1,005 of those graphs.
The continued decoder returned **2,035 valid graphs out of 2,048**
Gaussian draws and 1,555 aromatic molecules. These are validation
panel results. See [the recorded checks](validation.json) for the
matched parent, per-group counts and results by size.

## Load and sample

Clone this branch and install the VAE training package dependencies.
From the repository root on Linux or macOS:

```bash
python -m pip install -e ./training/vae
PYTHONPATH=training/vae python models/dbmol-vae/compact-dec10/sample.py --count 8
```

In PowerShell after installation:

```powershell
$env:PYTHONPATH = 'training/vae'
python models/dbmol-vae/compact-dec10/sample.py --count 8
```

The loader uses the weights alongside it and the frozen
[coordinated generator](../../vae/coordinated_control/) in this
checkout. It accepts a batch of 256-coordinate Torch latents and
returns the relaxed atom, charge and bond logits. The sampler
reports every attempt, including invalid raw argmax graphs.
It requires no DTU files.

The default readout includes the frozen motif heads in the
validated order. The snapshot also contains optimizer and
experimental distillation weights for research. The experimental
readout had lower validity and is excluded from default inference.
Refer to [checkpoint metadata](checkpoint-metadata.json) for the
source identity and [the study](../../../training/vae/experiments/vae/functional-group-coverage-study.md)
for the earlier comparisons and limitations.
