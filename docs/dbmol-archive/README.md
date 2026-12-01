# VAE methods and experiment reports

These reports record the late-November VAE experiments. The four-page methods section covers the 50-slot graph decoder, latent gradients, reconstruction, and the gap between a relaxed target score and the validity of the discrete molecule.

| Report | Contents |
| --- | --- |
| [VAE methods](vae_methods_section.pdf) | Architecture, latent optimization, and frozen-checkpoint results |
| [Repair, DeFoG and projection](stage3_defog_and_vae_report.pdf) | How repair and denoising objectives act on the graph, their measured costs, and the failure cases |
| [Methods figure sources](vae_methods_source/README.md) | LaTeX, figures, compact evidence and the script that reproduces the figures |
| [Training-set composition and posterior norms](../../training/vae/legacy-analysis/training_data_eda/README.md) | Two late DBMol analyses, measurement code and the saved results |

Earlier experiment code and notebooks remain available on the [historical DBMol working-tree branch](https://github.com/NikolajHJ/mosaic/tree/dbmol/flow-guided-hallucination-worktree). The [migration guide](../dbmol-migration.md) describes the source archive. The maintained trainer lives under [training/vae](../../training/vae/README.md).
