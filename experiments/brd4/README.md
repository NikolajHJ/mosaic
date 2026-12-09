# BRD4 experiments

[Stage 1 baseline](stage1-baseline/README.md) tests whole-domain contact optimization.

[Stage 1 VAE smoke test](vae-stage1-pocket/README.md) tests latent optimization in the JQ1 pocket.

[Stage 1 VAE learning-rate sweep](vae-stage1-pocket-lr-sweep/README.md) compares rates 10, 1, and 0.1 against the rate-60 pilot.

- [BRD4 VAE single half-step retry](vae-stage1-pocket-half-retry/README.md) compares one retry at three learning rates.

- [Variable-size Stage 1 VAE](vae-stage1-variable-size/README.md) compares threshold and add/remove sizing.

- [BRD4 VAE residue weighting](vae-stage1-pocket-residue-sweep/README.md)

- [BRD4 latent prior and Vina](vae-prior-vina-contact/README.md)

- [VAE sizing with safeguarded Krylov updates](vae-stage1-size-backtracking/README.md) compares four sizing policies over three matched starts.

- [Residue-weight Krylov sweep](vae-stage1-pocket-residue-krylov/README.md)
