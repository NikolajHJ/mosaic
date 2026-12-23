# Source changes

[stage1-half-retry.patch](stage1-half-retry.patch) is applied to a fresh copy
of the sealed fixed-rate VAE release. It adds the optional candidate score
and one half-step update to the latent optimizer, then wires them into
Stage 1 through the experiment's VAE preset.
