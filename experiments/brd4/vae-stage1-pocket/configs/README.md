# Experiment configuration

[general.yaml](general.yaml) defines the BRD4 pocket, latent initialization, and
output path. The shared [VAE preset](../../../../configs/VAE.yaml) selects Stage 1,
enables latent updates, and schedules a discrete readout every five states.

[general-02.yaml](general-02.yaml) gives the replacement attempt its own output directory.

[general-03.yaml](general-03.yaml) points to the a100sh attempt's results.
