# Sampling and readouts

[sample_latent.py](sample_latent.py) encodes the molecule, samples the rays, and records the raw decodes and grid.

[build_latent_viewer.py](build_latent_viewer.py) replays the saved rays and exports exact FP32 values and argmax drawings.

These scripts also own the matched [aromatic molecule sampling and viewer export](../../aromatic-molecule-directions/README.md).
