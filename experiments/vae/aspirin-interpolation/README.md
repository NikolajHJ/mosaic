# Aspirin latent interpolation

Decode straight lines from the saved aspirin posterior mean to the saved
ibuprofen, doxylamine, indomethacin and fenofibrate posterior means from the
[previous study](../aromatic-molecule-directions/README.md). Use the same frozen
epoch-45 VAE and full decoder vocabularies. Decode both endpoints and use
equally spaced L2 steps of 2 to 5 when feasible, with up to 50 intermediate
positions per path and 200 total. Short paths can have just their endpoints.
The cap takes precedence if a long path needs more steps.

The [script](scripts/README.md) reuses the aspirin graph and probability panels
with a pair selector and interpolation slider. The [launcher](hpc/README.md)
builds the standalone HTML and per-path NPZ files in `results/vae/aspirin-interpolation/20261126T123255Z-aspirin-interpolation-01`. The [run record](runs/20261126T123255Z-aspirin-interpolation-01/README.md)
contains the exact command, inputs and scheduler evidence. CPU-only on DTU HPC.
