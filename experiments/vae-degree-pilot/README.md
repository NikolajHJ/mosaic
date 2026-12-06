# Matched Mosaic runtime pilot

The pilot compares the frozen `motifs` decoder and `motifs-degree`.
Both runtimes use the same encoder. Export from the coordinated
checkpoint using the `--head` flag in [export.py](../../models/dbmol-vae/export.py).
The [verification script](../../models/dbmol-vae/verify_export.py)
checks eager versus saved posterior means, logits, argmax labels
and probability gradients. The pilot also checks that Mosaic
loads identical encoded starts and atom-slot maps from both archives.

The four predefined neutral starts are from the reconstruction study's
held-out panel. Both decoders reconstructed those molecules exactly
before the pilot. Each pair uses one fixed BRD4 pocket context,
identical initial latents and atom counts, temperature 1, the same
latent update rule and 33 Protenix-Tiny contact evaluations including
the initial and final states. The order of the arms alternates.
These are encoded-start tests under Mosaic's fixed neutral graph
interface. The dataset and native scorer are shared between the arms.

The runner records every relaxed graph, raw argmax and validity outcome.
After each trajectory it calls the scorer again for the one-hot starting
graph and every distinct valid edit. Hard rescoring uses the same fixed
context and a shared key, so its counts depend on the number of edits
found. It measures predicted pocket contact on discrete graphs. It
does not refresh the pose or estimate binding affinity.

The [DTU script](run_dtu.sh) runs one sequential GPU job. It accepts a
sealed directory, a Python executable from the Protenix-Tiny environment
and the staged scorer asset directory. Place `torch-deps` in the
sealed directory if the chosen Python environment needs CPU PyTorch.

DTU job **30617426** is the matched pilot. It uses four cores,
one A10 and a one-hour wall limit. Its bundle SHA-256 is
`c8e5d7e8062b5a406d5eea7b1c2291a3e24a0ebca7b438c8496ffd1a7759495f`.
The first submission, 30617372, exited before scoring because the
launcher did not load the native CUDA libraries. The retry loads CUDA
and cuDNN inside the allocation and validates the scheduler's GPU map.

## Result

Job 30617426 finished in about nine minutes. Every arm completed
33 optimization scorer calls per start. All 132 hard states in
each decoder arm were valid. Only the motif parent produced
distinct edits, both from the 35-atom start. Both improved on
the fresh one-hot contact score, with changes of −0.00914 and
−0.01768 relative to the shared founder. Three starts produced
the same hard molecule for the full trajectory in both arms.
The comparison establishes that the exported runtime works in
Mosaic. The four encoded starts give limited evidence about
relative optimization quality, especially at other step sizes.

The downloaded archive is `results-30617426.tgz` with SHA-256
`b4ca40946b56ef285ac982078875d8633b4a6d50b161f3a1c570cd9c5b4b4062`.

## Normalized latent updates

DTU job **30618954** repeats the four matched starts, the
33 optimization scorer calls per arm and all discrete rescoring
with `--normalized-step 0.20`. Each step follows the negative
gradient with an L2 length capped at 0.20. The normalization
floors the denominator at `1e-8`. The trace records both the
raw gradient norm and the actual latent displacement. Each
arm uses the same key schedule and fixed scorer context as in
the first comparison.

The one-hour A10 submission uses source bundle SHA-256
`a8dc47e6864a02accdc8eabd0c0bdb96dbc0350f9b16372e79aad48c50503d58`.
