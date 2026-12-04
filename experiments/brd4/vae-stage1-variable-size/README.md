# Variable-size Stage 1 VAE for the BRD4 JQ1 pocket

Compare count changes driven by the frozen decoder with count changes selected
by the frozen Protenix-Tiny contact objective. The fixed-size control is the
[LR 1 arm of the original sweep](../vae-stage1-pocket-lr-sweep/README.md).
The first comparison uses 25-atom starts, matched seeds 17, 29, and 41, LR 1,
the BRD4 chain A pocket, and a 100-update budget.

The threshold policy activates slots with absent probability below 0.50 after
each latent update. If fewer than two slots meet the cutoff, it uses the two
most occupied slots to meet the scorer's input minimum. The add/remove policy
scores the current, one-atom addition, and one-atom removal graphs at the
updated latent with the same model key. It keeps the lowest-loss option and
favors the current active set on a tie. A move beyond the scorer minimum or
decoder capacity is unavailable.

The optional penalty is `size_penalty_weight * (count - n_atoms)^2`.
Add/remove uses the actual candidate count. Threshold mode uses the VAE's
differentiable expected count in the latent gradient. Both modes pass compact
graphs to the existing scorer.

## Files and entry point

- [VAE.yaml](../../../configs/VAE.yaml) selects the sizing policy under `vae_size`.
- [Variable-size optimizer](../../../src/mosaic/small_molecule/VAE/variable_size.py)
  owns occupancy, candidate selection, and packed variable-size trajectories.
- [Stage 1 pipeline](../../../src/mosaic/small_molecule/Stage1/pipeline.py)
  reuses one prepared Protenix context per scored atom count.

For a later authorized run, use the usual general YAML with a fresh
`output_dir` for each arm. Set `vae_size.mode` in `configs/VAE.yaml` to
`fixed`, `threshold`, or `add_remove`. The shipped default is `fixed`.
For a threshold arm, use the default cutoff of 0.50. For add/remove,
set `size_penalty_weight` to 0.0 or 0.001. Run the existing command from the
checkout root inside an allocated DTU HPC GPU job:

```bash
PYTHONPATH=src .venv/bin/python -m mosaic.small_molecule.generate_molecule \
  --general-config PATH_TO_GENERAL_YAML \
  --stage-config configs/VAE.yaml
```

The trace records occupied slots, raw contact loss, size penalty, and the
previous resize decision. Add/remove decisions include every scored candidate
and its separate losses. Variable-size `trajectory.npz` uses
`format=variable_vae_v1`, concatenated `X`, `E_upper`, and `vae_slots`, and
per-state boundaries in `atom_offsets` and `bond_offsets`. Slot IDs refer to
decoder indices starting at zero. Fixed-size trajectories retain their
existing stacked format. The existing viewer is for stacked trajectories.

## Optional Hessian update

Set `vae_hessian.enabled: true` in the same VAE.yaml. The default uses
first-order latent updates. The [VAE Hessian module](../../../src/mosaic/small_molecule/VAE/hessian.py)
reuses the dense central differences and damped Newton solve from
`codex/protenix-latent-full-hessian` at
`dee6428936dcfa70f9cdd5fdbde9409ce604e970`. Probes use the current occupied
slots and model key. The differentiable expected-count penalty, when used
in threshold mode, participates in the probe gradients. Discrete resizing
happens after the displacement.

The default finite-difference offset is 0.0025. The configured learning rate
scales the gradient in the damped solve, with a default L2 step limit of 0.5.
The trace records the number of probes, diagonal shift, and spectrum
diagnostics. With `vae_hessian.method: dense`, a 256-dimensional update
requires 512 extra gradient evaluations. Select `block_krylov16` to use the
source branch's rank-16 approximation with the same damped solve in the
projected space. It uses 32 gradient evaluations for a nonzero center
gradient. The current scorer evaluates those probes serially. The branch's
experimental trial ladder and repair policy are outside this integration.

## Status

The [12-arm comparison](runs/20261203T100734Z-vae-size-01/README.md) was submitted
on 3 December 2026 as array 30564409 on L40S.
See the [experiment ledger](../../../docs/experiment_ledger.md).

## Krylov comparison

The [matched rank-16 Krylov array](runs/20261203T101316Z-vae-size-krylov-01/README.md) was submitted as array 30564470 with identical starts and sizing policies.
