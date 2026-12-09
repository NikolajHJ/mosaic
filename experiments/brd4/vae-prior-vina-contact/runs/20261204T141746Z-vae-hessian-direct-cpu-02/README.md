# 20261204T141746Z-vae-hessian-direct-cpu-02

Run the [Hessian SDF readout](../20261204T123042Z-vae-hessian-sdf-score-01/README.md) directly on the existing
interactive CPU node. The GPU scheduler request 30584917 was canceled pending.
The worker uses CPU inference with the same model inputs, seeds and steps.
Fresh Vina docking already completed on the interactive CPU. No GPU ran.

```bash
JAX_PLATFORMS=cpu bash 'results/releases/20261204T141746Z-vae-hessian-direct-cpu-02-source/experiments/brd4/vae-prior-vina-contact/hpc/run_hessian_sdf.sh' predict
```

Files remain in the original readout folder. No model ran during preparation.

Started at 2026-12-04T14:18:13Z on n-62-27-20 in interactive allocation 736692.hnode41.
