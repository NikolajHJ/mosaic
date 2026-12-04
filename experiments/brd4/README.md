# BRD4 experiments

**Use Protenix Base (`protenix_base_default_v1.0.0`) for new small-molecule benchmarks and results used in the final report.** Reserve Tiny for fast iteration, smoke tests and explicitly labeled historical replays. Keep existing runs and their original manifests unchanged. Report the scorer version and compare methods within the same model. The saved Stage 1 baseline uses Tiny. Copy its configuration and set `model: protenix-base` and a new output directory for a new comparison.

[Stage 1 baseline](stage1-baseline/README.md) tests whole-domain contact optimization.
