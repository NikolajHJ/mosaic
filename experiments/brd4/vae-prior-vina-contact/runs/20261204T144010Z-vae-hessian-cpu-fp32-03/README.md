# 20261204T144010Z-vae-hessian-cpu-fp32-03

Complete the [attached Hessian readout](../20261204T123042Z-vae-hessian-sdf-score-01/README.md) directly on
the existing interactive CPU. Reuse its saved Vina and Protenix scores.
The E5-2670 v3 CPU has AVX2 and no native BF16 support. Retry Boltz in FP32
after the emulated BF16 attempt spent over 20 minutes in structure prediction.
Preserve partial BF16 evidence. Model, input, seeds and sampling steps are
unchanged. No prediction ran while staging this wrapper.

Started at 2026-12-04T14:40:50Z on n-62-27-20 in 736692.hnode41.

## Completion

FP32 structure prediction took 6:18 and affinity took 12:46. The script produced the amended matrix directly in the interactive allocation.
