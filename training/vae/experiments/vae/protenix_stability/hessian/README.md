# One full-Hessian latent update on BRD4

How long does one dense curvature estimate take, and does its proposed update lower the frozen Protenix-Tiny objective?

## Objective and update

The starting point is step 0 of the seed-17 sweep, saved in arm 07's first raw block. It is the common founder across learning rates, selected independently of its Hessian. The VAE from checkpoint 633116 decodes all 256 FP32 coordinates. Protenix-Tiny scores the relaxed graph at its original 25 occupied slots, with 19 pocket residues, model key 17, temperature 1 and zero noise. The stability configuration gives the repair loss weight 1. The founder is already valid, so its fixed repair bundle contributes zero throughout the update. The runner verifies the saved atom, charge and bond labels.

The archived PyTorch–JAX bridge supplies first derivatives. For each coordinate, the runner takes the difference between two complete latent gradients at offsets ±0.0025 and divides by the represented FP32 coordinate separation. The probes run sequentially on one GPU. This is a single-scale finite-difference estimate of every entry. The experiment saves the raw matrix, the symmetrized matrix, and all 512 probe gradients and losses for inspection.

The solve uses the symmetrized matrix in FP64. It adds a scalar diagonal shift to put the smallest eigenvalue above a floor of 0.001 times the spectral radius (absolute minimum 1e-12). If needed, bisection increases the shift until the step has L2 norm at most 0.5. Trial scales start at 1 and halve down to 1/256. Acceptance requires a valid hard graph, predicted descent under the unshifted quadratic model, and a measured total loss decrease greater than 1e-7. At most one step can be accepted. Each distinct endpoint hard graph also gets a one-hot score in the same slot and pocket context.

## Run

The November 26 stability runtime contains the exact decoder, objective, worker and replay helpers used here. Its SHA-256 is `3c08dcd2413bd24a96040eee71ebe082698eede5ee6caaef298fec0c167981fc`. The launcher extracts that capsule into the new run directory, verifies the inputs and overlays just the two experiment modules. The frozen checkpoint, saved latent and native context remain external assets. The L40S profile requests four CPU cores, 4 GiB per core, a single exclusive-process GPU with MPS disabled, and 25 minutes.

On DTU, stage `curvature.py`, `one_update.py` and `run.sh` into a new empty directory on the filesystem used by the archived study. The following commands assume the staged directory is the current working directory and `MOSAIC_SOURCE` points to the exploratory Mosaic checkout with the shared capacity helper.

```bash
set -eu
root=$(pwd -P)
python3 -B "$MOSAIC_SOURCE/scripts/hpc/storage_accounting.py" \
    --output-root "$root" --cap-mib 64 --file-cap 1800 > storage.json
sha256sum curvature.py one_update.py run.sh > sources.sha256
manifest_sha=$(sha256sum sources.sha256 | cut -d' ' -f1)
bsub -J vae-full-hessian -q gpul40s -W 00:25 -n 4 \
    -R 'span[hosts=1] rusage[mem=4096]' \
    -gpu 'num=1:mode=exclusive_process:j_exclusive=yes:mps=no' \
    -env 'all,~CUDA_VISIBLE_DEVICES,~CUDA_MPS_PIPE_DIRECTORY,~CUDA_MPS_LOG_DIRECTORY,~CUDA_MPS_ACTIVE_THREAD_PERCENTAGE' \
    -oo "$root/worker.%J.out" -eo "$root/worker.%J.err" \
    /bin/bash "$root/run.sh" "$root" "$manifest_sha"
```

The maximum budget is 1 center + 512 probes + 9 trials + 2 distinct hard graphs, or 524 native calls. Input validation, hard decoding and eigensolving take no additional native calls. The archive's native worker blocks until the loss and VJP reach the CPU. Wall-clock measurements therefore include the native work and process boundary. The first center includes JIT compilation. The worker also records a wall clock around the full setup and Python command.
