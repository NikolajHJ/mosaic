# 20261126T095015Z-vae-stage1-03 — Stage 1 VAE smoke test via a100sh

- Experiment [BRD4 JQ1-pocket Stage 1 VAE](../../README.md)
- Actor Codex
- Authorization User requested launch on the least-waiting HPC GPU
- Prepared 2026-11-26T09:50:43+00:00
- Parent [attempt 02](../20261126T094900Z-vae-stage1-02/README.md) was rejected at LSF submission
- Planned DTU shared A100 through a100sh. The process is capped at one hour,
  uses one GPU and sets the VAE CPU thread count to one.
- Job, start and scientific outcome are pending at preparation

The runner uses the same model assets, seed, pocket and 100-update protocol.
The attempt config changes only the output directory. JAX memory
preallocation is disabled on the shared node.

## Source and inputs

HPC source base `9d3a001ec767164379f99a48720421c1465127e0`. The uncommitted
runnable changes are in `results/releases/20261126T095015Z-vae-stage1-03-source-overlay.tar.gz` with SHA-256 `8ae1fa4309f764b1b6d359b3ffa3ba6bf07094cf03e3772aa812e795c478d182`.
[Source and input digests](source-and-inputs.sha256) bind the runtime inputs.
Manifest SHA-256 `88c198e7b2e9c75cebddabc8a30bad0d7befd69d3a7e44d958179903b8e95b43`. The [first run record](../20261126T093550Z-vae-stage1-01/README.md)
records the installed interpreter and model runtime versions.

## Planned commands

```bash
a100sh
cd /zhome/10/4/206201/Bachelor/mosaic
env CUDA_VISIBLE_DEVICES=<selected-GPU> XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 PYTHONPATH=src \
  timeout --kill-after=30s 1h .venv/bin/python -u -m mosaic.small_molecule.generate_molecule \
  --general-config experiments/brd4/vae-stage1-pocket/configs/general-03.yaml --stage-config configs/VAE.yaml
```

Planned console log `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/model.log`. Stage 1 outputs
go to `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/stage1/`.

## Allocation and model start

Requested after 2026-11-26T09:50:57Z with `a100sh` from the DTU login shell.
LSF job 30389078 on gpua100i was submitted at 2026-11-26T09:51:01Z
and started at 2026-11-26T09:51:03Z on n-62-12-19, a two-second queue wait.
The site wrapper allocated one CPU slot and reported both shared 40 GB A100s.
GPU 0 was idle, with zero used MiB, and the model was restricted to it.
See `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/allocation-start.txt`.

Model process started at 2026-11-26T09:51:34Z from the Mosaic checkout root.
Actual command:

```bash
env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 PYTHONPATH=src timeout --kill-after=30s 1h .venv/bin/python -u -m mosaic.small_molecule.generate_molecule --general-config experiments/brd4/vae-stage1-pocket/configs/general-03.yaml --stage-config configs/VAE.yaml
```

## Terminal outcome

Model exit 0 at 2026-11-26T09:58:05Z. LSF job 30389078 reached DONE at
2026-11-26T09:58:28Z after release of the GPU shell. The manifest and traces
verify 100 updates, 101 saved states, 21 discrete readouts and the 19-residue
pocket. The terminal graph checkpoint matches the saved trajectory state. The
final latent is finite and all 100 latent gradients were nonzero.

| Metric | State 0 | State 100 | Maximum observed |
| --- | ---: | ---: | ---: |
| Soft contact | 0.150611 | 0.315017 | 0.444128 (state 26) |
| Raw discrete contact | 0.190153 | 0.293242 | 0.410360 (state 25) |

The starting discrete graph was connected and sanitized. Only one of the
21 readouts met both criteria. The connected final graph failed RDKit
sanitization. Latent optimization improved the soft contact objective for
this seed, with no valid connected argmax molecule in the sampled later states.

Artifacts `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/stage1/`, `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/model.log`,
`results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/scheduler-terminal.txt` and `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/verified-summary.json`.
Evidence manifest `results/brd4/vae-stage1-pocket/20261126T095015Z-vae-stage1-03/evidence.sha256` SHA-256 `d9f3d6a900dff1819c111a015ec959af6e1dd7bc597a6e8faa4d677019d4a7a9`.

## Handoff

Copied the completed results to the Windows workspace at the same repository-relative path. Verified all 17 files and the evidence manifest. The GPU allocation was released. The DTU session remains open in Mosaic.
