# Run rank-16 Newton on BRD4

**Use Protenix Base (`protenix_base_default_v1.0.0`) for new small-molecule benchmarks and results used in the final report.** Reserve Tiny for fast iteration, smoke tests and explicitly labeled historical replays. Keep existing runs and their original manifests unchanged. Report the scorer version and compare methods within the same model. The GPU example defaults to `--protenix base`. Use `--protenix tiny` to select the archived scorer. Both reuse the same pocket and input features. The printed scorer identity and saved NPZ record the weights actually used. The original contract describes Tiny. Its learning rates are starting values for Base and have not been tuned for Base.

Run these commands from the root of your Mosaic checkout on `main`. Use Python 3.12. The example uses PyTorch for the frozen VAE on CPU and JAX for the scorer. You can start with the VAE already in the repository.

## Windows CPU check

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first, then run in PowerShell.

```powershell
uv venv --no-project --python 3.12 .venv-brd4
uv pip install --python .venv-brd4/Scripts/python.exe torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-brd4/Scripts/python.exe jax==0.11.1 equinox==0.13.8 rdkit
.venv-brd4/Scripts/python.exe examples/brd4_hessian/run.py --smoke
```

The check loads and validates the archived inputs, decodes a ligand, takes one rank-16 Newton update, and prints JSON with relaxed and argmax losses, validity, and acceptance. Expect a final record with `"update": 1` and 32 gradient probes. This check uses an analytic loss and needs no Protenix assets.

## Score with Protenix on Linux or WSL2

Use Linux with an NVIDIA GPU, or WSL2 on a Windows machine with an NVIDIA GPU. Check driver and CUDA requirements in the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu). Run these commands in the Linux shell at the root of the checkout.

```bash
uv venv --no-project --python 3.12 .venv-brd4-linux
uv pip install --python .venv-brd4-linux/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-brd4-linux/bin/python 'jax[cuda12]==0.11.1' equinox==0.13.8 \
  'protenix @ git+https://github.com/escalante-bio/protenij.git@97cf8172f61829681582f06de7052485bc94eae4'
.venv-brd4-linux/bin/python examples/brd4_hessian/run.py --download-assets --updates 1
```

The first GPU run downloads about 2 GB for Base or 1 GB for Tiny in [pinned Protenix assets](https://huggingface.co/nickrb/protenij/tree/81a257b61a82a17c41a7c20638460c04c29d97ad) to `~/.cache/mosaic/protenix` and verifies their hashes. Reuse that cache and omit `--download-assets` for later runs. Use `--cache PATH` for an existing cache.

Set `--optimizer hessian --rank 16` to select the example's default optimizer. Use `--optimizer sgd` for SGD. Use the same `--seed` for a matched starting point. The defaults use the historical learning rates and `--lr` overrides them. Hessian mode has gradient clipping, step clipping and backtracking. The example evaluates the 32 rank-16 probes serially. Pass `--save run.npz` to save the final latent and graph to a new file.

## Use your own VAE

Append `--checkpoint /path/to/your-runtime.pt` to either run command. Supply a Mosaic TorchScript runtime with `vae.json`, `encode` and `decode`, and capacity for 25 heavy atoms. If you have a compatible DBMol training checkpoint, run this exporter from your original training environment and pass the resulting runtime to the example.

```bash
python models/dbmol-vae/export.py /path/to/checkpoint.pt /path/to/your-runtime.pt
```

## Archived experiment inputs

The [input directory](inputs) contains the pocket definition, prepared context, reference contract, experiment plan and their original SHA-256 checksums. The example scores contacts to the 19 BRD4 residues within 6 Å of JQ1 in chain A of PDB 3MXF. The archived contract and native settings retain the DTU paths for reference.

The [100-seed research protocol](https://github.com/NikolajHJ/mosaic/blob/7f05952/training/vae/experiments/vae/protenix_stability/hessian/cohort.md) uses a different decoder interface with formal charges and a larger element vocabulary, checkpoint 633116, and batched probes. This example uses the portable Mosaic runtime and its six neutral element categories. Use the research protocol and original checkpoint when reproducing those trajectories.

The [Base gap study](https://github.com/NikolajHJ/mosaic/blob/6a1d214/training/vae/experiments/vae/protenix_stability/hessian/base-gap.md) uses that research decoder with three valid starts, a channel ablation and four optimization arms.
