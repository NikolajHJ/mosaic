# Run the coordinated VAE from a Mosaic checkout

Use the `codex/vae-training` branch. The coordinated control and its
experimental bond heads are regular Git files. This setup needs neither
Git LFS nor access to the original training account. The commands here
leave Mosaic's published inference provider and its default weights
unchanged.

After installation, see [research methods](research-methods.md) to run
the newer `graph`, `competition` and `gated` decoders or differentiate
through their bond logits. The `compare` and `study` commands below
cover the earlier `one` and `two` line-graph heads.

## Install and sample on CPU

From an existing Mosaic checkout, create a separate worktree to leave
your current branch and edits in place.

```sh
git fetch origin codex/vae-training
git worktree add --detach ../mosaic-vae FETCH_HEAD
cd ../mosaic-vae/training/vae
```

Alternatively, start with a new checkout.

```sh
git clone --single-branch --branch codex/vae-training https://github.com/NikolajHJ/mosaic.git mosaic-vae
cd mosaic-vae/training/vae
```

Run all remaining commands from `training/vae`. Use Python 3.11 or
later and a separate environment. For Linux or macOS, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
export OMP_NUM_THREADS=4
```

For Windows PowerShell, run

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
$env:OMP_NUM_THREADS = "4"
```

Check the setup and generate eight matched draws per decoder.

```sh
python -m pytest -q tests/training/test_portable.py tests/training/test_line_bond.py
python -m experiments.vae.portable infer
python -m experiments.vae.portable infer --head one
python -m experiments.vae.portable infer --head two
```

The default is the frozen control, seed 42, on CPU. Change `--seed`,
`--count` or `--device cuda` as needed. Each output is a JSON object.
Each attempted graph has a canonical SMILES or a failure reason.
Failures count in the denominator. The small sample checks installation
and checkpoint loading. Use the full panels to compare validity.

## Use the relaxed output in your own PyTorch code

The sample command hardens the graph. To differentiate through the
decoder, keep its logits and enable gradients on the latent instead.
One model and one optional head produce each graph. Omit the call to
`head` to use the control alone.

```python
import torch
from experiments.vae.portable import ASSETS, load_control, load_head

model = load_control(ASSETS / "checkpoint.pt", "cpu")
head = load_head(model.spec, ASSETS / "two-3000.pt", "two", "cpu")
z = torch.randn(1, model.config.latent, requires_grad=True)
raw = head(model.decode(z))
p_bond = raw.symmetric_bond_logits.softmax(-1)
# Dummy scalar for checking autograd only.
g, = torch.autograd.grad(p_bond[..., 1].sum(), z)
print(g.shape, g.norm().item())
```

For actual scoring, handle padding, occupancy and self-bonds in the
scorer adapter. The example sum only checks the path back to the latent.

## Evaluate or retrain

For a GPU run, install a PyTorch build compatible with the GPU and
driver in this environment. Check architecture support on the allocated
worker, particularly for older GPUs such as the V100.

```sh
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
python -m experiments.vae.portable infer --device cuda --head two
```

Choose a new output directory. To evaluate the **saved heads**, run

```sh
python -m experiments.vae.portable compare --output ./comparison
```

This uses the same 50,000 Gaussian draws and 2,048 reconstruction rows
for each decoder. It skips training and uses CUDA by default.
`--device cpu` also works but requires substantially more time.

The primary validity score uses the sanitized graph. If RDKit cannot
read back its canonical SMILES, the evaluator reproduces the same
batch, checks the identity and counts motifs on the graph itself.
It saves the labels in `smiles-exceptions.json` and reports
`valid_and_readable` separately. No repair is applied.

To **retrain both heads from scratch** and then evaluate them, run

```sh
python -m experiments.vae.portable study --output ./study
python -m experiments.vae.portable infer --head two --head-dir ./study
```

Training requires CUDA. The original study requested one 32 GiB V100,
four CPU cores and eight hours. Only the added heads receive gradients.
The training bank comes from 96,000 generated graphs. Both heads see
the same minibatches for 3,000 steps. The validation bundle is used
only to measure reconstruction. No repair or retries are applied to
the first argmax graphs at evaluation. See the
[study protocol](line-bond-study.md) for the seeds and comparison design.

On DTU, launch either command inside your own scheduled allocation.
LSF must expose one assigned GPU directly or through consistent numbered
task mappings. The included [resolver](cuda_ownership.py) sets
`CUDA_VISIBLE_DEVICES` from that allocation before the CUDA check. If
visibility is missing or ambiguous, resolve it through the scheduler
before continuing. Place outputs in your own home or work3 directory.
The [output quota check](output-storage.md) applies to scheduled runs
on DTU. The portable entry point does not invoke the original submission
template or read an account-specific config.

Read `inputs.json` for hashes and software versions. A completed run
writes `comparison.json` with paired differences, plus per-panel
`draws.json` and `summary.json`. If training finished but reporting
failed, rerun `compare --head-dir ./study --output ./comparison-new`
to reuse the two final heads. Software and hardware differences can
change decisions near ties and RDKit sanitization outcomes. Record
the Git revision together with the results.

## Included files and scope

The [portable runner](portable.py) locates the files in
[`models/vae/coordinated_control`](../../../../models/vae/coordinated_control)
relative to the checkout and checks their SHA-256 digests before use.

| File | Purpose | SHA-256 |
|---|---|---|
| `checkpoint.pt` | Frozen VAE at update 650422, including graph schema and model config | `f0d9c843460f81227c5a4e2a9e55e07570efdad0208d70ed2fa0752dcf308859` |
| `one-3000.pt` | One-pass head | `dce4d22d3f3d71de95c1c23d3ca418d74e1974aedc7d800a0ae8bf235060a2ee` |
| `two-3000.pt` | Two-pass head | `02829d058282fba00902d8b9c8030bc8e6904e435de6af7eeb8e2977efb95960` |
| `validation.pt.gz` | 4,054 distinct PubChem validation rows for both reconstruction panels | `5164d25c69e60a9ad3ebee29f266bf3066d608b5f819ddafd5d3e4461eb3823b` |

The parent checkpoint may contain paths and other metadata from its
training account. Loading the VAE does not follow those paths. The
validation bundle includes the original row indices, graph labels,
canonical SMILES and enough split metadata to reproduce the sampling.

Use `--checkpoint`, `--validation` or `--head-dir` to supply files
elsewhere. The control digest must always match. Outside the bundled
directory, locally trained heads and regenerated panels are accepted
after metadata and shape checks. Use only trusted files.

Only maintainers rebuilding the bundle need the original balanced
corpus. The [exporter](validation_bundle.py) reads its validation split.

```sh
python -m experiments.vae.validation_bundle "$BALANCED_CORPUS" ./validation.pt.gz
```

The bundle cannot support full VAE pretraining, production resume or
fitting a prior on the training posterior. Those require additional
data and the assets described in the [training README](../../README.md).
