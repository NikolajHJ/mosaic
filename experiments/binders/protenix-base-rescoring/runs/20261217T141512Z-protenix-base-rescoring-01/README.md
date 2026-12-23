# 20261217T141512Z-protenix-base-rescoring-01

Prepared on 17 December 2026 for Protenix-Base rescoring on DTU HPC. Read
`results/binders/posebusters-scoring/20261211T105435Z-grouped-binding-controls-01/scores.tsv` and the corresponding prepared target inputs.
The selection requires finite Vina, Boltz affinity and Boltz binder probability.

The shared paths visible to the account exposed no matching checkpoint. Stage
`protenix_base_default_v1.0.0` from [Protenij's pinned model repository](https://huggingface.co/nickrb/protenij/tree/81a257b61a82a17c41a7c20638460c04c29d97ad)
into `/work3/s235058/mosaic/cache/protenix/81a257b61a82a17c41a7c20638460c04c29d97ad`. Both SHA-256 values come from the pinned repository's file
metadata. Set the Hugging Face and XDG caches under `/work3/s235058/mosaic/cache`.
The existing native CCD and cluster assets stay at `results/releases/20261202T133926Z-vae-vina-contact-01-source/cache/protenix`.

Commands, scheduler evidence, the selection and derived scores belong in
`results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/`. No scoring experiment ran during preparation.

## Checkpoint staged and pilot prepared

Staging job 30817116 completed at 15:17:24 Copenhagen time on 17 December.
Both checkpoint files passed SHA-256 verification. Checkpoint and download
cache writes used `/work3`. Standard cache links point to the verified
weights and the previously staged data assets.

```bash
export MOSAIC_CACHE_DIR=/work3/s235058/mosaic/cache
export HF_HUB_OFFLINE=1
# In Mosaic Python on an allocated node:
# from mosaic.models.protenix import ProtenixBase
# model = ProtenixBase()
```

The pilot is a single A100 job with the matched longest, middle and shortest
protein inputs. The launch uses the existing runtime and pins the Base path.
```bash
bsub -q gpua100 -J mosaic-protenix-base-pilot -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 0:15 -o 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/pilot.%J.out' -e 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/pilot.%J.err' bash 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/run.sh' pilot
```

Pilot job **30817730** was submitted to `gpua100`. The selection contains
1,215 ligand assignments across 113 proteins, including 112 positives and
1,103 negative controls. The 38 planned batches preserve protein groups.

## Production launch commands

Production uses a 38-element array with at most ten A100 jobs running
at once. It waits for the pilot to produce all four Base scores on each
representative input. The CPU collector waits for all array elements to
end and explicitly records unavailable scores.

```bash
bsub -q gpua100 -J 'mosaic-protenix-base[1-38]%10' -n 4 -gpu 'num=1:mode=exclusive_process' -R 'span[hosts=1] rusage[mem=10GB]' -W 0:45 -w 'done(30817730)' -o 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/score.%J.%I.out' -e 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/score.%J.%I.err' bash 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/run.sh' score
# Set array_id to the job ID from the previous command.
bsub -q hpc -J mosaic-protenix-base-collect -n 1 -R 'rusage[mem=2GB]' -W 0:06 -w "numended($array_id, == 38)" -o 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/collect.%J.out' -e 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/collect.%J.err' bash 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/run.sh' collect
```

Production A100 array **30817771** and CPU collector **30817772** were
accepted. The array waits on pilot **30817730**. The collector waits on all
38 array elements.

An offline CPU smoke check verifies the regular `ProtenixBase()` entry point
using the work3 cache aliases. It loads weights without scoring ligands.
```bash
bsub -q hpc -J mosaic-protenix-base-load -n 1 -R 'rusage[mem=8GB]' -W 0:06 -o 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/load.%J.out' -e 'results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/load.%J.err' env JAX_PLATFORMS=cpu PYTHONPATH=src MOSAIC_CACHE_DIR='/work3/s235058/mosaic/cache' HF_HOME='/work3/s235058/mosaic/cache/huggingface' XDG_CACHE_HOME='/work3/s235058/mosaic/cache/xdg' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u -c 'from mosaic.models.protenix import ProtenixBase; model = ProtenixBase(); print("Mosaic ProtenixBase loaded from work3")'
```

The first load-check job 30817773 exited before Python ran because LSF
reparsed the inline command. Retry with `results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/check-load.sh`.

Offline loader retry 30817775 completed at 15:55:28 Copenhagen time on
17 December. The normal Mosaic `ProtenixBase()` API loaded successfully
using `MOSAIC_CACHE_DIR=/work3/s235058/mosaic/cache`. At handoff the GPU pilot was
pending because the A100 queue reached its slot limit. No Base scores had
been observed. The array and collector retain their dependencies.

## Observed outcome and partial pairwise visualization — 20261222T083443Z-base-pairwise-01

Collector 30817772 completed on 19 December at 14:31:41 Copenhagen time.
Only two assignments have all four Base scores. Pilot 30817730 exited on
17 December at 20:28:22 after a CUDA allocation failure for the 597-residue
input. No production score logs exist. The available results are partial.
Prepared a CPU pairwise render using Vina, both Boltz scores and the four Base
columns. Its title identifies coverage and each scatter panel gives its n.
Plot command and input evidence are in `results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/figures/20261222T083443Z-base-pairwise-01/`. No model was rerun.

CPU render job 30959783 completed at 09:35:25 Copenhagen time on 22 December.
The PNG `results/binders/protenix-base-rescoring/20261217T141512Z-protenix-base-rescoring-01/figures/20261222T083443Z-base-pairwise-01/score-pairs-base.png` was copied to the local workspace.
Base panels include two positive binders and zero controls. Vina/Boltz-only
comparisons retain all 1,215 assignments. No scoring job was resubmitted.
