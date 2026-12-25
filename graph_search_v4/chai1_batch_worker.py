"""Persistent single-process Chai-1 batch worker (loads TorchScript weights ONCE per batch).

Runs inside the `chai1` virtualenv (`python 3.11 + chai-lab==0.6.1`). Reads a JSON manifest of
`(cid, sequence, smi, msa_dir)` tasks, runs template-free Chai-1 inference with local `.aligned.pqt`
MSAs and ESM-2 embeddings, extracts the token-level PAE matrix (`pae.npy`) plus `ipTM`, `pTM`,
`aggregate_score`, and clash flags directly from `StructureCandidates`, and writes a summary JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

import numpy as np
import torch
import chai_lab.chai1 as chai1
from chai_lab.ranking.rank import get_scores


def _install_model_cache() -> None:
    """Memoize `chai1.load_exported` so all 6 TorchScript modules load ONCE per batch."""
    orig_load = chai1.load_exported
    cache: dict[tuple[str, str], object] = {}

    def _cached_load(comp_key: str, device: torch.device):
        k = (comp_key, str(device))
        if k not in cache:
            cache[k] = orig_load(comp_key, device)
        return cache[k]

    chai1.load_exported = _cached_load


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    man = json.loads(args.manifest.read_text())
    out_root = Path(man["out_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    recycles = int(man.get("num_trunk_recycles", 3))
    timesteps = int(man.get("num_diffn_timesteps", 100))
    seed = int(man.get("seed", 42))

    _install_model_cache()

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        device = "cuda:0"
        low_mem = vram_gb < 30.0
        print(f"  [CHAI-1 WORKER] GPU={props.name} sm_{props.major}{props.minor} VRAM={vram_gb:.1f}GB low_memory={low_mem}", flush=True)
    else:
        device = "cpu"
        low_mem = True
        print("  [CHAI-1 WORKER] WARNING: running on CPU", flush=True)

    results: dict[str, dict] = {}
    tasks = man["tasks"]
    for idx, t in enumerate(tasks, 1):
        cid = t["cid"]
        seq = t["sequence"]
        smi = t["smi"]
        msa_dir = Path(t["msa_dir"]) if t.get("msa_dir") else None
        cdir = out_root / cid
        cdir.mkdir(parents=True, exist_ok=True)
        fasta_p = cdir / "input.fasta"
        fasta_p.write_text(f">protein|name=A\n{seq}\n>ligand|name=B\n{smi}\n")
        pred_dir = cdir / "pred"
        pred_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        try:
            cand = chai1.run_inference(
                fasta_file=fasta_p,
                output_dir=pred_dir,
                use_esm_embeddings=True,
                use_msa_server=False,
                msa_directory=msa_dir,
                use_templates_server=False,
                num_trunk_recycles=recycles,
                num_diffn_timesteps=timesteps,
                num_diffn_samples=1,
                num_trunk_samples=1,
                seed=seed,
                device=device,
                low_memory=low_mem,
            )
            sc = get_scores(cand.ranking_data[0])
            pae_np = cand.pae[0].detach().cpu().float().numpy()
            pae_p = cdir / "pae.npy"
            np.save(pae_p, pae_np.astype(np.float16))
            cif_p = Path(cand.cif_paths[0]).resolve()

            # Pairwise protein-ligand ipTM if available, fallback to overall iptm
            iptm_val = float(np.asarray(sc["iptm"]).reshape(-1)[0])
            pcp = np.asarray(sc.get("per_chain_pair_iptm"))
            if pcp.ndim >= 2 and pcp.shape[-2] >= 2 and pcp.shape[-1] >= 2:
                pcp2 = pcp.reshape(-1, pcp.shape[-2], pcp.shape[-1])[0]
                ab_iptm = float(0.5 * (pcp2[0, 1] + pcp2[1, 0]))
            else:
                ab_iptm = iptm_val

            results[cid] = {
                "status": "ok",
                "cif_path": str(cif_p),
                "pae_path": str(pae_p.resolve()),
                "ptm": round(float(np.asarray(sc["ptm"]).reshape(-1)[0]), 4),
                "iptm": round(ab_iptm, 4),
                "global_iptm": round(iptm_val, 4),
                "aggregate_score": round(float(np.asarray(sc["aggregate_score"]).reshape(-1)[0]), 4),
                "has_clash": bool(np.asarray(sc["has_inter_chain_clashes"]).reshape(-1)[0]),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            print(
                f"  [CHAI-1 {idx}/{len(tasks)} {cid}] {results[cid]['elapsed_s']}s "
                f"ipTM={results[cid]['iptm']:.3f} pTM={results[cid]['ptm']:.3f} "
                f"agg={results[cid]['aggregate_score']:.3f} pae={list(pae_np.shape)}",
                flush=True,
            )
        except Exception as e:
            results[cid] = {"status": "failed", "reason": str(e)[:220]}
            print(f"  [CHAI-1 {idx}/{len(tasks)} {cid}] FAILED: {e}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
