#!/usr/bin/env python3
"""Official SynFormer (reference-ligand synthesizable analog) baseline across the 8 thesis targets.

Follows DBMol Table 1 & Sec. C.5/C.6 protocol:
  - Uses official pretrained SynFormer checkpoint (`sf_ed_default.ckpt`) + preprocessed Enamine
    `fpindex.pkl` and `matrix.pkl` from `whgao/synformer`.
  - Conditions on each target's crystallized reference ligand (`reference.sdf`).
  - Uses `WorkerNoStop` / `StatePool` with `factor=32` (`search_width=32`),
    `max_active_states=128` (`exhaustiveness=128`), `max_evolve_steps=12`, `time_limit=300`,
    and collects up to `100` unique synthesizable products per target.
  - Draws `eval_count=16` uniformly at random from the 100 generated molecules for 5-oracle parity
    (zero Boltz/AF3/Vina post-selection).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from omegaconf import OmegaConf
from rdkit import Chem


DEFAULT_TARGETS = ["21er", "9o0z", "9tht", "36en", "2p15", "3zme", "4zzn", "2iok"]
DEFAULT_FIX_DIRS = (
    "/work3/s224177/research_v4_20261222/fixtures:"
    "/work3/s224177/research_v4_20261222/fixtures_v414:"
    "/work3/s224177/overnight_20261217/scoring/fixtures"
)


def find_fixture(fix_dirs: str, target: str) -> Path:
    for d in fix_dirs.split(":"):
        p = Path(d) / target
        if (p / "reference.sdf").is_file():
            return p
    raise FileNotFoundError(f"Fixture not found for target={target} in {fix_dirs}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--synformer-root",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/synformer"),
    )
    ap.add_argument(
        "--model-path",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/synformer/data/trained_weights/sf_ed_default.ckpt"),
    )
    ap.add_argument(
        "--fpindex",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/synformer/data/fpindex.pkl"),
    )
    ap.add_argument(
        "--rxn-matrix",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/synformer/data/matrix.pkl"),
    )
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--search-width", type=int, default=32)
    ap.add_argument("--exhaustiveness", type=int, default=128)
    ap.add_argument("--max-evolve-steps", type=int, default=12)
    ap.add_argument("--time-limit", type=int, default=300)
    ap.add_argument("--select-valid", type=int, default=100)
    ap.add_argument("--eval-count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s_root = str(args.synformer_root)
    if s_root not in sys.path:
        sys.path.insert(0, s_root)

    from synformer.chem.mol import Molecule
    from synformer.models.synformer import Synformer
    from synformer.sampler.analog.state_pool import StatePool, TimeLimit

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[SynFormer] Loading {args.model_path.name} on {device}...", flush=True)
    ckpt = torch.load(args.model_path, map_location="cpu", weights_only=False)
    config = OmegaConf.create(ckpt["hyper_parameters"]["config"])
    model = Synformer(config.model).to(device)
    model.load_state_dict({k[6:]: v for k, v in ckpt["state_dict"].items()})
    model.eval()

    print(f"[SynFormer] Loading fpindex ({args.fpindex}) and rxn_matrix ({args.rxn_matrix})...", flush=True)
    with args.fpindex.open("rb") as fh:
        fpindex = pickle.load(fh)
    with args.rxn_matrix.open("rb") as fh:
        rxn_matrix = pickle.load(fh)
    print("[SynFormer] Assets loaded OK.", flush=True)

    out_targets: dict[str, dict] = {}
    eval_manifest: list[dict] = []

    for idx, target in enumerate(args.targets):
        fdir = find_fixture(args.fix_dirs, target)
        ref_rdmol = Chem.SDMolSupplier(str(fdir / "reference.sdf"), removeHs=True)[0]
        ref_smi = Chem.MolToSmiles(ref_rdmol, canonical=True)
        mol_obj = Molecule(ref_smi)

        target_seed = args.seed + idx * 1009
        torch.manual_seed(target_seed)
        np.random.seed(target_seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(target_seed)

        t0 = monotonic()
        sampler = StatePool(
            fpindex=fpindex,
            rxn_matrix=rxn_matrix,
            mol=mol_obj,
            model=model,
            factor=args.search_width,
            max_active_states=args.exhaustiveness,
            sort_by_score=True,
        )
        tl = TimeLimit(args.time_limit)
        steps_done = 0
        for _ in range(args.max_evolve_steps):
            if tl.exceeded():
                break
            try:
                sampler.evolve(gpu_lock=None, show_pbar=False, time_limit=tl)
                steps_done += 1
            except TimeoutError:
                break

        df = sampler.get_dataframe()
        rows = df.to_dict(orient="records") if len(df) > 0 else []
        valid_rows: list[dict] = []
        seen: set[str] = set()
        for r in rows:
            smi = str(r.get("smiles", ""))
            m = Chem.MolFromSmiles(smi)
            if m is None or "." in smi:
                continue
            canon = Chem.MolToSmiles(Chem.RemoveHs(m), canonical=True)
            if canon in seen:
                continue
            seen.add(canon)
            valid_rows.append(
                {
                    "smiles": canon,
                    "ref_sim": float(r.get("score", 0.0)),
                    "num_steps": int(r.get("num_steps", 0)),
                    "synthesis": str(r.get("synthesis", "")),
                }
            )
            if len(valid_rows) >= args.select_valid:
                break

        selected_100 = [r["smiles"] for r in valid_rows]
        rng = np.random.default_rng(target_seed + 77)
        perm = rng.permutation(len(selected_100)).tolist() if selected_100 else []
        eval_slice = [selected_100[i] for i in perm[: args.eval_count]]
        mean_sim = float(np.mean([r["ref_sim"] for r in valid_rows])) if valid_rows else 0.0
        max_sim = float(max([r["ref_sim"] for r in valid_rows])) if valid_rows else 0.0
        elapsed = round(monotonic() - t0, 2)

        out_targets[target] = {
            "target": target,
            "ref_smiles": ref_smi,
            "seed": target_seed,
            "evolve_steps_done": steps_done,
            "raw_products": len(rows),
            "selected_count": len(selected_100),
            "mean_ref_sim": round(mean_sim, 4),
            "max_ref_sim": round(max_sim, 4),
            "selected_100": selected_100,
            "eval_smiles": eval_slice,
            "records": valid_rows,
            "elapsed_s": elapsed,
        }
        for r_idx, smi in enumerate(eval_slice, 1):
            eval_manifest.append(
                {
                    "target": target,
                    "arm": "SynFormer",
                    "role": "SynFormer",
                    "rank": r_idx,
                    "smiles": smi,
                    "name": f"synformer_{target}_{r_idx:02d}",
                }
            )
        print(
            f"[SynFormer] {target:5s} steps={steps_done:2d} raw={len(rows):4d} "
            f"sel={len(selected_100):3d} mean_sim={mean_sim:.3f} max_sim={max_sim:.3f} "
            f"elapsed={elapsed}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "SynFormer",
        "checkpoint": str(args.model_path.name),
        "protocol": (
            f"Official SynFormer analog projection (sf_ed_default.ckpt, search_width={args.search_width}, "
            f"exhaustiveness={args.exhaustiveness}, time_limit={args.time_limit}s, "
            f"max_evolve_steps={args.max_evolve_steps}, random eval draw from top-{args.select_valid} analogs)"
        ),
        "targets": out_targets,
        "eval_manifest": eval_manifest,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} ({len(eval_manifest)} eval entries)", flush=True)


if __name__ == "__main__":
    main()
