#!/usr/bin/env python3
"""Official CGFlow Zero-Shot (3DSynthFlow pocket-conditional) baseline across the 8 thesis targets.

Follows Shen et al. (ICML 2025) & DBMol Table 1 protocol (`CGFlow-ZS`):
  - Uses official pretrained pose-prediction flow (`cgflow_crossdock.ckpt`) and pocket-conditional
    GFlowNet (`3dsynthflow_tacogfn.ckpt`) on the Enamine REAL synthesis environment.
  - Conditions on each target's exact `protein.pdb` and binding-pocket center (heavy-atom centroid of
    `reference.sdf`, matching DiffSBDD and DBMol).
  - Generates `select_valid = 100` valid synthesizable molecules per target (default `temperature=[16, 48]`,
    `subsampling_ratio=0.1`, `max_nodes=40`), with zero score-based post-selection.
  - Draws `eval_count = 16` uniformly at random from the valid pool for 5-oracle + DBMol-C.7 parity.
"""
from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch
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
        if (p / "protein.pdb").is_file() and (p / "reference.sdf").is_file():
            return p
    raise FileNotFoundError(f"Fixture not found for target={target} in {fix_dirs}")


def ref_centroid(sdf_path: Path) -> tuple[float, float, float]:
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=True)[0]
    conf = mol.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    c = pts.mean(axis=0)
    return (float(c[0]), float(c[1]), float(c[2]))


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--env-dir",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/cgflow/envs/enamine_synformer"),
    )
    ap.add_argument(
        "--flow-model",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/cgflow/weights/cgflow_crossdock.ckpt"),
    )
    ap.add_argument(
        "--gfn-model",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/cgflow/weights/3dsynthflow_tacogfn.ckpt"),
    )
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--num-samples", type=int, default=120, help="Raw samples per target to ensure >=100 valid")
    ap.add_argument("--select-valid", type=int, default=100)
    ap.add_argument("--eval-count", type=int, default=16)
    ap.add_argument("--temperature", type=int, nargs=2, default=[16, 48])
    ap.add_argument("--subsampling-ratio", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from synthflow.config import Config, init_empty
    from synthflow.pocket_conditional.sampler import PocketConditionalSampler

    print(
        f"[CGFlow-ZS] Loading flow={args.flow_model.name} gfn={args.gfn_model.name} "
        f"env={args.env_dir.name} on {args.device}...",
        flush=True,
    )
    set_seed(args.seed)
    config = init_empty(Config())
    config.env_dir = args.env_dir
    config.cgflow.ckpt_path = args.flow_model
    config.algo.action_subsampling.sampling_ratio = args.subsampling_ratio
    config.algo.max_nodes = 40
    config.algo.num_from_policy = args.batch_size
    sampler = PocketConditionalSampler(config, args.gfn_model, args.device)
    sampler.update_temperature("uniform", args.temperature)
    print("[CGFlow-ZS] Sampler ready.", flush=True)

    out_targets: dict[str, dict] = {}
    eval_manifest: list[dict] = []

    for target in args.targets:
        fdir = find_fixture(args.fix_dirs, target)
        pdb_p = fdir / "protein.pdb"
        sdf_p = fdir / "reference.sdf"
        center = ref_centroid(sdf_p)
        t_hash = zlib.crc32(target.encode("utf-8")) & 0xFFFF
        t_seed = args.seed + t_hash
        set_seed(t_seed)

        t0 = monotonic()
        sampler.set_pocket(pdb_p, center=center, ref_ligand_path=None, extract=True)
        raw_res = sampler.sample(args.num_samples)

        valid_smis: list[str] = []
        unique_smis: list[str] = []
        seen: set[str] = set()
        for rec in raw_res:
            smi = rec.get("smiles") or ""
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None or "." in smi:
                continue
            can = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
            valid_smis.append(can)
            if can not in seen:
                seen.add(can)
                unique_smis.append(can)

        pool = valid_smis[: args.select_valid]
        rng = np.random.default_rng(t_seed + 77)
        perm = rng.permutation(len(pool)).tolist() if pool else []
        eval_slice = [pool[i] for i in perm[: args.eval_count]]
        elapsed = round(monotonic() - t0, 2)

        out_targets[target] = {
            "target": target,
            "pocket_center": [round(x, 3) for x in center],
            "seed": t_seed,
            "attempted": len(raw_res),
            "valid_count": len(valid_smis),
            "valid_rate": round(len(valid_smis) / max(1, len(raw_res)), 4),
            "unique_valid": len(unique_smis),
            "selected_100": pool,
            "eval_smiles": eval_slice,
            "elapsed_s": elapsed,
        }
        for r_idx, smi in enumerate(eval_slice, 1):
            eval_manifest.append(
                {
                    "target": target,
                    "arm": "CGFlow_ZS",
                    "role": "CGFlow_ZS",
                    "rank": r_idx,
                    "smiles": smi,
                    "name": f"cgflow_zs_{target}_{r_idx:02d}",
                }
            )
        print(
            f"[CGFlow-ZS] {target:5s} raw={len(raw_res):3d} valid={len(valid_smis):3d} "
            f"({100.0 * len(valid_smis) / max(1, len(raw_res)):.1f}%) uniq={len(unique_smis):3d} "
            f"eval={len(eval_slice):2d} elapsed={elapsed}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "CGFlow_ZS",
        "checkpoints": [str(args.flow_model.name), str(args.gfn_model.name)],
        "protocol": (
            f"Official CGFlow Zero-Shot (3DSynthFlow pocket-conditional, cgflow_crossdock + 3dsynthflow_tacogfn, "
            f"Enamine 211k env, temp={args.temperature}, subsampling={args.subsampling_ratio}, "
            f"uniform random draw of {args.eval_count} from {args.select_valid} valid mols, 0 post-selection)"
        ),
        "targets": out_targets,
        "eval_manifest": eval_manifest,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} ({len(eval_manifest)} eval entries)", flush=True)


if __name__ == "__main__":
    main()
