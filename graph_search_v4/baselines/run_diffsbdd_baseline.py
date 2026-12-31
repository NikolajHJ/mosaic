#!/usr/bin/env python3
"""Official DiffSBDD (3D pocket-conditioned diffusion) baseline across the 8 aligned thesis targets.

Wraps `arneschneuing/DiffSBDD` (`crossdocked_fullatom_cond.ckpt`, Zenodo 8183747) unmodified,
applying only Python 3.11 / Biopython 1.84+ compatibility shims (`three_to_one` and stubbed
training-only `analysis.visualization`) and pure-PyTorch `torch_scatter`.

Follows DBMol Table 1 & Sec. C.6 / DiffSBDD standard protocol:
  - 3D pocket extracted from `protein.pdb` using `reference.sdf` (native `get_pocket_from_ligand`)
  - Native checkpoint denoising timesteps (`timesteps=None`) and conditional size distribution
  - `sanitize=True`, `largest_frag=True`, zero score-based post-selection
  - Records exact raw validity, uniqueness, and selects `100` random valid molecules (`eval_count=16`)
"""
from __future__ import annotations

import argparse
import json
import sys
import types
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


def setup_compat(diffsbdd_root: Path, shims_root: Path) -> None:
    for p in (shims_root, diffsbdd_root):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    import Bio.PDB.Polypeptide as bp
    from Bio.Data.PDBData import protein_letters_3to1

    if not hasattr(bp, "three_to_one"):
        bp.three_to_one = lambda r: protein_letters_3to1[r.upper()]
    if "analysis.visualization" not in sys.modules:
        sys.modules["analysis.visualization"] = types.SimpleNamespace(
            save_xyz_file=None, visualize=None, visualize_chain=None
        )
    orig_load = torch.load

    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return orig_load(*a, **kw)

    torch.load = _compat_load


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--diffsbdd-root",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/DiffSBDD"),
    )
    ap.add_argument(
        "--shims-root",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/shims"),
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/DiffSBDD/checkpoints/crossdocked_fullatom_cond.ckpt"),
    )
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-attempts", type=int, default=256)
    ap.add_argument("--select-valid", type=int, default=100)
    ap.add_argument("--eval-count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    setup_compat(args.diffsbdd_root, args.shims_root)
    from lightning_modules import LigandPocketDDPM

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = LigandPocketDDPM.load_from_checkpoint(str(args.checkpoint), map_location=device)
    model = model.to(device)
    model.eval()
    print(f"[DiffSBDD] Loaded {args.checkpoint.name} on {device} (T={model.ddpm.T})", flush=True)

    out_targets: dict[str, dict] = {}
    eval_manifest: list[dict] = []

    for idx, target in enumerate(args.targets):
        fdir = find_fixture(args.fix_dirs, target)
        t0 = monotonic()
        target_seed = args.seed + idx * 1009
        torch.manual_seed(target_seed)
        np.random.seed(target_seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(target_seed)

        valid_smiles: list[str] = []
        attempts = 0
        while len(valid_smiles) < args.select_valid and attempts < args.max_attempts:
            bs = min(args.batch_size, args.max_attempts - attempts)
            mols = model.generate_ligands(
                str(fdir / "protein.pdb"),
                n_samples=bs,
                ref_ligand=str(fdir / "reference.sdf"),
                num_nodes_lig=None,
                sanitize=True,
                largest_frag=True,
                relax_iter=0,
                timesteps=None,
            )
            attempts += bs
            for m in mols:
                if m is None:
                    continue
                try:
                    Chem.SanitizeMol(m)
                    smi = Chem.MolToSmiles(Chem.RemoveHs(m), canonical=True)
                    if smi and "." not in smi:
                        valid_smiles.append(smi)
                except Exception:
                    continue

        rng = np.random.default_rng(target_seed + 77)
        perm = rng.permutation(len(valid_smiles)).tolist()
        selected_100 = [valid_smiles[i] for i in perm[: args.select_valid]]
        eval_slice = selected_100[: args.eval_count]
        elapsed = round(monotonic() - t0, 2)

        out_targets[target] = {
            "target": target,
            "seed": target_seed,
            "attempts": attempts,
            "valid_count": len(valid_smiles),
            "valid_rate": round(len(valid_smiles) / max(1, attempts), 4),
            "unique_valid": len(set(valid_smiles)),
            "selected_100": selected_100,
            "eval_smiles": eval_slice,
            "elapsed_s": elapsed,
        }
        for r_idx, smi in enumerate(eval_slice, 1):
            eval_manifest.append(
                {
                    "target": target,
                    "arm": "DiffSBDD",
                    "role": "DiffSBDD",
                    "rank": r_idx,
                    "smiles": smi,
                    "name": f"diffsbdd_{target}_{r_idx:02d}",
                }
            )
        print(
            f"[DiffSBDD] {target:5s} valid={len(valid_smiles)}/{attempts} "
            f"({100*len(valid_smiles)/max(1,attempts):.1f}%) uniq={len(set(valid_smiles))} "
            f"sel={len(selected_100)} elapsed={elapsed}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "DiffSBDD",
        "checkpoint": str(args.checkpoint.name),
        "protocol": "Official DiffSBDD (crossdocked_fullatom_cond, native T, sanitize=True, largest_frag=True, random valid selection)",
        "targets": out_targets,
        "eval_manifest": eval_manifest,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} ({len(eval_manifest)} eval entries)", flush=True)


if __name__ == "__main__":
    main()
