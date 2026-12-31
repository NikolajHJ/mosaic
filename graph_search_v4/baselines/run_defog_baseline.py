#!/usr/bin/env python3
"""Unconditional DeFoG baseline across the 8 aligned thesis targets (DBMol Table 1 protocol).

Samples unconditional molecular graphs from the local charge- and aromaticity-aware DeFoG
checkpoint (`moses.ckpt` + `step0500.pt`) at each target's exact reference-ligand heavy-atom
count `n_ref` using `t0 = 0.0`, `200` `polydec` denoising steps (`unconditional=True`), and
draws `100` valid molecules uniformly at random without score-based filtering (matching DBMol
arXiv:2607.19237v1 Table 1 / Sec. 4.1 & App. C.3-C.4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_fixture(fix_dirs: str, target: str) -> Path:
    for d in fix_dirs.split(":"):
        p = Path(d) / target
        if (p / "pocket.json").is_file() and (p / "reference.sdf").is_file():
            return p
    raise FileNotFoundError(f"Fixture not found for target={target} in {fix_dirs}")


def load_defog(dbmol_root: Path):
    for p in (dbmol_root, dbmol_root / "archived"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    from charged_prior_flow_v1 import Flow, project
    from charged_prior_model_v1 import Predictor, chemical_decode, context_from_training
    from mosaic.small_molecule.defog_prior import FrozenDeFoG, upstream_modules
    from prior_warmstart_v1 import CHARGE_STATES, construct

    assets = dbmol_root / "assets"
    base = assets / "moses.ckpt"
    fit = assets / "step0500.pt"
    receipt = assets / "data-receipt.json"
    src = dbmol_root / "defog-src"
    resident = FrozenDeFoG(base, src, threads=2)
    modules = upstream_modules(src)
    model, _ = construct(resident, modules)
    trained = torch.load(fit, map_location="cpu", weights_only=True)
    model.load_state_dict(trained["state_dict"], strict=True)
    ctx, limit, _ = context_from_training(
        resident, modules, model, json.loads(receipt.read_bytes())["training_only_counts"]
    )
    model.to("cpu").eval().requires_grad_(False)
    return ctx, modules, Predictor(ctx), limit, CHARGE_STATES, Flow, project, chemical_decode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dbmol-root",
        type=Path,
        default=Path("/work3/s224177/thesis_baselines_20261231/dbmol-flua-20261218"),
    )
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--attempts", type=int, default=256)
    ap.add_argument("--select-valid", type=int, default=100)
    ap.add_argument("--eval-count", type=int, default=16)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ctx, modules, predictor, limit, CHARGE_STATES, Flow, project, chemical_decode = load_defog(
        args.dbmol_root
    )

    # Reuse identical n_ref? No — give each target its own independent seed per DBMol Table 1!
    out_targets: dict[str, dict] = {}
    eval_manifest: list[dict] = []

    for idx, target in enumerate(args.targets):
        fdir = find_fixture(args.fix_dirs, target)
        ref_mol = Chem.SDMolSupplier(str(fdir / "reference.sdf"), removeHs=True)[0]
        n_ref = int(ref_mol.GetNumHeavyAtoms())
        t0 = monotonic()
        target_seed = args.seed + idx * 1009

        # Dummy uniform arrays only satisfy shape validation; unconditional=True ignores them.
        x_dummy = np.full((n_ref, 9), 1.0 / 9.0, dtype=np.float32)
        e_dummy = np.full((n_ref * (n_ref - 1) // 2, 5), 1.0 / 5.0, dtype=np.float32)
        q_dummy = np.zeros((n_ref,), dtype=np.float32)

        flow = Flow(ctx, modules, predictor, limit, CHARGE_STATES, target_seed)
        data = project(
            flow,
            x_dummy,
            e_dummy,
            q_dummy,
            count=args.attempts,
            steps=args.steps,
            seed=target_seed,
            t0=0.0,
            distortion="polydec",
            unconditional=True,
        )

        valid_smiles: list[str] = []
        n_ambig = 0
        for xx, qq, ee in zip(data["X"][-1], data["Q"][-1], data["E_upper"][-1]):
            mol, rec = chemical_decode(xx, qq, ee)
            if rec["valid"] and mol is not None:
                valid_smiles.append(rec["smiles"])
                if rec.get("ambiguous"):
                    n_ambig += 1

        rng = np.random.default_rng(target_seed + 77)
        perm = rng.permutation(len(valid_smiles)).tolist()
        selected_100 = [valid_smiles[i] for i in perm[: args.select_valid]]
        eval_slice = selected_100[: args.eval_count]
        elapsed = round(monotonic() - t0, 2)

        out_targets[target] = {
            "target": target,
            "n_ref": n_ref,
            "seed": target_seed,
            "attempts": args.attempts,
            "valid_count": len(valid_smiles),
            "valid_rate": round(len(valid_smiles) / max(1, args.attempts), 4),
            "unique_valid": len(set(valid_smiles)),
            "ambiguous_valid": n_ambig,
            "selected_100": selected_100,
            "eval_smiles": eval_slice,
            "elapsed_s": elapsed,
        }
        for r_idx, smi in enumerate(eval_slice, 1):
            eval_manifest.append(
                {
                    "target": target,
                    "arm": "DeFoG_Uncond",
                    "role": "DeFoG_Uncond",
                    "rank": r_idx,
                    "smiles": smi,
                    "name": f"defog_{target}_{r_idx:02d}",
                }
            )
        print(
            f"[DeFoG] {target:5s} n_ref={n_ref:2d} valid={len(valid_smiles)}/{args.attempts} "
            f"({100*len(valid_smiles)/args.attempts:.1f}%) uniq={len(set(valid_smiles))} "
            f"sel={len(selected_100)} elapsed={elapsed}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "DeFoG_Uncond",
        "protocol": "DBMol Table 1 unconditional DeFoG (t0=0.0, 200 polydec steps, n=n_ref, random valid selection)",
        "checkpoint": "moses.ckpt + step0500.pt (charge+aromatic DeFoG)",
        "targets": out_targets,
        "eval_manifest": eval_manifest,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out} ({len(eval_manifest)} eval entries)", flush=True)


if __name__ == "__main__":
    main()
