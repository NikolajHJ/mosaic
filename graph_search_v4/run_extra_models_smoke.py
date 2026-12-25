"""Crystal Anchor Smoke Test for OpenFold3 and Chai-1 (Zero-Template MSA Co-Folding).

Runs OpenFold3 (`of3-ob-2025-06-30-174k.pt`) or Chai-1 (`chai-lab==0.6.1`) across the
experimental crystal ligands of our target panel, measuring:
  - Wall-clock s/complex and exact GPU architecture/precision
  - Token-level PAE shape + exact Dunbrack `pocket_ipsae`, `soft_pocket_ipsae`, `iptm`
  - 3D `in_pocket_atom_frac`, PoseBusters `PB75`, `MMFF94` strain
  - Exact symmetry-aware heavy-atom 3D ligand RMSD vs experimental crystal (`lig_rmsd_A`)
  - Template-free co-folded GNINA (`raw_vina`, `raw_cnn_score`, `min_vina`, `min_cnn_score`, `min_rmsd_A`)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import oracles_v4 as orc
import oracles_extra_v4 as oex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["openfold3", "chai1"], required=True)
    ap.add_argument("--targets", type=str, default="36en,9o0z,21er,9tht,2p15full,3zmefull,4zzn")
    ap.add_argument("--fix-dirs", type=str, required=True)
    ap.add_argument("--msa-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-gnina", action="store_true")
    args = ap.parse_args()

    t_list = [x.strip() for x in args.targets.split(",") if x.strip()]
    roots = [Path(p.strip()) for p in args.fix_dirs.split(":") if p.strip()]
    assets = {}
    for t in t_list:
        assets[t] = orc.load_target_asset(roots[0], t, extra_roots=roots[1:])

    items = [(f"crystal_{t}", t, assets[t]["ref_smi"]) for t in t_list]
    if args.model == "openfold3":
        res = oex.score_openfold3_batch(
            items, assets, args.work_dir / "of3_work",
            cache_dir=args.cache_dir, msa_dir=args.msa_dir,
            recycles=args.recycles, diffusion_steps=args.steps, seed=args.seed,
            compute_strain=True,
        )
    else:
        res = oex.score_chai1_batch(
            items, assets, args.work_dir / "chai1_work",
            cache_dir=args.cache_dir,
            trunk_recycles=args.recycles, diff_timesteps=args.steps, seed=args.seed,
            compute_strain=True,
        )

    gnina_map = {}
    if args.run_gnina:
        g_items = [
            (k, d["struct_path"], assets[t]["ref_smi"])
            for k, t, _ in items
            for d in [res.get(k, {})]
            if d.get("struct_path")
        ]
        gnina_map = oex.score_cofolded_gnina_batch(
            g_items, args.work_dir / "cofold_gnina", do_minimize=True, workers=4,
        )

    rows = []
    print(f"\n================ CRYSTAL ANCHOR SMOKE TEST: {args.model.upper()} ================", flush=True)
    for k, t, smi in items:
        d = dict(res.get(k, {}))
        a = assets[t]
        rmsd_info = {}
        if d.get("struct_path"):
            rmsd_info = oex.compute_complex_ligand_rmsd(
                Path(d["struct_path"]), Path(a["pdb"]), smi, a["pocket_positions"],
                ref_sdf=Path(a["sdf"]),
            )
        row = {
            "target": t,
            "model": args.model,
            "smi": smi,
            "n_prot": len(a["sequence"]),
            **d,
            **rmsd_info,
            "cofold_gnina": gnina_map.get(k),
        }
        rows.append(row)
        if args.model == "openfold3":
            print(
                f"  [{t:8s}] status={d.get('of3_status')} pktIP={d.get('of3_pocket_ipsae')} "
                f"softIP={d.get('of3_soft_pocket_ipsae')} ipTM={d.get('of3_iptm')} "
                f"pLDDT={d.get('of3_avg_plddt')} inPkt={d.get('in_pocket_atom_frac')} "
                f"PB75={d.get('geom_pb_pass')} dE={d.get('mmff_strain_kcal')} "
                f"crystRMSD={rmsd_info.get('lig_rmsd_A')}A pktCA={rmsd_info.get('pocket_ca_rmsd_A')}A "
                f"pae={d.get('of3_pae_shape')} fold={d.get('fold_score')}",
                flush=True,
            )
        else:
            print(
                f"  [{t:8s}] status={d.get('chai_status')} pktIP={d.get('chai_pocket_ipsae')} "
                f"softIP={d.get('chai_soft_pocket_ipsae')} ipTM={d.get('chai_iptm')} "
                f"agg={d.get('chai_aggregate_score')} inPkt={d.get('in_pocket_atom_frac')} "
                f"PB75={d.get('geom_pb_pass')} dE={d.get('mmff_strain_kcal')} "
                f"crystRMSD={rmsd_info.get('lig_rmsd_A')}A pktCA={rmsd_info.get('pocket_ca_rmsd_A')}A "
                f"pae={d.get('chai_pae_shape')} fold={d.get('fold_score')}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"model": args.model, "targets": t_list, "records": rows}, indent=2))
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
