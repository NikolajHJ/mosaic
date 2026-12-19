"""Extract (Protenix Base + Boltz-2 Trunk) embeddings for Pilot 4 Round-1 Boltz-2-scored hits.

Run twice with --backend protenix (in protenix env) and --backend boltz2 (in boltz env)
inside a single gpuv100 job (~2-3 min total for ~47 Round-1 molecules).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")


def build_extra_manifest(target: str, boltz_jsons: list[str], out_json: Path):
    seen = {}
    for jp in boltz_jsons:
        p = ROOT / jp
        if not p.exists():
            print(f"[warn] missing {p}", flush=True)
            continue
        rows = json.loads(p.read_text())
        for r in rows:
            if not r.get("ok") or r.get("ipsae") is None or r.get("aff_val") is None:
                continue
            smi = r.get("smiles")
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            cs = Chem.MolToSmiles(mol, canonical=True)
            if cs not in seen:
                seen[cs] = {
                    "idx": len(seen),
                    "smiles": cs,
                    "source": jp,
                    "arm": r.get("arm", "unknown"),
                    "ipsae": float(r["ipsae"]),
                    "iptm": float(r["iptm"]) if r.get("iptm") is not None else None,
                    "aff_prob": float(r["aff_prob"]),
                    "aff_val": float(r["aff_val"]),
                    "vina": float(r["vina"]) if r.get("vina") is not None else None,
                    "qed": float(r["qed"]) if r.get("qed") is not None else None,
                    "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                }
    items = list(seen.values())
    out_json.write_text(json.dumps(items, indent=2) + "\n")
    print(f"Prepared {len(items)} unique ok Boltz-2 Round-1 hits -> {out_json}", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--backend", choices=["prep", "protenix", "boltz2"], required=True)
    ap.add_argument(
        "--boltz-jsons",
        nargs="+",
        default=["results/boltz2_p4_brd4_r1_v2.json", "results/boltz2_p4_brd4_r1_v3.json"],
    )
    ap.add_argument("--tag", default="p4r1")
    args = ap.parse_args()

    extra_json = ROOT / "data" / f"{args.target}_{args.tag}_extra_mols.json"
    if args.backend == "prep":
        build_extra_manifest(args.target, args.boltz_jsons, extra_json)
        return

    if not extra_json.exists():
        items = build_extra_manifest(args.target, args.boltz_jsons, extra_json)
    else:
        items = json.loads(extra_json.read_text())

    pocket = json.loads((FIXTURES / args.target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = [r["sequence_position"] - 1 for r in pocket["residues"]]
    n_protein = len(seq)

    t0 = time.time()
    if args.backend == "protenix":
        from extract_protenix_pilot1 import extract_for_entries
        from runner.batch_inference import get_default_runner

        run_dtype = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
        runner = get_default_runner(
            seeds=[17],
            n_cycle=4,
            n_step=1,
            n_sample=1,
            dtype=run_dtype,
            model_name="protenix_base_default_v1.0.0",
            use_msa=False,
        )
        runner.model.eval()
        entries = [
            {
                "name": f"{args.target}_{args.tag}_{m['idx']}",
                "sequences": [
                    {"proteinChain": {"sequence": seq, "count": 1}},
                    {"ligand": {"ligand": m["smiles"], "count": 1}},
                ],
            }
            for m in items
        ]
        out = extract_for_entries(
            runner, entries, pocket_idx, n_protein, n_cycle=4, seed=17, label_prefix=f"{args.target}_{args.tag}_px"
        )
        out_npz = ROOT / "data" / f"protenix_base_{args.target}_{args.tag}.npz"
        np.savez_compressed(out_npz, **out)
        print(f"Saved {out_npz} ok={int(out['ok'].sum())}/{len(items)} in {time.time()-t0:.1f}s", flush=True)

    elif args.backend == "boltz2":
        from extract_boltz2_trunk import extract_split, load_boltz2_trunk

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_boltz2_trunk(device)
        out_npz = ROOT / "data" / f"boltz2_{args.target}_{args.tag}.npz"
        extract_split(
            model,
            device,
            items,
            seq,
            pocket_idx,
            out_npz,
            conformer_seed=17,
            chunk_size=64,
            prep_threads=1,
            tag=f"boltz2_{args.target}_{args.tag}",
        )
        print(f"Saved {out_npz} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
