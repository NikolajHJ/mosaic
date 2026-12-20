import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import exp_medchem_cnn_audit_peaks as base
from dock_pilot1_vina import dock_one

ROOT = Path("/work3/s224177/stitching_mol_20261219")
RES = ROOT / "results"

def _dock(pair):
    tgt, smi = pair
    try:
        return (tgt, smi), dock_one((0, smi, tgt, "rescore"))
    except Exception:
        return (tgt, smi), {"ok": False}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    unique_pairs = set()
    for tag, tgt, fn in base.AUDIT_FILES:
        p = RES / fn
        if not p.exists(): continue
        data = json.loads(p.read_text())
        if isinstance(data, dict): data = data.get("rows", data.get("results", []))
        for r in data:
            if (r.get("boltz_ok") or r.get("ok")) and r.get("smiles"):
                unique_pairs.add((tgt, r["smiles"]))
    for fn in ("boltz2_multiseed_5x_audit.json", "boltz2_multiseed_5x_audit_p2.json", "boltz2_multiseed_5x_audit_p3_nonvae.json"):
        p = RES / fn
        if p.exists():
            for r in json.loads(p.read_text()):
                unique_pairs.add((r["target"].lower(), r["smiles"]))
    all_pairs = sorted(unique_pairs)
    mine = [x for i, x in enumerate(all_pairs) if i % args.n_shards == args.shard]
    print(f"[MedChem Shard {args.shard}/{args.n_shards}] Docking {len(mine)}/{len(all_pairs)} pairs...", flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (tgt, smi), res in ex.map(_dock, mine):
            out[f"{tgt}||{smi}"] = res
    out_p = RES / f"medchem_cnn_dock_shard_{args.shard}.json"
    out_p.write_text(json.dumps(out))
    print(f"[MedChem Shard {args.shard}] Saved {out_p} ({len(out)} pairs) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
