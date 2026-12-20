"""Fill Protenix Base v1.0.0 contact_prob on Part 3 oracle JSONs scored via Boltz-2 on mypc."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
from pub_bench_part3_gpu_oracle import run_protenix_contact_batch

ROOT = Path("/work3/s224177/stitching_mol_20261219")
JOBS = [
    ("single", "2iok"),
    ("single", "5l2m"),
    ("multi", "brd4"),
    ("multi", "2p15"),
    ("multi", "3zme"),
    ("multi", "4zzn"),
]

def main():
    t0 = time.time()
    for mode, tgt in JOBS:
        p = ROOT / f"results/pub_part3_oracle_{mode}_{tgt}.json"
        if not p.exists():
            print(f"[SKIP] missing {p.name}", flush=True)
            continue
        rows = json.loads(p.read_text())
        need = list(dict.fromkeys(r["smiles"] for r in rows if not r.get("px_ok") and r.get("smiles")))
        if not need:
            print(f"[OK] {p.name} already has Protenix contact", flush=True)
            continue
        print(f"[FILL] {p.name}: {len(need)} unique SMILES...", flush=True)
        px_map = run_protenix_contact_batch(tgt, need, n_cycle=4, seed=17)
        for r in rows:
            if not r.get("px_ok") and r.get("smiles") in px_map:
                r.update(px_map[r["smiles"]])
        tmp = p.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(rows, indent=2) + "\n")
        tmp.replace(p)
        print(f"[SAVED] {p.name} ({sum(1 for r in rows if r.get('px_ok'))}/{len(rows)} px_ok)", flush=True)
    print(f"All Protenix fills done in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
