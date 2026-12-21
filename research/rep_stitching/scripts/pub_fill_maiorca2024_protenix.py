"""Fill missing Protenix Base contact scores for Maiorca-2024 panels using ONE persistent GPU model load."""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
from pub_bench_part3_gpu_oracle import load_protenix_runner, run_protenix_contact_batch, unload_protenix_runner

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    args = ap.parse_args()
    t0 = time.time()

    todo = []
    for pair in args.pairs.split(","):
        mode, tgt = pair.strip().split(":")
        p = ROOT / f"results/boltz2_maiorca2024_{mode}_{tgt}.json"
        if not p.exists():
            print(f"[SKIP] missing {p.name}", flush=True)
            continue
        rows = json.loads(p.read_text())
        need = list(dict.fromkeys(r["smiles"] for r in rows if not r.get("px_ok") and r.get("smiles")))
        if not need:
            print(f"[OK] {p.name} already has Protenix contact", flush=True)
            continue
        todo.append((mode, tgt, p, rows, need))

    if not todo:
        print("Nothing to fill.", flush=True)
        return

    runner = load_protenix_runner(n_cycle=4, seed=17)
    try:
        for mode, tgt, p, rows, need in todo:
            print(f"[FILL] {p.name}: {len(need)} unique SMILES...", flush=True)
            px_map = run_protenix_contact_batch(tgt, need, n_cycle=4, seed=17, runner=runner)
            for r in rows:
                if not r.get("px_ok") and r.get("smiles") in px_map:
                    r.update(px_map[r["smiles"]])
            tmp = p.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(rows, indent=2) + "\n")
            tmp.replace(p)
            print(f"[SAVED] {p.name} ({sum(1 for r in rows if r.get('px_ok'))}/{len(rows)} px_ok)", flush=True)
    finally:
        unload_protenix_runner(runner)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
