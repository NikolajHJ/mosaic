"""5-Seed Boltz-2 Reproducibility & Variance Audit (seeds 17, 18, 19, 20, 21) in batch-directory mode on RTX 4080."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/opt/rep_stitching_20261220")
from mypc_gpu_oracle_worker import (
    BOLTZ_CACHE, BOLTZ_PY, BOLTZ_READOUT, ROOT,
    atomic_write, get_pocket_json, parse_boltz_pred,
)
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

def main():
    panel = json.loads((ROOT / "panels/multiseed_audit_panel.json").read_text())
    out_p = ROOT / "results/boltz2_multiseed_5x_audit.json"
    work_dir = ROOT / "work" / f"multiseed_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    seeds = [17, 18, 19, 20, 21]

    by_tgt = {}
    for row in panel:
        by_tgt.setdefault(row["target"], []).append(row)

    results = {row["name"]: {**row, "seeds": {}} for row in panel}
    for tgt, trows in by_tgt.items():
        pocket = get_pocket_json(tgt)
        seq = pocket["protein_sequence"]
        for seed in seeds:
            bdir = work_dir / f"{tgt}_s{seed}"
            ydir = bdir / "yamls"
            odir = bdir / "out"
            ydir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)
            meta = {}
            for i, r in enumerate(trows):
                mol = Chem.MolFromSmiles(r["smiles"])
                can = Chem.MolToSmiles(mol, canonical=True)
                cid = f"m{i:02d}"
                meta[cid] = (r["name"], can, mol.GetNumHeavyAtoms())
                (ydir / f"{cid}.yaml").write_text(json.dumps({
                    "version": 1,
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                        {"ligand": {"id": "B", "smiles": can}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }))
            cmd = [
                str(BOLTZ_PY), str(BOLTZ_READOUT), "predict", str(ydir),
                "--cache", str(BOLTZ_CACHE), "--out_dir", str(odir),
                "--accelerator", "gpu", "--model", "boltz2",
                "--recycling_steps", "0", "--sampling_steps", "25", "--diffusion_samples", "1",
                "--sampling_steps_affinity", "25", "--diffusion_samples_affinity", "1",
                "--seed", str(seed), "--no_kernels", "--output_format", "pdb",
                "--preprocessing-threads", "8", "--num_workers", "2", "--write_full_pae",
            ]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            el = time.time() - t0
            pred_roots = list(odir.glob("boltz_results_*/predictions"))
            pred_root = pred_roots[0] if pred_roots else None
            ok_n = 0
            for cid, (nm, can, ha) in meta.items():
                pred = (pred_root / cid) if (pred_root and (pred_root / cid).is_dir()) else None
                if pred and (pred / f"affinity_{cid}.json").exists():
                    results[nm]["seeds"][str(seed)] = parse_boltz_pred(pred, cid, can, ha, len(seq), el / len(meta), do_3d=True)
                    ok_n += 1
            shutil.rmtree(bdir, ignore_errors=True)
            print(f"[MultiSeed {tgt.upper()} seed={seed}] {ok_n}/{len(meta)} OK in {el:.1f}s", flush=True)
            atomic_write(out_p, list(results.values()))
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[MultiSeed DONE] Saved {out_p}", flush=True)

if __name__ == "__main__":
    main()
