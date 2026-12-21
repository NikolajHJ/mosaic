"""Phase 11F — 5-Seed High-Fidelity Held-Out Verification (Boltz-2 rec=3, steps=50, --affinity_mw_correction,
seeds 42..46) across ALL 6 DBMol Target Flagship Champions + Crystals:

Verifies that our headline high-fidelity (3-recycle / 50-step / MW-corrected) numbers are rock-solid
across 5 independent diffusion seeds (not single-seed luck!), recording exact 5-seed mean±sd for:
  - AffVal (--affinity_mw_correction), directional ipSAE, ipTM, AffProb
  - 3D Pocket-Contact Jaccard vs real experimental crystal PDB/SDF (`pkt_jacc_exp_cryst`)
  - 3D Clash-Free & MMFF94 bond-error pass rate (`x/5`)!
"""
import argparse, json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from rdkit.Contrib.SA_Score import sascorer

sys.path.insert(0, "/opt/rep_stitching_20261220")
from mypc_gpu_oracle_worker import BOLTZ_CACHE, ROOT, atomic_write, check_boltz2_pdb_geometry_clash, get_pocket_json
from mypc_heldout_boltz42_audit import BOLTZ_BIN, compute_ipsae_from_pae, exp_crystal_contacts, jaccard, parse_pdb_contacts

RDLogger.DisableLog("rdApp.*")
SEEDS = [42, 43, 44, 45, 46]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.output_json)
    rows = json.loads(out_p.read_text()) if out_p.exists() else json.loads(Path(args.panel_json).read_text())
    for r in rows:
        r.setdefault("seeds", {})

    by_tgt = {}
    for r in rows:
        by_tgt.setdefault(r["target"].lower(), []).append(r)

    work_root = ROOT / "work" / f"hf5seed_{os.getpid()}"
    work_root.mkdir(parents=True, exist_ok=True)

    for tgt, trows in by_tgt.items():
        seq = get_pocket_json(tgt)["protein_sequence"]
        exp_c = exp_crystal_contacts(tgt)
        for sd in SEEDS:
            sk = str(sd)
            todo = [r for r in trows if sk not in r["seeds"] or not r["seeds"][sk].get("ok")]
            if not todo:
                continue
            bdir = work_root / f"{tgt}_s{sd}"
            idir = bdir / "in"
            odir = bdir / "out"
            idir.mkdir(parents=True, exist_ok=True)
            odir.mkdir(parents=True, exist_ok=True)
            meta = {}
            for k, r in enumerate(todo):
                m = Chem.MolFromSmiles(r["smiles"])
                can = Chem.MolToSmiles(m, canonical=True)
                cid = f"hf_{tgt}_s{sd}_{k}"
                (idir / f"{cid}.yaml").write_text(json.dumps({
                    "version": 1,
                    "sequences": [
                        {"protein": {"id": "A", "sequence": seq, "msa": "empty"}},
                        {"ligand": {"id": "B", "smiles": can}},
                    ],
                    "properties": [{"affinity": {"binder": "B"}}],
                }))
                meta[cid] = (r, can)

            cmd = [
                str(BOLTZ_BIN), "predict", str(idir),
                "--cache", str(BOLTZ_CACHE), "--out_dir", str(odir),
                "--accelerator", "gpu", "--model", "boltz2",
                "--recycling_steps", "3", "--sampling_steps", "50", "--diffusion_samples", "1",
                "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1",
                "--affinity_mw_correction", "--seed", str(sd), "--no_kernels",
                "--output_format", "pdb", "--preprocessing-threads", "8",
                "--num_workers", "2", "--write_full_pae",
            ]
            bt0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            pred_roots = list(odir.glob("boltz_results_*/predictions"))
            pred_root = pred_roots[0] if pred_roots else None
            n_ok = 0
            for cid, (r, can) in meta.items():
                pred = (pred_root / cid) if (pred_root and (pred_root / cid).is_dir()) else None
                if pred and (pred / f"affinity_{cid}.json").exists():
                    aff = json.loads((pred / f"affinity_{cid}.json").read_text())
                    conf = json.loads((pred / f"confidence_{cid}_model_0.json").read_text())
                    pae_p = pred / f"pae_{cid}_model_0.npz"
                    pdb_p = pred / f"{cid}_model_0.pdb"
                    ipsae = compute_ipsae_from_pae(pae_p, len(seq)) if pae_p.exists() else None
                    contacts, hbonds = parse_pdb_contacts(pdb_p) if pdb_p.exists() else (set(), [])
                    geom = check_boltz2_pdb_geometry_clash(pdb_p, can)
                    r["seeds"][sk] = {
                        "ok": True,
                        "aff_val": round(float(aff["affinity_pred_value"]), 4),
                        "aff_prob": round(float(aff["affinity_probability_binary"]), 4),
                        "ipsae": ipsae,
                        "iptm": round(float(conf.get("iptm", 0.0)), 4),
                        "pkt_jacc_exp": jaccard(contacts, exp_c) if exp_c else None,
                        "n_hbonds": len(hbonds),
                        "geom_pass": geom.get("geom_clash_pass"),
                        "max_bond_err_A": geom.get("max_bond_err_A"),
                    }
                    n_ok += 1
                else:
                    r["seeds"][sk] = {"ok": False}
            print(f"[HF 5-Seed {tgt.upper()} seed={sd}] {n_ok}/{len(todo)} OK in {time.time()-bt0:.1f}s (rc={proc.returncode})", flush=True)
            shutil.rmtree(bdir, ignore_errors=True)
            atomic_write(out_p, rows)

        # Print per-target 5-seed summary
        for r in trows:
            sdv = [v for v in r["seeds"].values() if v.get("ok")]
            if sdv:
                avs = [v["aff_val"] for v in sdv]
                ips = [v["ipsae"] for v in sdv]
                its = [v["iptm"] for v in sdv]
                pbs = [v["aff_prob"] for v in sdv]
                pjs = [v["pkt_jacc_exp"] for v in sdv if v.get("pkt_jacc_exp") is not None]
                g3 = sum(1 for v in sdv if v.get("geom_pass"))
                m = Chem.MolFromSmiles(r["smiles"])
                r["summary_5s_hf"] = {
                    "aff_val_mean": round(statistics.mean(avs), 3), "aff_val_sd": round(statistics.stdev(avs), 3) if len(avs) > 1 else 0.0,
                    "ipsae_mean": round(statistics.mean(ips), 3), "ipsae_sd": round(statistics.stdev(ips), 3) if len(ips) > 1 else 0.0,
                    "iptm_mean": round(statistics.mean(its), 3),
                    "pbind_mean": round(statistics.mean(pbs), 3),
                    "pkt_jacc_exp_mean": round(statistics.mean(pjs), 3) if pjs else None,
                    "geom3d_pass": f"{g3}/{len(sdv)}",
                    "qed": round(float(QED.qed(m)), 3), "sa": round(float(sascorer.calculateScore(m)), 2),
                }
                s = r["summary_5s_hf"]
                print(
                    f"  ==> {tgt.upper():4s} {r['name']:30s} | AffV={s['aff_val_mean']:+.3f}±{s['aff_val_sd']:.3f} "
                    f"| ipSAE={s['ipsae_mean']:.3f}±{s['ipsae_sd']:.3f} | ipTM={s['iptm_mean']:.3f} "
                    f"| pBind={s['pbind_mean']:.3f} | PktJacc(Exp)={s['pkt_jacc_exp_mean']} | 3D={s['geom3d_pass']} | QED={s['qed']} SA={s['sa']}",
                    flush=True,
                )
        atomic_write(out_p, rows)

    shutil.rmtree(work_root, ignore_errors=True)
    print(f"\n[Phase 11F HF 5-Seed DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
