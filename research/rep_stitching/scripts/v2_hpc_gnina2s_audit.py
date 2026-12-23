"""Independent 2-Seed GNINA (Vina + CNNscore + CNNaffinity) Audit on DTU HPC CPU.

Scores any panel JSON (`[{"target", "arm", "smiles", ...}]`) across two independent GNINA seeds
(42 and 43) with `--cnn_scoring rescore`, `--no_gpu`, `OMP_NUM_THREADS=1`, and `timeout=240s`.
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
DOCK_BIN = SCORING / "dock_binary.sh"


def get_fixture_dir(target: str) -> Path:
    for cand in [
        Path("/work3/s224177/stitching_mol_20261219/v2/fixtures") / target,
        Path("/work3/s224177/research_v4_20261222/fixtures") / target,
        SCORING / "fixtures" / target,
        Path("/work3/s224177/research_v3_20261218/dbmol7_fixtures") / target,
        Path("/work3/s224177/stitching_mol_20261219/data/fixtures") / target,
    ]:
        if (cand / "protein.pdb").exists() and (cand / "reference.sdf").exists():
            return cand
    return SCORING / "fixtures" / target


def dock_pair(task):
    target, smi, seeds = task
    tdir = get_fixture_dir(target)
    if not (tdir / "protein.pdb").exists() or not (tdir / "reference.sdf").exists():
        return (target, smi, {"gnina_ok": False, "gnina_err": f"missing_fixture:{tdir}"})

    mol0 = Chem.MolFromSmiles(smi)
    if mol0 is None:
        return (target, smi, {"gnina_ok": False, "gnina_err": "bad_smiles"})

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    vinas, cnns, cnnas = [], [], []
    for seed in seeds:
        mol = Chem.AddHs(Chem.Mol(mol0))
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                continue
        try:
            if AllChem.UFFHasAllMoleculeParams(mol):
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            in_sdf = td / "in.sdf"
            out_sdf = td / "out.sdf"
            with Chem.SDWriter(str(in_sdf)) as w:
                w.write(mol)
            cmd = [
                str(DOCK_BIN),
                "-r", str(tdir / "protein.pdb"),
                "-l", str(in_sdf),
                "--autobox_ligand", str(tdir / "reference.sdf"),
                "--autobox_add", "4",
                "--exhaustiveness", "8",
                "--num_modes", "1",
                "--seed", str(seed),
                "--cpu", "1",
                "--no_gpu",
                "--cnn_scoring", "rescore",
                "-o", str(out_sdf),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env)
            except subprocess.TimeoutExpired:
                continue
            if proc.returncode != 0 or not out_sdf.exists():
                continue
            pmol = next((m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=True) if m is not None), None)
            if pmol is None:
                continue
            if pmol.HasProp("minimizedAffinity"):
                vinas.append(float(pmol.GetProp("minimizedAffinity")))
            if pmol.HasProp("CNNscore"):
                cnns.append(float(pmol.GetProp("CNNscore")))
            if pmol.HasProp("CNNaffinity"):
                cnnas.append(float(pmol.GetProp("CNNaffinity")))

    if not vinas:
        return (target, smi, {"gnina_ok": False, "gnina_err": "dock_failed"})
    return (
        target,
        smi,
        {
            "gnina_ok": True,
            "gnina_n_seeds": len(vinas),
            "gnina_vina": round(statistics.mean(vinas), 3),
            "gnina_cnn_score": round(statistics.mean(cnns), 4) if cnns else None,
            "gnina_cnn_aff": round(statistics.mean(cnnas), 3) if cnnas else None,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-json", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = ap.parse_args()

    t0 = time.time()
    raw = json.loads(Path(args.panel_json).read_text())
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else list(raw)
    uniq = sorted({(r["target"].lower(), r["smiles"]) for r in rows})
    print(f"[GNINA 2-seed] Docking {len(uniq)} unique complexes x {len(args.seeds)} seeds with {args.workers} workers...", flush=True)

    cache = {}
    tasks = [(t, s, args.seeds) for t, s in uniq]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done, (t, s, res) in enumerate(ex.map(dock_pair, tasks, chunksize=1), 1):
            cache[(t, s)] = res
            if done % 20 == 0 or done == len(tasks):
                ok_n = sum(1 for v in cache.values() if v.get("gnina_ok"))
                print(f"  {done}/{len(tasks)} done (ok={ok_n}) in {time.time()-t0:.1f}s", flush=True)

    out_rows = []
    for r in rows:
        rc = dict(r)
        rc.update(cache.get((r["target"].lower(), r["smiles"]), {"gnina_ok": False}))
        out_rows.append(rc)

    # Summarize per arm (macro-averaged across targets)
    targets = sorted({r["target"].lower() for r in out_rows})
    arms = sorted({r["arm"] for r in out_rows})
    summary = {}
    for arm in arms:
        per_t = {}
        for t in targets:
            sub = [r for r in out_rows if r["arm"] == arm and r["target"].lower() == t and r.get("gnina_ok")]
            if sub:
                per_t[t] = {
                    "n": len(sub),
                    "vina": round(statistics.mean(r["gnina_vina"] for r in sub), 3),
                    "cnn_score": round(statistics.mean(r["gnina_cnn_score"] for r in sub if r.get("gnina_cnn_score") is not None), 4),
                    "cnn_aff": round(statistics.mean(r["gnina_cnn_aff"] for r in sub if r.get("gnina_cnn_aff") is not None), 3),
                }
        if per_t:
            summary[arm] = {
                "n_total": sum(v["n"] for v in per_t.values()),
                "vina_mean": round(statistics.mean(v["vina"] for v in per_t.values()), 3),
                "cnn_score_mean": round(statistics.mean(v["cnn_score"] for v in per_t.values()), 4),
                "cnn_aff_mean": round(statistics.mean(v["cnn_aff"] for v in per_t.values()), 3),
                "per_target": per_t,
            }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "rows": out_rows, "seeds": args.seeds, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print("\n=== INDEPENDENT 2-SEED GNINA LEADERBOARD ===", flush=True)
    for arm, s in sorted(summary.items(), key=lambda x: -x[1]["cnn_score_mean"]):
        print(f"  {arm:32s} n={s['n_total']:2d} | CNNscore={s['cnn_score_mean']:.4f} | CNNaff={s['cnn_aff_mean']:.3f} | Vina={s['vina_mean']:+.3f}", flush=True)
    print(f"SAVED {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
