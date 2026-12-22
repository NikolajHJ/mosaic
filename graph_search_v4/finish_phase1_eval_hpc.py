"""Finish Phase 1 Pilot strict 3-oracle audit on DTU HPC (strict CPU/GPU split!).

Loads already-completed `seed=42` blind HF Boltz-2 results harvested from RunPod (`heldout_blind_cache/`),
and finishes ONLY the remaining 3 independent checks:
  --mode gnina    (-q hpc CPU job, ZERO GPU): 2-seed GNINA (Vina + CNNscore) on all 32 on-target complexes.
  --mode gpu      (1 GPU on gpul40s/gpuv100, pure batched inference):
                    1) Seed=101 blind HF Boltz-2 (`3 rec / 50 steps`, 42 complexes in ONE single call!)
                    2) Unseen `Protenix Base v1.0.0` (`4 rec / 25 steps`, 32 complexes in ONE single call!)
  --mode finalize (merges seed=42 + seed=101 + Protenix Base + 2-seed GNINA + selectivity into JSON).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/research_v4_20261222")
CODE = ROOT / "code"
P1 = ROOT / "phase1_pilot"
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"

# Configure oracles_v4 paths for DTU HPC BEFORE import
os.environ["V4_BOLTZ_PY"] = str(SCORING / "envs" / "boltz" / "bin" / "python")
os.environ["BOLTZ_CACHE"] = str(SCORING / "cache" / "boltz")
os.environ["V4_PX_PY"] = str(SCORING / "envs" / "protenix" / "bin" / "python")
os.environ["V4_PX_READOUT"] = str(SCORING / "protenix_readout.py")
os.environ["PROTENIX_ROOT_DIR"] = str(SCORING / "cache" / "protenix")
os.environ["V4_PX_DTYPE"] = "bf16"
os.environ["V4_GNINA"] = str(SCORING / "dock_binary.sh")

sys.path.insert(0, str(CODE))
import chem_v4 as cv4
import oracles_v4 as orc

TARGETS = ["brd4", "4zzn"]
ARMS = ["molpal_vs", "graph_ga", "gpbo_graphga_pkt", "gpbo_graphga_blind", "gpbo_graphga_benz"]


def select_top_k_diverse(evaluated: list[dict], k: int = 3, max_tan: float = 0.65) -> list[dict]:
    ranked = sorted(evaluated, key=lambda e: e["total_score"], reverse=True)
    out, fps = [], []
    for e in ranked:
        m = Chem.MolFromSmiles(e["smi"])
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        if fps and any(DataStructs.TanimotoSimilarity(fp, f) >= max_tan for f in fps):
            continue
        out.append(e)
        fps.append(fp)
        if len(out) >= k:
            break
    return out


def build_eval_items(assets: dict[str, dict]) -> list[dict]:
    prog = json.loads((P1 / "phase1_search_progress.json").read_text())
    items = []
    for t in TARGETS:
        items.append({
            "key": f"crystal_{t}", "target": t, "arm": "crystal", "rank": 0,
            "smi": assets[t]["ref_smi"], "is_cross_target": False, "design_target": t,
        })
    top1 = {}
    for t in TARGETS:
        for arm in ARMS:
            st = prog[f"{t}:{arm}"]
            topk = select_top_k_diverse(st["evaluated"], k=3, max_tan=0.65)
            for rk, ent in enumerate(topk, 1):
                if rk == 1:
                    top1[(t, arm)] = ent["smi"]
                items.append({
                    "key": f"{t}_{arm}_top{rk}", "target": t, "arm": arm, "rank": rk,
                    "smi": ent["smi"],
                    "search_total_score": ent["total_score"],
                    "search_fold_score": ent["fold_score"],
                    "is_cross_target": False, "design_target": t,
                })
    for t_des in TARGETS:
        for t_off in TARGETS:
            if t_off == t_des:
                continue
            for arm in ARMS:
                smi = top1.get((t_des, arm))
                if smi:
                    items.append({
                        "key": f"xtarget_{t_des}_to_{t_off}_{arm}",
                        "target": t_off, "arm": arm, "rank": 1, "smi": smi,
                        "is_cross_target": True, "design_target": t_des,
                    })
    return items


def _dock_one_hpc(args):
    key, t, smi, pdb_s, sdf_s, cache_str = args
    gnc = Path(cache_str)
    h = hashlib.sha256(f"v4gn2:{t}:{smi}".encode()).hexdigest()[:18]
    folder = gnc / f"{t}_{h}"
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "gnina.json"
    if rpath.exists():
        return key, json.loads(rpath.read_text())
    res = {"gnina_ok": False}
    try:
        m = Chem.MolFromSmiles(smi)
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 99911
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mh, params)
        if AllChem.UFFHasAllMoleculeParams(mh):
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
        in_sdf = folder / "in.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mh)
        vinas, cnns, cnna = [], [], []
        for sd in (7771, 7772):
            out_sdf = folder / f"out_{sd}.sdf"
            cmd = [
                str(SCORING / "dock_binary.sh"),
                "-r", pdb_s, "-l", str(in_sdf),
                "--autobox_ligand", sdf_s, "--autobox_add", "4",
                "--cnn_scoring", "rescore", "--scoring", "vina", "--no_gpu",
                "--seed", str(sd), "--cpu", "2", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(out_sdf),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)
            pose = Chem.SDMolSupplier(str(out_sdf), removeHs=True)[0]
            if pose is not None and pose.HasProp("minimizedAffinity"):
                vinas.append(float(pose.GetProp("minimizedAffinity")))
                cnns.append(float(pose.GetProp("CNNscore")))
                cnna.append(float(pose.GetProp("CNNaffinity")))
        if vinas:
            res = {
                "gnina_ok": True,
                "vina_2s_mean": round(sum(vinas) / len(vinas), 3),
                "vina_2s_best": round(min(vinas), 3),
                "cnn_score_2s": round(sum(cnns) / len(cnns), 4),
                "cnn_aff_2s": round(sum(cnna) / len(cnna), 3),
            }
    except Exception as e:
        res = {"gnina_ok": False, "gnina_err": str(e)[:120]}
    rpath.write_text(json.dumps(res, indent=2))
    return key, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gnina", "gpu", "finalize"], required=True)
    args = ap.parse_args()

    assets = {t: orc.load_target_asset(FIX, t) for t in TARGETS}
    eval_items = build_eval_items(assets)
    on_target = [it for it in eval_items if not it["is_cross_target"]]

    if args.mode == "gnina":
        ncpu = int(os.environ.get("LSB_DJOB_NUMPROC", "8"))
        workers = max(1, ncpu // 2)
        print(f"[HPC GNINA CPU] Docking {len(on_target)} complexes with {workers} workers...", flush=True)
        jobs = [
            (it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(P1 / "gnina_cache"))
            for it in on_target
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            gn_map = dict(pool.map(_dock_one_hpc, jobs))
        (P1 / "gnina_2s_results.json").write_text(json.dumps(gn_map, indent=2))
        print(f"[HPC GNINA DONE] Saved {len(gn_map)} entries -> {P1 / 'gnina_2s_results.json'}", flush=True)

    elif args.mode == "gpu":
        bz_pairs = list(dict.fromkeys((it["target"], it["smi"]) for it in eval_items))
        ho_cache = P1 / "heldout_blind_cache"
        # 1) Seed 101 blind HF Boltz-2 (seed 42 already cached from RunPod!)
        print(f"[HPC GPU] Running seed=101 blind HF Boltz-2 ({len(bz_pairs)} complexes)...", flush=True)
        orc.score_boltz_batch(
            bz_pairs, assets, ho_cache, P1 / "heldout_hpc", "blind_hf",
            use_pocket_constraint=False, recycles=3, steps=50, seed=101, write_pae=True,
        )
        # 2) Unseen Protenix Base v1.0.0 on all 32 on-target complexes
        print(f"[HPC GPU] Running unseen Protenix Base v1.0.0 ({len(on_target)} complexes)...", flush=True)
        px_map = orc.score_protenix_batch(
            [(it["key"], it["target"], it["smi"]) for it in on_target],
            assets, P1 / "heldout_hpc" / "protenix_base",
            model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17,
        )
        (P1 / "protenix_base_results.json").write_text(json.dumps(px_map, indent=2))
        print(f"[HPC GPU DONE] Saved {len(px_map)} Protenix Base entries!", flush=True)

    elif args.mode == "finalize":
        ho_cache = P1 / "heldout_blind_cache"
        gn_map = json.loads((P1 / "gnina_2s_results.json").read_text()) if (P1 / "gnina_2s_results.json").exists() else {}
        px_map = json.loads((P1 / "protenix_base_results.json").read_text()) if (P1 / "protenix_base_results.json").exists() else {}

        def _load_bz(t, smi, sd):
            mode_tag = f"blind_r3_s50_sd{sd}"
            cid = f"{t}_b_{hashlib.sha256(f'{mode_tag}:{t}:{smi}'.encode()).hexdigest()[:16]}"
            p = ho_cache / cid / "result.json"
            return json.loads(p.read_text()) if p.exists() else {}

        ref_contacts = {}
        for t in TARGETS:
            rsmi = assets[t]["ref_smi"]
            c1 = set(_load_bz(t, rsmi, 42).get("contacts", []))
            c2 = set(_load_bz(t, rsmi, 101).get("contacts", []))
            ref_contacts[t] = c1 | c2

        rows = []
        for it in eval_items:
            t, smi = it["target"], it["smi"]
            r1, r2 = _load_bz(t, smi, 42), _load_bz(t, smi, 101)
            oks = [r for r in (r1, r2) if r.get("status") == "ok"]
            prof = cv4.medchem_profile(smi)
            m = Chem.MolFromSmiles(smi)
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
            tan_crys = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 4) if fp is not None else 0.0
            rset = ref_contacts.get(t, set())
            jaccs = [len(set(r.get("contacts", [])) & rset) / max(1, len(set(r.get("contacts", [])) | rset)) for r in oks] if rset else [0.0]

            def _mean(f):
                vs = [float(r[f]) for r in oks if r.get(f) is not None]
                return round(statistics.mean(vs), 4) if vs else None

            row = {
                **it, **prof,
                "tan_to_crystal": tan_crys,
                "n_boltz_seeds": len(oks),
                "blind_ipsae": _mean("ipsae"),
                "blind_pkt_ipsae": _mean("pocket_ipsae"),
                "blind_iptm": _mean("iptm"),
                "blind_aff_prob": _mean("aff_prob"),
                "blind_aff_val": _mean("aff_val"),
                "blind_in_pkt_frac": _mean("in_pocket_atom_frac"),
                "blind_pkt_jacc": round(statistics.mean(jaccs), 4) if jaccs else 0.0,
                "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
                **px_map.get(it["key"], {}),
                **gn_map.get(it["key"], {}),
            }
            rows.append(row)

        out = P1 / "phase1_pilot_2seed_3oracle_final.json"
        out.write_text(json.dumps({"evaluations": rows}, indent=2))
        print(f"[FINALIZE DONE] Wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
