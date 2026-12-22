"""Phase 2 Controlled Benchmarks (v4.1): Post-Cutoff 2026 PDBs & 4-Tier Oracle Scaling Ladder.

Two clean, high-signal experiments under identical oracle budget (N = 60 calls/arm = 5 waves x 12)
with strict CPU/GPU separation for free DTU HPC (and full RunPod compatibility):

Suite 1 (`--suite postcutoff_v41`):
  Targets: `9o0z` (2026-12-16 TEAD1-YBD), `21er` (2026-12-16 Hsp90a), `4zzn` (338 aa kinase).
  Arms (ZERO Vina anywhere in search; `write_pae=True` -> true `pocket_ipSAE` replaces flat ipTM):
    1. `molpal_vs`          — Published MolPAL-GP (Graff 2021, blind Boltz-2 + pocket_ipSAE)
    2. `graph_ga`           — Published Graph GA (Jensen 2019, blind Boltz-2 + pocket_ipSAE)
    3. `v41_union_blind`    — v4.1 Flagship (Count-Tanimoto+PhysRBF+GLS GP-BO over GraphGA+ZINC, blind)
    4. `v41_union_pkt`      — Exact same v4.1 Flagship with pocket constraint (tests blind vs pkt)
    5. `v41_abinitio_blind` — Pure ab initio v4.1 from benzene (zero library, blind + pocket_ipSAE)

Suite 2 (`--suite oracle_ladder`):
  Targets: `brd4`, `9o0z` (2026-12-16), `21er` (2026-12-16).
  EXACT SAME `v41_union` optimizer swapping ONLY the black-box structural oracle:
    1. `tier0_vina_only`     — Classical rigid-receptor AutoDock Vina (CPU only, zero folding!)
    2. `tier1_protenix_tiny` — Protenix-Tiny v0.5.0 (443 MB lightweight folder)
    3. `tier2_protenix_base` — Protenix-Base v1.0.0 (1.48 GB open AF3 folder, zero Boltz-2!)
    4. `tier3_boltz2_blind`  — Boltz-2 Blind + pocket_ipSAE (co-folding + affinity)

Modes (strict CPU/GPU separation for HPC):
  --mode search_cpu  : Runs `tier0_vina_only` (oracle_ladder only; pure CPU)
  --mode search_gpu  : Runs all GPU folding search waves (pure batched GPU)
  --mode eval_gnina  : Runs unseen 2-seed GNINA (Vina + CNNscore) on CPU (-q hpc)
  --mode eval_gpu    : Runs 2-seed blind HF Boltz-2 (s42, s101) + Protenix Base v1.0.0 on GPU
  --mode finalize    : Merges all 3 oracles + PoseBusters + cross-target selectivity into final JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import chem_v4 as cv4
import optimizers_v4 as opt
import oracles_v4 as orc


SUITES = {
    "postcutoff_v41": {
        "targets": ["9o0z", "21er", "4zzn"],
        "arms": [
            # (arm_name, algo, oracle_kind, use_pkt, init_kind)
            ("molpal_vs",          "molpal",     "boltz2", False, "zinc"),
            ("graph_ga",           "graph_ga",   "boltz2", False, "zinc"),
            ("v41_union_blind",    "gpbo_union", "boltz2", False, "zinc"),
            ("v41_union_pkt",      "gpbo_union", "boltz2", True,  "zinc"),
            ("v41_abinitio_blind", "gpbo_ga",    "boltz2", False, "benzene"),
        ],
    },
    "oracle_ladder": {
        "targets": ["brd4", "9o0z", "21er"],
        "arms": [
            ("tier0_vina_only",     "gpbo_union", "vina",          False, "zinc"),
            ("tier1_protenix_tiny", "gpbo_union", "protenix_tiny", False, "zinc"),
            ("tier2_protenix_base", "gpbo_union", "protenix_base", False, "zinc"),
            ("tier3_boltz2_blind",  "gpbo_union", "boltz2",        False, "zinc"),
        ],
    },
}


def build_benzene_init_batch(batch_size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    smis = ["c1ccccc1"]
    seen = set(smis)
    attempts = 0
    while len(smis) < batch_size and attempts < 800:
        attempts += 1
        parent = rng.choice(smis)
        cand = cv4.mutate_mol(parent, rng, max_atoms=28, require_clean=True, n_steps=rng.choice((1, 2)), max_sa=4.0)
        if cand and cand not in seen:
            seen.add(cand)
            smis.append(cand)
    return smis[:batch_size]


def select_diverse_zinc_init(lib_smis: list[str], lib_x2: np.ndarray, batch_size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    idxs = list(range(len(lib_smis)))
    rng.shuffle(idxs)
    chosen_smis = []
    chosen_vecs = []
    for idx in idxs:
        v = lib_x2[idx]
        s = float(v.sum())
        if chosen_vecs:
            if any(float(np.dot(v, pv)) / max(s + float(pv.sum()) - float(np.dot(v, pv)), 1e-8) >= 0.45 for pv in chosen_vecs):
                continue
        chosen_smis.append(lib_smis[idx])
        chosen_vecs.append(v)
        if len(chosen_smis) >= batch_size:
            break
    return chosen_smis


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


# ---------------------------------------------------------------------------
# CPU Vina Oracle (for Tier-0 Classical Rigid-Docking Control + Held-Out GNINA)
# ---------------------------------------------------------------------------

def _dock_one_vina(args: tuple) -> tuple[str, str, dict]:
    t, smi, pdb, ref_sdf, cache_dir_s, gnina_bin = args
    cid = f"{t}_{hashlib.sha256(f'vina_search:{t}:{smi}'.encode()).hexdigest()[:16]}"
    cdir = Path(cache_dir_s) / cid
    rp = cdir / "result.json"
    if rp.exists():
        d = json.loads(rp.read_text())
        if d.get("status") == "ok":
            return t, smi, d
    cdir.mkdir(exist_ok=True, parents=True)
    in_sdf = cdir / "in.sdf"
    out_sdf = cdir / "dock.sdf"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return t, smi, {"status": "failed", "fold_score": 0.0}
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 4201
    if AllChem.EmbedMolecule(mh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, params) != 0:
            return t, smi, {"status": "failed", "fold_score": 0.0}
    if AllChem.UFFHasAllMoleculeParams(mh):
        AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    with Chem.SDWriter(str(in_sdf)) as w:
        w.write(mh)
    try:
        subprocess.run([
            gnina_bin, "-r", pdb, "-l", str(in_sdf),
            "--autobox_ligand", ref_sdf, "--autobox_add", "4",
            "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
            "--seed", "4201", "--cpu", "2", "--exhaustiveness", "8", "--num_modes", "1",
            "-o", str(out_sdf),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
        poses = [p for p in Chem.SDMolSupplier(str(out_sdf)) if p is not None]
        if not poses:
            raise RuntimeError("no pose")
        vina = float(poses[0].GetProp("minimizedAffinity"))
        # Map Vina [-4 .. -12] kcal/mol cleanly onto [0 .. 1.0]
        fs = round(min(1.10, max(0.0, (-4.0 - vina) / 8.0)), 5)
        res = {"status": "ok", "vina": round(vina, 3), "fold_score": fs}
    except Exception as e:
        res = {"status": "failed", "reason": str(e)[:100], "fold_score": 0.0}
    rp.write_text(json.dumps(res, indent=2))
    return t, smi, res


def _dock_one_gnina_2seed(args: tuple) -> tuple[str, dict]:
    key, t, smi, pdb, ref_sdf, cache_dir_s, gnina_bin = args
    cid = f"{t}_{hashlib.sha256(f'gn2s:{t}:{smi}'.encode()).hexdigest()[:16]}"
    cdir = Path(cache_dir_s) / cid
    rp = cdir / "result.json"
    if rp.exists():
        d = json.loads(rp.read_text())
        if d.get("gnina_ok"):
            return key, d
    cdir.mkdir(exist_ok=True, parents=True)
    in_sdf = cdir / "in.sdf"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return key, {"gnina_ok": False}
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 99911
    if AllChem.EmbedMolecule(mh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, params) != 0:
            return key, {"gnina_ok": False}
    if AllChem.UFFHasAllMoleculeParams(mh):
        AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    mh.SetProp("_Name", key)
    with Chem.SDWriter(str(in_sdf)) as w:
        w.write(mh)

    vs, css, cas = [], [], []
    for sd in (7771, 7772):
        dock_out = cdir / f"dock_{sd}.sdf"
        cnn_out = cdir / f"cnn_{sd}.sdf"
        try:
            subprocess.run([
                gnina_bin, "-r", pdb, "-l", str(in_sdf),
                "--autobox_ligand", ref_sdf, "--autobox_add", "4",
                "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
                "--seed", str(sd), "--cpu", "2", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(dock_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
            subprocess.run([
                gnina_bin, "-r", pdb, "-l", str(dock_out),
                "--score_only", "--cnn_scoring", "rescore", "--no_gpu", "--cpu", "2",
                "-o", str(cnn_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
            for pose in Chem.SDMolSupplier(str(cnn_out)):
                if pose is None:
                    continue
                vs.append(float(pose.GetProp("minimizedAffinity")))
                css.append(float(pose.GetProp("CNNscore")))
                cas.append(float(pose.GetProp("CNNaffinity")))
                break
        except Exception:
            pass
    if vs:
        res = {
            "gnina_ok": True,
            "vina_2s_mean": round(sum(vs) / len(vs), 3),
            "vina_2s_best": round(min(vs), 3),
            "cnn_score_2s": round(sum(css) / len(css), 4),
            "cnn_aff_2s": round(sum(cas) / len(cas), 3),
        }
    else:
        res = {"gnina_ok": False}
    rp.write_text(json.dumps(res, indent=2))
    return key, res


# ---------------------------------------------------------------------------
# Search Loop (Supports Boltz-2, Protenix-Tiny, Protenix-Base, and CPU Vina)
# ---------------------------------------------------------------------------

def run_search(
    suite_name: str,
    work_dir: Path,
    shared_cache: Path,
    assets: dict[str, dict],
    zinc_path: Path,
    *,
    batch_size: int = 12,
    n_waves: int = 4,
    only_oracles: set[str] | None = None,
    cpu_workers: int = 4,
) -> None:
    cfg = SUITES[suite_name]
    targets = cfg["targets"]
    arms = [a for a in cfg["arms"] if (only_oracles is None or a[2] in only_oracles)]
    if not arms:
        print(f"[SEARCH] No matching arms for suite={suite_name} oracles={only_oracles}", flush=True)
        return

    work_dir.mkdir(exist_ok=True, parents=True)
    prog_path = work_dir / f"search_progress_{suite_name}.json"
    existing = json.loads(prog_path.read_text()) if prog_path.exists() else {}

    t_lib = time.monotonic()
    lib_smis = [ln.strip() for ln in zinc_path.read_text().splitlines() if ln.strip()]
    lib_x2, lib_x3, lib_xp = opt.featurize_smiles_batch(lib_smis)
    lib_mchem = np.array([cv4.medchem_multiplier(s) for s in lib_smis], dtype=np.float64)
    print(f"  [LIBRARY] {len(lib_smis)} zero-leakage clean ZINC mols featurized in {time.monotonic()-t_lib:.1f}s", flush=True)

    init_zinc = select_diverse_zinc_init(lib_smis, lib_x2, batch_size, seed=20261222)
    init_benz = build_benzene_init_batch(batch_size, seed=20261222)

    runs: dict[tuple[str, str], dict] = {}
    for t in targets:
        for arm_name, algo, oracle_kind, use_pkt, init_kind in arms:
            k = f"{t}:{arm_name}"
            if k in existing and len(existing[k].get("evaluated", [])) >= (n_waves + 1) * batch_size:
                print(f"  [SKIP DONE] {k} already has {len(existing[k]['evaluated'])} evals", flush=True)
                continue
            runs[(t, arm_name)] = {
                "target": t,
                "arm": arm_name,
                "algo": algo,
                "oracle_kind": oracle_kind,
                "use_pocket_constraint": use_pkt,
                "init_kind": init_kind,
                "evaluated": [],
                "seen": set(),
                "wave_stats": [],
            }

    if not runs:
        print(f"[SEARCH] All arms for {suite_name} ({only_oracles}) already complete!", flush=True)
        return

    bz_cache = shared_cache / "boltz_search_pae_cache"
    px_cache = shared_cache / "protenix_search_cache"
    vn_cache = shared_cache / "vina_search_cache"

    for wave in range(0, n_waves + 1):
        tw = time.monotonic()
        print(f"\n================ [{suite_name}] WAVE {wave}/{n_waves} ================", flush=True)
        proposals: dict[tuple[str, str], list[str]] = {}
        bz_items: list[tuple[str, str, bool]] = []
        px_tiny_items: list[tuple[str, str, str]] = []
        px_base_items: list[tuple[str, str, str]] = []
        vina_items: list[tuple[str, str]] = []

        for (t, arm_name), st in runs.items():
            algo = st["algo"]
            okind = st["oracle_kind"]
            use_pkt = st["use_pocket_constraint"]
            init_kind = st["init_kind"]
            rng = random.Random(200003 * (wave + 1) + abs(hash(f"{suite_name}:{t}:{arm_name}")) % 99991)
            if wave == 0:
                batch = list(init_zinc) if init_kind == "zinc" else list(init_benz)
                loo_r2 = None
            else:
                if algo == "molpal":
                    batch, loo_r2 = opt.propose_molpal_batch(
                        st["evaluated"], lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem, st["seen"], batch_size, rng
                    )
                elif algo == "graph_ga":
                    batch = opt.propose_graph_ga_batch(st["evaluated"], st["seen"], batch_size, rng)
                    loo_r2 = None
                elif algo == "gpbo_union":
                    batch, loo_r2, _ = opt.propose_gpbo_union_batch(
                        st["evaluated"], lib_smis, lib_x2, lib_x3, lib_xp, lib_mchem, st["seen"], batch_size, rng
                    )
                else:
                    batch, loo_r2, _ = opt.propose_gpbo_graphga_batch(
                        st["evaluated"], st["seen"], batch_size, rng
                    )
            proposals[(t, arm_name)] = batch
            st["seen"].update(batch)
            st["_last_loo_r2"] = loo_r2
            for smi in batch:
                if okind == "boltz2":
                    bz_items.append((t, smi, use_pkt))
                elif okind == "protenix_tiny":
                    px_tiny_items.append((f"{t}::{smi}", t, smi))
                elif okind == "protenix_base":
                    px_base_items.append((f"{t}::{smi}", t, smi))
                elif okind == "vina":
                    vina_items.append((t, smi))

        # Score each oracle class in ONE single batched pass!
        bz_res = {}
        if bz_items:
            bz_res = orc.score_boltz_mixed_batch(
                list(dict.fromkeys(bz_items)), assets, bz_cache, work_dir / "waves_bz",
                f"{suite_name}_w{wave:02d}", recycles=1, steps=20, seed=29, write_pae=True,
            )
        px_tiny_res = {}
        if px_tiny_items:
            uniq = list({k: (k, t, s) for k, t, s in px_tiny_items}.values())
            px_tiny_res = orc.score_protenix_batch(
                uniq, assets, work_dir / f"waves_px_tiny_w{wave:02d}",
                model_name="protenix_tiny_default_v0.5.0", cycles=2, steps=15, seed=29, cache_dir=px_cache,
            )
        px_base_res = {}
        if px_base_items:
            uniq = list({k: (k, t, s) for k, t, s in px_base_items}.values())
            px_base_res = orc.score_protenix_batch(
                uniq, assets, work_dir / f"waves_px_base_w{wave:02d}",
                model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=29, cache_dir=px_cache,
            )
        vina_res = {}
        if vina_items:
            uniq_v = list(dict.fromkeys(vina_items))
            tasks = [
                (t, smi, assets[t]["pdb"], assets[t]["sdf"], str(vn_cache), str(orc.GNINA_BIN))
                for t, smi in uniq_v
            ]
            with ProcessPoolExecutor(max_workers=cpu_workers) as ex:
                for t, smi, res in ex.map(_dock_one_vina, tasks):
                    vina_res[(t, smi)] = res

        # Update run records
        for (t, arm_name), st in runs.items():
            okind = st["oracle_kind"]
            use_pkt = st["use_pocket_constraint"]
            wave_scores = []
            for smi in proposals[(t, arm_name)]:
                if okind == "boltz2":
                    raw = bz_res.get((t, smi, use_pkt), {"status": "failed", "fold_score": 0.0})
                elif okind == "protenix_tiny":
                    raw = px_tiny_res.get(f"{t}::{smi}", {"px_status": "failed", "fold_score": 0.0})
                elif okind == "protenix_base":
                    raw = px_base_res.get(f"{t}::{smi}", {"px_status": "failed", "fold_score": 0.0})
                else:
                    raw = vina_res.get((t, smi), {"status": "failed", "fold_score": 0.0})

                fs = float(raw.get("fold_score", 0.0))
                tot, mc, prof = orc.compute_total_objective(fs, smi)
                entry = {
                    "wave": wave,
                    "smi": smi,
                    "fold_score": fs,
                    "m_chem": mc,
                    "total_score": tot,
                    "qed": prof.get("qed", 0.0),
                    "ertl_sa": prof.get("ertl_sa", 10.0),
                    "logp": prof.get("logp", 0.0),
                    "rings": prof.get("rings", 0),
                    "atoms": prof.get("atoms", 0),
                }
                for fld in (
                    "iptm", "pocket_ipsae", "ipsae", "aff_prob", "aff_val",
                    "in_pocket_atom_frac", "geom_pb_pass",
                    "px_iptm", "px_contact_prob", "px_pocket_ipsae", "vina",
                ):
                    if fld in raw:
                        entry[fld] = raw[fld]
                st["evaluated"].append(entry)
                wave_scores.append(tot)

            best_all = max(st["evaluated"], key=lambda e: e["total_score"])
            top3_mean = statistics.mean(
                e["total_score"] for e in sorted(st["evaluated"], key=lambda e: e["total_score"], reverse=True)[:3]
            )
            w_stat = {
                "wave": wave,
                "n_eval": len(st["evaluated"]),
                "wave_mean": round(statistics.mean(wave_scores), 4) if wave_scores else 0.0,
                "best_total": round(best_all["total_score"], 4),
                "top3_mean": round(top3_mean, 4),
                "best_fs": best_all["fold_score"],
                "best_qed": best_all["qed"],
                "best_sa": best_all["ertl_sa"],
                "gp_loo_r2": st["_last_loo_r2"],
            }
            st["wave_stats"].append(w_stat)
            extra = ""
            if okind == "boltz2":
                extra = (
                    f"pktIP={best_all.get('pocket_ipsae')} AffP={best_all.get('aff_prob')} "
                    f"AffV={best_all.get('aff_val')} inPkt={best_all.get('in_pocket_atom_frac')} 3D={best_all.get('geom_pb_pass')}"
                )
            elif okind.startswith("protenix"):
                extra = f"pxTM={best_all.get('px_iptm')} pxC={best_all.get('px_contact_prob')} pxIP={best_all.get('px_pocket_ipsae')}"
            else:
                extra = f"Vina={best_all.get('vina')}"
            print(
                f"  [{t:4s} | {arm_name:19s} w{wave}] N={w_stat['n_eval']:2d} "
                f"top3={w_stat['top3_mean']:.3f} best={w_stat['best_total']:.3f} "
                f"({extra} QED={best_all['qed']:.2f} SA={best_all['ertl_sa']:.2f} R={best_all['rings']}) LOO={st['_last_loo_r2']}",
                flush=True,
            )

        # Merge and persist checkpoint atomically so CPU and GPU search arms never clobber each other!
        merged = json.loads(prog_path.read_text()) if prog_path.exists() else {}
        for (t, arm_name), st in runs.items():
            merged[f"{t}:{arm_name}"] = {k: v for k, v in st.items() if k != "seen"}
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged, indent=2))
        tmp.replace(prog_path)
        print(f"  [{suite_name} WAVE {wave} DONE in {time.monotonic()-tw:.0f}s]", flush=True)


# ---------------------------------------------------------------------------
# Strict Independent 2-Seed Blind HF Boltz-2 + Protenix Base + 2-Seed GNINA
# ---------------------------------------------------------------------------

def build_eval_items(suite_name: str, work_dir: Path, assets: dict[str, dict], top_k: int = 3) -> list[dict]:
    cfg = SUITES[suite_name]
    targets = cfg["targets"]
    prog = json.loads((work_dir / f"search_progress_{suite_name}.json").read_text())
    items: list[dict] = []

    for t in targets:
        items.append({
            "key": f"crystal_{t}",
            "target": t,
            "arm": "crystal",
            "rank": 0,
            "smi": assets[t]["ref_smi"],
            "is_cross_target": False,
            "design_target": t,
        })

    top1_map: dict[tuple[str, str], str] = {}
    for t in targets:
        for arm_name, _, _, _, _ in cfg["arms"]:
            k = f"{t}:{arm_name}"
            if k not in prog:
                continue
            topk = select_top_k_diverse(prog[k]["evaluated"], k=top_k, max_tan=0.65)
            for rk, ent in enumerate(topk, 1):
                if rk == 1:
                    top1_map[(t, arm_name)] = ent["smi"]
                items.append({
                    "key": f"{t}_{arm_name}_top{rk}",
                    "target": t,
                    "arm": arm_name,
                    "rank": rk,
                    "smi": ent["smi"],
                    "search_total_score": ent["total_score"],
                    "search_fold_score": ent["fold_score"],
                    "is_cross_target": False,
                    "design_target": t,
                })

    # Full NxN Cross-Target Selectivity Matrix for every arm's top-1 design!
    for t_des in targets:
        for t_other in targets:
            if t_other == t_des:
                continue
            for arm_name, _, _, _, _ in cfg["arms"]:
                smi = top1_map.get((t_des, arm_name))
                if smi:
                    items.append({
                        "key": f"xtarget_{t_des}_to_{t_other}_{arm_name}",
                        "target": t_other,
                        "arm": arm_name,
                        "rank": 1,
                        "smi": smi,
                        "is_cross_target": True,
                        "design_target": t_des,
                    })
    return items


def run_eval_gnina(suite_name: str, work_dir: Path, shared_cache: Path, assets: dict[str, dict], workers: int = 4) -> None:
    items = [it for it in build_eval_items(suite_name, work_dir, assets) if not it["is_cross_target"]]
    gn_cache = shared_cache / "heldout_gnina_2s_cache"
    print(f"[EVAL GNINA {suite_name}] Docking {len(items)} on-target complexes with {workers} workers...", flush=True)
    tasks = [
        (it["key"], it["target"], it["smi"], assets[it["target"]]["pdb"], assets[it["target"]]["sdf"], str(gn_cache), str(orc.GNINA_BIN))
        for it in items
    ]
    out = {}
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for key, res in ex.map(_dock_one_gnina_2seed, tasks):
            out[key] = res
    (work_dir / f"eval_gnina_{suite_name}.json").write_text(json.dumps(out, indent=2))
    print(f"[EVAL GNINA {suite_name}] DONE {len(out)} complexes in {time.monotonic()-t0:.1f}s", flush=True)


def run_eval_gpu(suite_name: str, work_dir: Path, shared_cache: Path, assets: dict[str, dict]) -> None:
    items = build_eval_items(suite_name, work_dir, assets)
    bz_pairs = list(dict.fromkeys((it["target"], it["smi"]) for it in items))
    ho_bz_cache = shared_cache / "heldout_blind_hf_cache"
    ho_px_cache = shared_cache / "heldout_protenix_base_cache"

    print(f"[EVAL GPU {suite_name}] 2-seed blind HF Boltz-2 (s42 & s101) on {len(bz_pairs)} unique pairs...", flush=True)
    for sd in (42, 101):
        orc.score_boltz_batch(
            bz_pairs, assets, ho_bz_cache, work_dir / "heldout_bz", f"{suite_name}_blind_hf",
            use_pocket_constraint=False, recycles=3, steps=50, seed=sd, write_pae=True,
        )

    on_target = [it for it in items if not it["is_cross_target"]]
    print(f"[EVAL GPU {suite_name}] Protenix Base v1.0.0 on {len(on_target)} on-target complexes...", flush=True)
    px_map = orc.score_protenix_batch(
        [(it["key"], it["target"], it["smi"]) for it in on_target],
        assets, work_dir / f"heldout_px_{suite_name}",
        model_name="protenix_base_default_v1.0.0", cycles=4, steps=25, seed=17, cache_dir=ho_px_cache,
    )
    (work_dir / f"eval_protenix_{suite_name}.json").write_text(json.dumps(px_map, indent=2))
    print(f"[EVAL GPU {suite_name}] ALL GPU AUDITS DONE!", flush=True)


def run_finalize(suite_name: str, work_dir: Path, shared_cache: Path, assets: dict[str, dict]) -> None:
    cfg = SUITES[suite_name]
    targets = cfg["targets"]
    items = build_eval_items(suite_name, work_dir, assets)
    ho_bz_cache = shared_cache / "heldout_blind_hf_cache"
    px_map = json.loads((work_dir / f"eval_protenix_{suite_name}.json").read_text()) if (work_dir / f"eval_protenix_{suite_name}.json").exists() else {}
    gn_map = json.loads((work_dir / f"eval_gnina_{suite_name}.json").read_text()) if (work_dir / f"eval_gnina_{suite_name}.json").exists() else {}

    def _load_bz(t: str, smi: str, sd: int) -> dict:
        mode = f"blind_r3_s50_sd{sd}"
        cid = f"{t}_b_{hashlib.sha256(f'{mode}:{t}:{smi}'.encode()).hexdigest()[:16]}"
        rp = ho_bz_cache / cid / "result.json"
        return json.loads(rp.read_text()) if rp.exists() else {}

    ref_contacts: dict[str, set[str]] = {}
    for t in targets:
        rsmi = assets[t]["ref_smi"]
        ref_contacts[t] = set(_load_bz(t, rsmi, 42).get("contacts", [])) | set(_load_bz(t, rsmi, 101).get("contacts", []))

    rows = []
    for it in items:
        t, smi = it["target"], it["smi"]
        r42, r101 = _load_bz(t, smi, 42), _load_bz(t, smi, 101)
        oks = [r for r in (r42, r101) if r.get("status") == "ok"]
        prof = cv4.medchem_profile(smi)
        m = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
        tan_c = round(float(DataStructs.TanimotoSimilarity(fp, assets[t]["ref_fp"])), 4) if fp is not None else 0.0
        rset = ref_contacts.get(t, set())
        jaccs = [len(set(r.get("contacts", [])) & rset) / max(1, len(set(r.get("contacts", [])) | rset)) for r in oks] if rset else [0.0]

        def _m(fld):
            vals = [float(r[fld]) for r in oks if r.get(fld) is not None]
            return round(statistics.mean(vals), 4) if vals else None

        row = {
            **it,
            **prof,
            "n_blind_seeds": len(oks),
            "tan_to_crystal": tan_c,
            "blind_ipsae": _m("ipsae"),
            "blind_pkt_ipsae": _m("pocket_ipsae"),
            "blind_iptm": _m("iptm"),
            "blind_aff_prob": _m("aff_prob"),
            "blind_aff_val": _m("aff_val"),
            "blind_in_pkt_frac": _m("in_pocket_atom_frac"),
            "blind_pkt_jacc": round(statistics.mean(jaccs), 4) if jaccs else 0.0,
            "blind_pb_pass_rate": round(sum(1 for r in oks if r.get("geom_pb_pass")) / max(1, len(oks)), 2),
            "blind_vdw_clashes": _m("n_pl_vdw_clashes"),
            **px_map.get(it["key"], {}),
            **gn_map.get(it["key"], {}),
        }
        rows.append(row)

    out_path = work_dir / f"{suite_name}_2seed_3oracle_final.json"
    prog = json.loads((work_dir / f"search_progress_{suite_name}.json").read_text())
    out_path.write_text(json.dumps({
        "suite": suite_name,
        "targets": targets,
        "wave_trajectories": {k: v["wave_stats"] for k, v in prog.items()},
        "evaluations": rows,
    }, indent=2))

    # Print clean summary table
    print(f"\n================ {suite_name.upper()} 2-SEED 3-ORACLE SUMMARY ================")
    for t in targets:
        print(f"\n--- TARGET: {t.upper()} ---")
        print(f"{'Arm':20s} | {'ipSAE':>6s} {'pktIP':>6s} {'AffP':>6s} {'AffV':>6s} {'inPkt':>5s} {'PktJ':>5s} | {'pxTM':>5s} {'pxC':>5s} | {'Vina':>6s} {'CNN':>5s} | {'QED':>4s} {'SA':>4s} {'PB3D':>4s}")
        for arm in ["crystal"] + [a[0] for a in cfg["arms"]]:
            sub = [r for r in rows if not r["is_cross_target"] and r["target"] == t and r["arm"] == arm]
            if not sub:
                continue
            def _av(fld):
                vs = [r[fld] for r in sub if r.get(fld) is not None]
                return statistics.mean(vs) if vs else float("nan")
            print(
                f"{arm:20s} | {_av('blind_ipsae'):6.3f} {_av('blind_pkt_ipsae'):6.3f} "
                f"{_av('blind_aff_prob'):6.3f} {_av('blind_aff_val'):+6.2f} "
                f"{_av('blind_in_pkt_frac'):5.2f} {_av('blind_pkt_jacc'):5.2f} | "
                f"{_av('px_iptm'):5.3f} {_av('px_contact_prob'):5.3f} | "
                f"{_av('vina_2s_mean'):+6.2f} {_av('cnn_score_2s'):5.3f} | "
                f"{_av('qed'):4.2f} {_av('ertl_sa'):4.2f} {_av('blind_pb_pass_rate'):4.2f}"
            )
    print(f"\nSaved -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES.keys()), required=True)
    ap.add_argument("--mode", choices=["search_cpu", "search_gpu", "eval_gnina", "eval_gpu", "finalize"], required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path, required=True)
    ap.add_argument("--zinc", type=Path, required=True)
    ap.add_argument("--fix-dirs", type=str, required=True, help="Colon-separated fixture root directories")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-waves", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.environ["V4_FIX_DIRS"] = args.fix_dirs
    fix_roots = [Path(p) for p in args.fix_dirs.split(":") if p.strip()]
    assets = {t: orc.load_target_asset(fix_roots[0], t, extra_roots=fix_roots[1:]) for t in SUITES[args.suite]["targets"]}

    if args.mode == "search_cpu":
        run_search(args.suite, args.work_dir, args.shared_cache, assets, args.zinc,
                   batch_size=args.batch_size, n_waves=args.n_waves, only_oracles={"vina"}, cpu_workers=args.workers)
    elif args.mode == "search_gpu":
        run_search(args.suite, args.work_dir, args.shared_cache, assets, args.zinc,
                   batch_size=args.batch_size, n_waves=args.n_waves, only_oracles={"boltz2", "protenix_tiny", "protenix_base"})
    elif args.mode == "eval_gnina":
        run_eval_gnina(args.suite, args.work_dir, args.shared_cache, assets, workers=args.workers)
    elif args.mode == "eval_gpu":
        run_eval_gpu(args.suite, args.work_dir, args.shared_cache, assets)
    elif args.mode == "finalize":
        run_finalize(args.suite, args.work_dir, args.shared_cache, assets)


if __name__ == "__main__":
    main()
