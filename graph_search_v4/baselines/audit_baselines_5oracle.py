#!/usr/bin/env python3
"""Unified 5-Oracle + DBMol-C.7 Baseline Audit Pipeline (reuses Clean-v5.3 shared caches).

Aggregates completed baseline SMILES manifests (DeFoG, DiffSBDD, SynFormer, Fixed MSA-ON DBMol,
Crystal_Ref) across the 8 aligned thesis targets and evaluates them with 100% metric & cache parity
against `Clean-v5.3` and `GradStitching`:
  - Boltz-2 HF MSA 3-seed [42, 43, 44]
  - Protenix-Base HF MSA (4c / 25s / s17)
  - OpenFold3 HF MSA (3r / 50s / s42)
  - Chai-1 HF MSA (3r / 100s / s42)
  - Rigid & Co-Folded GNINA (Vina + CNNscore) + PoseBusters PB75 + MMFF94 strain
  - DBMol Sec. C.7 `BCov_3.5A` (reported on BOTH shared `pocket.json` AND strict 3.5A crystal pocket!),
    `Dist`, `AF3_Succ` (BZ/Chai ipTM >= 0.6 & >=1 pocket res <= 3.5A), `Div` (ECFP4 pairwise Tanimoto
    distance), `RefSim` (Tanimoto to reference crystal ligand), `QED`, `SA`, `PAINS/BRENK`.

Modes:
  --mode stage     : Merge manifests -> write `audit_dir/eval_manifest.json` + CPU prep Boltz/PX/OF3
                     (and export `m2lab_compatible_panel.json` for optional mypc splitting).
  --mode chai_prep : Run Chai-1 CPU feature prep (`.ctx.pt`) under `chai1` env.
  --mode summarize : Parse completed shared-cache folds + run rigid/co-folded GNINA + write
                     `baselines_5oracle_summary.{json,md}`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


CODE_DIR = Path("/work3/s224177/research_v4_20261222/code_v503_thesis")
DEFAULT_ROOT = Path("/work3/s224177/research_v4_20261222")
DEFAULT_SCORING = Path("/work3/s224177/overnight_20261217/scoring")
DEFAULT_FIX_DIRS = (
    "/work3/s224177/research_v4_20261222/fixtures:"
    "/work3/s224177/research_v4_20261222/fixtures_v414:"
    "/work3/s224177/overnight_20261217/scoring/fixtures"
)


def _ensure_code_path(code_dir: Path) -> None:
    s = str(code_dir)
    if s not in sys.path:
        sys.path.insert(0, s)


def load_entries(inputs: list[str]) -> list[dict]:
    entries: list[dict] = []
    seen: set[tuple[str, str, int]] = set()
    for pat in inputs:
        paths = sorted(glob.glob(pat)) or ([pat] if Path(pat).is_file() else [])
        for p_str in paths:
            d = json.loads(Path(p_str).read_text())
            if isinstance(d, list):
                rows = d
            else:
                rows = d.get("eval_manifest", [])
            for r in rows:
                t = str(r["target"]).lower()
                arm = str(r["arm"])
                rk = int(r.get("rank", 0))
                smi = str(r["smiles"])
                key = (t, arm, rk)
                if key in seen or not smi:
                    continue
                seen.add(key)
                entries.append(
                    {
                        "target": t,
                        "arm": arm,
                        "role": str(r.get("role", arm)),
                        "rank": rk,
                        "smiles": smi,
                        "name": str(r.get("name", f"{arm}_{t}_{rk:02d}")),
                    }
                )
    return entries


def _compute_ref_35a_pocket(fix_dir: Path) -> list[int]:
    """Compute strict 3.5A heavy-atom crystal pocket positions (1-indexed seq_pos) per DBMol Sec. 4.1."""
    pj = json.loads((fix_dir / "pocket.json").read_text())
    ref_mol = Chem.SDMolSupplier(str(fix_dir / "reference.sdf"), removeHs=True)[0]
    lig_xyz = ref_mol.GetConformer().GetPositions()
    # Map PDB residues to 1-indexed sequence positions via pocket.json auth->seq or sequential numbering
    from Bio.PDB import PDBParser
    import numpy as np

    struct = PDBParser(QUIET=True).get_structure("p", str(fix_dir / "protein.pdb"))[0]
    chain = next(iter(struct.get_chains()))
    std_res = [r for r in chain.get_residues() if r.id[0] == " "]
    lig_arr = np.asarray(lig_xyz, dtype=float)
    pos_35: list[int] = []
    for idx, res in enumerate(std_res, 1):
        coords = np.asarray(
            [a.get_coord() for a in res.get_atoms() if a.element != "H"],
            dtype=float,
        )
        if coords.size == 0:
            continue
        dmin = float(np.sqrt(((coords[:, None, :] - lig_arr[None, :, :]) ** 2).sum(-1)).min())
        if dmin <= 3.5:
            pos_35.append(idx)
    return pos_35


def _mean_safe(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return round(statistics.mean(clean), 4) if clean else None


def _ecfp4_diversity(smiles_list: list[str]) -> float | None:
    fps = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    if len(fps) < 2:
        return None
    dists = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            dists.append(1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    return round(statistics.mean(dists), 4) if dists else None


def _ref_sim(smi: str, ref_fp) -> float | None:
    m = Chem.MolFromSmiles(smi)
    if m is None or ref_fp is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    return round(float(DataStructs.TanimotoSimilarity(fp, ref_fp)), 4)


def stage_audit(args: argparse.Namespace) -> None:
    _ensure_code_path(args.code_dir)
    import oracles_extra_v4 as oex
    import oracles_v4 as orc
    import run_highutil_multioracle_wave as hu
    import run_phase4_v43 as p4

    entries = load_entries(args.inputs)
    if not entries:
        raise RuntimeError("No baseline entries loaded from --inputs")
    targets = sorted({e["target"] for e in entries})
    assets = p4.load_assets(args.fix_dirs, targets)

    shared_cache = args.root_dir / "shared_cache"
    msa_dir = args.root_dir / "msas"
    chai_msa_root = args.root_dir / "extra_models/msas_chai1"
    boltz_cache = args.scoring_dir / "cache/boltz"

    ho_bz = shared_cache / "heldout_blind_hf_cache_v410"
    ho_px = shared_cache / "heldout_protenix_base_msa_v47_cache"
    ho_of3 = shared_cache / "openfold3_msa_cache"
    ho_ch = shared_cache / "chai1_msa_cache"

    bz_seeds = [int(s) for s in args.bz_seeds]
    bz_todo = {sd: {} for sd in bz_seeds}
    px_todo: dict[str, dict] = {}
    of3_todo: dict[str, dict] = {}
    ch_todo: dict[str, dict] = {}

    for e in entries:
        t, smi = e["target"], e["smiles"]
        msa_p = msa_dir / f"{t}.a3m"
        has_msa = bool(msa_p.exists() and msa_p.stat().st_size > 100)
        ch_msa_d = chai_msa_root / t
        has_ch_msa = bool(ch_msa_d.exists() and any(ch_msa_d.glob("*.aligned.pqt")))

        for sd in bz_seeds:
            cid = hu.bz_cache_id(t, smi, False, False, has_msa, 3, 50, sd)
            rp = ho_bz / cid / "result.json"
            ok = False
            if rp.exists():
                d = json.loads(rp.read_text())
                sp = d.get("struct_path") or str(ho_bz / cid / "model.pdb")
                ok = (d.get("status") == "ok" and Path(sp).exists())
            if not ok and cid not in bz_todo[sd]:
                bz_todo[sd][cid] = {
                    "cid": cid, "target": t, "smi": smi, "use_pkt": False,
                    "msa_path": str(msa_p.resolve()) if has_msa else None,
                }

        px_nm, px_cid = hu.px_cache_ids(t, smi, "protenix_base_default_v1.0.0", 4, 25, 17, has_msa)
        rp = ho_px / px_cid / "result.json"
        ok = False
        if rp.exists():
            d = json.loads(rp.read_text())
            sp = d.get("struct_path") or str(ho_px / px_cid / "model.cif")
            ok = (d.get("px_status") == "ok" and Path(sp).exists())
        if not ok and px_cid not in px_todo:
            px_todo[px_cid] = {
                "cid": px_cid, "px_nm": px_nm, "target": t, "smi": smi,
                "msa_path": str(msa_p.resolve()) if has_msa else None,
            }

        of3_cid = hu.of3_cache_id(t, smi, 3, 50, 42, has_msa)
        rp = ho_of3 / of3_cid / "result.json"
        if not (rp.exists() and json.loads(rp.read_text()).get("of3_status") == "ok") and of3_cid not in of3_todo:
            of3_todo[of3_cid] = {
                "cid": of3_cid, "target": t, "smi": smi,
                "msa_path": str(msa_p.resolve()) if has_msa else None,
            }

        ch_cid = hu.chai_cache_id(t, smi, 3, 100, 42, has_ch_msa)
        rp = ho_ch / ch_cid / "result.json"
        if not (rp.exists() and json.loads(rp.read_text()).get("chai_status") == "ok") and ch_cid not in ch_todo:
            ch_todo[ch_cid] = {
                "cid": ch_cid, "target": t, "smi": smi,
                "sequence": assets[t]["sequence"],
                "msa_dir": str(ch_msa_d.resolve()) if has_ch_msa else None,
            }

    eval_dir = args.audit_dir / "eval_batch"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Export clean m2lab-compatible panel for optional mypc splitting
    (args.audit_dir / "m2lab_compatible_panel.json").write_text(json.dumps(entries, indent=2))

    # Pre-stage Boltz-2 YAMLs & CPU process_inputs
    for sd in bz_seeds:
        todo = bz_todo[sd]
        if todo:
            bz_dir = eval_dir / f"bz_s{sd}"
            ydir = bz_dir / "yamls"
            ydir.mkdir(parents=True, exist_ok=True)
            for old in ydir.glob("*.yaml"):
                old.unlink()
            for cid, item in todo.items():
                a = assets[item["target"]]
                orc.write_boltz_yaml(
                    ydir / f"{cid}.yaml", a["sequence"], item["smi"],
                    pocket_positions=None, msa_path=Path(item["msa_path"]) if item["msa_path"] else None,
                )
            hu._preproc_boltz_on_cpu(ydir, bz_dir / "boltz_out", boltz_cache, seed=sd, threads=args.workers)

    # Pre-stage Protenix
    if px_todo:
        px_dir = eval_dir / "px"
        px_dir.mkdir(parents=True, exist_ok=True)
        px_inputs = []
        any_msa = False
        for item in px_todo.values():
            pchain: dict = {"sequence": assets[item["target"]]["sequence"], "count": 1}
            if item["msa_path"]:
                pchain["unpairedMsaPath"] = item["msa_path"]
                any_msa = True
            px_inputs.append({"name": item["px_nm"], "sequences": [{"proteinChain": pchain}, {"ligand": {"ligand": item["smi"], "count": 1}}]})
        (px_dir / "protenix_inputs.json").write_text(json.dumps(px_inputs, indent=2))
        (px_dir / "meta.json").write_text(json.dumps({"any_msa": any_msa}, indent=2))

    # Pre-stage OpenFold3
    if of3_todo:
        of3_dir = eval_dir / "of3"
        of3_dir.mkdir(parents=True, exist_ok=True)
        queries = {}
        import shutil
        for cid, item in of3_todo.items():
            t = item["target"]
            has_msa = bool(item["msa_path"])
            prot_chain: dict = {"molecule_type": "protein", "chain_ids": ["A"], "sequence": assets[t]["sequence"]}
            if has_msa:
                msa_copy_dir = of3_dir / "msa_of3" / t
                msa_copy_dir.mkdir(parents=True, exist_ok=True)
                msa_copy = msa_copy_dir / "colabfold_main.a3m"
                if msa_copy.is_symlink():
                    msa_copy.unlink()
                if not msa_copy.exists():
                    shutil.copy2(Path(item["msa_path"]).resolve(), msa_copy)
                prot_chain["main_msa_file_paths"] = [str(msa_copy.resolve())]
            queries[cid] = {
                "chains": [prot_chain, {"molecule_type": "ligand", "chain_ids": ["B"], "smiles": item["smi"]}],
                "use_msas": has_msa, "use_paired_msas": False, "use_main_msas": has_msa,
            }
        (of3_dir / "queries.json").write_text(json.dumps({"seeds": [42], "queries": queries}, indent=2))

    # Write campaign_spec.json & eval_manifest.json compatible with run_highutil_multioracle_wave.py!
    camp_spec = {
        "campaign_name": args.audit_dir.name,
        "shared_cache": str(shared_cache),
        "msa_dir": str(msa_dir),
        "chai_msa_root": str(chai_msa_root),
        "boltz_cache": str(boltz_cache),
        "fix_dirs": args.fix_dirs,
        "eval_top_k": 16,
        "bz_eval_seeds": bz_seeds,
        "runs": [],
    }
    (args.audit_dir / "campaign_spec.json").write_text(json.dumps(camp_spec, indent=2))

    eval_man: dict = {
        "entries": entries,
        "bz_eval_seeds": bz_seeds,
        "px_cfg": {"model_name": "protenix_base_default_v1.0.0", "cycles": 4, "steps": 25, "seed": 17, "cache_dir": str(ho_px)},
        "of3_cfg": {"recycles": 3, "steps": 50, "seed": 42, "cache_dir": str(ho_of3)},
        "chai_cfg": {"recycles": 3, "steps": 100, "seed": 42, "cache_dir": str(ho_ch)},
        "px_tasks": list(px_todo.values()),
        "of3_tasks": list(of3_todo.values()),
        "chai_tasks": list(ch_todo.values()),
    }
    for sd in bz_seeds:
        eval_man[f"bz_cfg_{sd}"] = {"recycles": 3, "steps": 50, "seed": sd, "cache_dir": str(ho_bz), "boltz_cache": str(boltz_cache)}
        eval_man[f"bz_tasks_{sd}"] = list(bz_todo[sd].values())
    (eval_dir / "eval_manifest.json").write_text(json.dumps(eval_man, indent=2))
    bz_s = ", ".join(f"BZ{sd}={len(bz_todo[sd])}" for sd in bz_seeds)
    print(f"[BASELINE AUDIT STAGE DONE] entries={len(entries)} targets={len(targets)} | {bz_s}, PX={len(px_todo)}, OF3={len(of3_todo)}, CHAI={len(ch_todo)}", flush=True)


def summarize_audit(args: argparse.Namespace) -> None:
    os.environ.setdefault("V4_GNINA", str(args.scoring_dir / "dock_binary.sh"))
    _ensure_code_path(args.code_dir)
    import chem_v4 as cv4
    import oracles_extra_v4 as oex
    import oracles_v4 as orc
    import run_highutil_multioracle_wave as hu
    import run_phase4_v43 as p4

    eval_dir = args.audit_dir / "eval_batch"
    man = json.loads((eval_dir / "eval_manifest.json").read_text())
    entries = man["entries"]
    targets = sorted({e["target"] for e in entries})
    assets = p4.load_assets(args.fix_dirs, targets)
    bz_seeds = [int(s) for s in man["bz_eval_seeds"]]

    msa_dir = args.root_dir / "msas"
    chai_msa_root = args.root_dir / "extra_models/msas_chai1"
    ho_bz = Path(man[f"bz_cfg_{bz_seeds[0]}"]["cache_dir"])
    ho_px = Path(man["px_cfg"]["cache_dir"])
    ho_of3 = Path(man["of3_cfg"]["cache_dir"])
    ho_ch = Path(man["chai_cfg"]["cache_dir"])

    def _is_cached(cache_root: Path, cid: str, key: str) -> bool:
        rp = cache_root / cid / "result.json"
        if not rp.exists():
            return False
        try:
            return json.loads(rp.read_text()).get(key) == "ok"
        except Exception:
            return False

    # Parse any freshly completed GPU outputs into shared caches (skipping already-cached entries)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sd in bz_seeds:
            tlist = [it for it in man.get(f"bz_tasks_{sd}", []) if not _is_cached(ho_bz, it["cid"], "status")]
            if tlist and (eval_dir / f"bz_s{sd}" / "boltz_out").exists():
                jobs = [(it, str(eval_dir / f"bz_s{sd}" / "boltz_out"), str(ho_bz), assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in tlist]
                res = list(ex.map(hu._parse_one_bz, jobs))
                print(f"  [PARSE BZ s{sd}] {sum(1 for _, d in res if d.get('status') == 'ok')}/{len(res)} ok", flush=True)
        px_todo = [it for it in man.get("px_tasks", []) if not _is_cached(ho_px, it["cid"], "px_status")]
        if px_todo and (eval_dir / "px" / "px_out").exists():
            jobs = [(it, str(eval_dir / "px" / "px_out"), str(ho_px), 17, assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"]) for it in px_todo]
            res = list(ex.map(hu._parse_one_px, jobs))
            print(f"  [PARSE PX] {sum(1 for _, d in res if d.get('px_status') == 'ok')}/{len(res)} ok", flush=True)
        of3_todo = [it for it in man.get("of3_tasks", []) if not _is_cached(ho_of3, it["cid"], "of3_status")]
        if of3_todo and (eval_dir / "of3" / "of3_out").exists():
            jobs = [(it, str(eval_dir / "of3" / "of3_out"), str(ho_of3), assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in of3_todo]
            res = list(ex.map(hu._parse_one_of3, jobs))
            print(f"  [PARSE OF3] {sum(1 for _, d in res if d.get('of3_status') == 'ok')}/{len(res)} ok", flush=True)
        ch_todo = [it for it in man.get("chai_tasks", []) if not _is_cached(ho_ch, it["cid"], "chai_status")]
        if ch_todo and (eval_dir / "chai" / "gpu_results.json").exists():
            ch_gpu = json.loads((eval_dir / "chai" / "gpu_results.json").read_text())
            jobs = [(it, ch_gpu.get(it["cid"], {}), str(ho_ch), assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in ch_todo]
            res = list(ex.map(hu._parse_one_chai, jobs))
            print(f"  [PARSE CHAI] {sum(1 for _, d in res if d.get('chai_status') == 'ok')}/{len(res)} ok", flush=True)

    # Precompute reference fingerprints & strict 3.5A crystal pockets
    ref_fps = {}
    ref_35_pockets = {}
    for t in targets:
        fdir = Path(assets[t]["sdf"]).parent
        rmol = Chem.SDMolSupplier(str(assets[t]["sdf"]), removeHs=True)[0]
        ref_fps[t] = AllChem.GetMorganFingerprintAsBitVect(rmol, 2, nBits=2048) if rmol else None
        ref_35_pockets[t] = _compute_ref_35a_pocket(fdir)

    gnina_cache = args.audit_dir / "gnina_cache.json"
    gnina_map = json.loads(gnina_cache.read_text()) if gnina_cache.exists() else {}
    if not args.skip_gnina:
        gnina_todo: list[tuple[str, str, str]] = []
        seen_gk: set[str] = set()
        for e in entries:
            gk = f"{e['target']}:{e['smiles']}"
            if gk not in gnina_map and gk not in seen_gk:
                seen_gk.add(gk)
                key_id = hashlib.sha256(gk.encode("utf-8")).hexdigest()[:16]
                gnina_todo.append((key_id, e["target"], e["smiles"]))
        if gnina_todo:
            print(f"  [GNINA 2-SEED] scoring {len(gnina_todo)} unique (target, smiles) pairs with {args.workers} CPUs (chunked<=12, per-chunk checkpointed)...", flush=True)
            by_t: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for item in gnina_todo:
                by_t[item[1]].append(item)
            chunk_sz = max(1, int(getattr(args, "gnina_chunk_size", 4)))
            for tgt in sorted(by_t):
                sub_all = by_t[tgt]
                for ci in range(0, len(sub_all), chunk_sz):
                    sub = sub_all[ci : ci + chunk_sz]
                    id_to_gk = {kid: f"{t}:{smi}" for kid, t, smi in sub}
                    try:
                        g_out = orc.score_gnina_2seed_heldout(sub, assets, args.audit_dir / "gnina_tmp" / f"c{ci:03d}", cpus=args.workers)
                        for kid, gd in g_out.items():
                            gnina_map[id_to_gk[kid]] = gd
                        gnina_cache.write_text(json.dumps(gnina_map, indent=2))
                        print(f"    [GNINA {tgt} c{ci:03d}] {len(g_out)}/{len(sub)} saved to gnina_cache.json", flush=True)
                    except Exception as exc:
                        print(f"    [GNINA WARN {tgt} c{ci:03d}] failed: {exc}", flush=True)

    per_item_rows = []
    by_arm_target: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for e in entries:
        t, arm, smi = e["target"], e["arm"], e["smiles"]
        has_msa = bool((msa_dir / f"{t}.a3m").exists() and (msa_dir / f"{t}.a3m").stat().st_size > 100)
        has_ch_msa = bool((chai_msa_root / t).exists() and any((chai_msa_root / t).glob("*.aligned.pqt")))

        # Boltz-2 3-seed
        bz_recs = []
        for sd in bz_seeds:
            cid = hu.bz_cache_id(t, smi, False, False, has_msa, 3, 50, sd)
            rp = ho_bz / cid / "result.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("status") == "ok":
                    bz_recs.append(d)

        _, px_cid = hu.px_cache_ids(t, smi, "protenix_base_default_v1.0.0", 4, 25, 17, has_msa)
        px_d = json.loads((ho_px / px_cid / "result.json").read_text()) if (ho_px / px_cid / "result.json").exists() else {}
        of3_cid = hu.of3_cache_id(t, smi, 3, 50, 42, has_msa)
        of3_d = json.loads((ho_of3 / of3_cid / "result.json").read_text()) if (ho_of3 / of3_cid / "result.json").exists() else {}
        ch_cid = hu.chai_cache_id(t, smi, 3, 100, 42, has_ch_msa)
        ch_d = json.loads((ho_ch / ch_cid / "result.json").read_text()) if (ho_ch / ch_cid / "result.json").exists() else {}

        # Compute DBMol C.7 BCov_3.5A on BOTH shared pocket AND strict 3.5A ref pocket from Boltz seed-42 & Chai poses
        bcov_sh_bz, dist_sh_bz, succ_bz = None, None, None
        bcov_35ref_bz = None
        if bz_recs:
            sp0 = Path(bz_recs[0].get("struct_path", ""))
            if sp0.is_file():
                g_sh = oex.compute_pocket_bcov_dist(sp0, assets[t]["pocket_positions"], cutoff=3.5)
                g_35 = oex.compute_pocket_bcov_dist(sp0, ref_35_pockets[t], cutoff=3.5)
                bcov_sh_bz = g_sh.get("bcov_35A")
                dist_sh_bz = g_sh.get("pkt_dist_A")
                bcov_35ref_bz = g_35.get("bcov_35A")
                iptm_bz = _mean_safe([r.get("iptm") for r in bz_recs])
                succ_bz = 1.0 if (iptm_bz is not None and iptm_bz >= 0.6 and (bcov_sh_bz or 0.0) > 0.0) else 0.0

        bcov_sh_ch, dist_sh_ch, succ_ch, bcov_35ref_ch = None, None, None, None
        if ch_d.get("chai_status") == "ok" and ch_d.get("struct_path"):
            spc = Path(ch_d["struct_path"])
            if spc.is_file():
                g_sh = oex.compute_pocket_bcov_dist(spc, assets[t]["pocket_positions"], cutoff=3.5)
                g_35 = oex.compute_pocket_bcov_dist(spc, ref_35_pockets[t], cutoff=3.5)
                bcov_sh_ch = g_sh.get("bcov_35A")
                dist_sh_ch = g_sh.get("pkt_dist_A")
                bcov_35ref_ch = g_35.get("bcov_35A")
                iptm_ch = ch_d.get("chai_iptm")
                succ_ch = 1.0 if (iptm_ch is not None and float(iptm_ch) >= 0.6 and (bcov_sh_ch or 0.0) > 0.0) else 0.0

        # Rigid GNINA (from batched 2-seed cache)
        gk = f"{t}:{smi}"
        gd = gnina_map.get(gk, {})

        prof = cv4.medchem_profile(smi)
        bz_ip = _mean_safe([r.get("pocket_ipsae") for r in bz_recs])
        px_ip = px_d.get("px_pocket_ipsae")
        of3_ip = of3_d.get("of3_pocket_ipsae")
        ch_ip = ch_d.get("chai_pocket_ipsae")
        m4_ip = _mean_safe([bz_ip, px_ip, of3_ip, ch_ip])
        row = {
            **e,
            "bz_n_seeds": len(bz_recs),
            "bz_pkt_ipsae": bz_ip,
            "bz_iptm": _mean_safe([r.get("iptm") for r in bz_recs]),
            "bz_aff_p": _mean_safe([r.get("aff_prob") for r in bz_recs]),
            "bz_aff_v": _mean_safe([r.get("aff_val") for r in bz_recs]),
            "bz_pb75": _mean_safe([
                1.0 if (r.get("pb75_pass") if r.get("pb75_pass") is not None else r.get("geom_pb_pass")) else 0.0
                for r in bz_recs
                if (r.get("pb75_pass") is not None or r.get("geom_pb_pass") is not None)
            ]),
            "bz_strain": _mean_safe([r.get("mmff_strain_kcal") for r in bz_recs]),
            "px_pkt_ipsae": px_ip,
            "of3_pkt_ipsae": of3_ip,
            "ch_pkt_ipsae": ch_ip,
            "m4_pkt": m4_ip,
            "ch_iptm": ch_d.get("chai_iptm"),
            "bcov35_shared_bz": bcov_sh_bz,
            "bcov35_ref35_bz": bcov_35ref_bz,
            "dist_shared_bz": dist_sh_bz,
            "succ_bz": succ_bz,
            "bcov35_shared_ch": bcov_sh_ch,
            "bcov35_ref35_ch": bcov_35ref_ch,
            "dist_shared_ch": dist_sh_ch,
            "succ_ch": succ_ch,
            "vina": gd.get("vina_2s_mean"),
            "cnn": gd.get("cnn_score_2s"),
            "qed": prof.get("qed"),
            "sa": prof.get("ertl_sa"),
            "alerts": int(bool(prof.get("pains_alert")) or bool(prof.get("brenk_alert"))),
            "ref_sim": _ref_sim(smi, ref_fps[t]),
        }
        per_item_rows.append(row)
        by_arm_target[(arm, t)].append(row)

    if not args.skip_gnina:
        gnina_cache.write_text(json.dumps(gnina_map, indent=2))

    # Aggregate per-(arm, target) and overall per-arm means
    arms = sorted({e["arm"] for e in entries})
    arm_summaries = {}
    for arm in arms:
        t_rows = {}
        for t in targets:
            rs = by_arm_target.get((arm, t), [])
            if not rs:
                continue
            t_rows[t] = {
                "n": len(rs),
                "bz_pkt_ipsae": _mean_safe([r["bz_pkt_ipsae"] for r in rs]),
                "bz_iptm": _mean_safe([r["bz_iptm"] for r in rs]),
                "px_pkt_ipsae": _mean_safe([r["px_pkt_ipsae"] for r in rs]),
                "of3_pkt_ipsae": _mean_safe([r["of3_pkt_ipsae"] for r in rs]),
                "ch_pkt_ipsae": _mean_safe([r["ch_pkt_ipsae"] for r in rs]),
                "m4_pkt": _mean_safe([r["m4_pkt"] for r in rs]),
                "bcov35_sh_ch": _mean_safe([r["bcov35_shared_ch"] for r in rs]),
                "bcov35_ref35_ch": _mean_safe([r["bcov35_ref35_ch"] for r in rs]),
                "dist_ch": _mean_safe([r["dist_shared_ch"] for r in rs]),
                "succ_ch": _mean_safe([r["succ_ch"] for r in rs]),
                "bcov35_sh_bz": _mean_safe([r["bcov35_shared_bz"] for r in rs]),
                "bcov35_ref35_bz": _mean_safe([r["bcov35_ref35_bz"] for r in rs]),
                "dist_bz": _mean_safe([r["dist_shared_bz"] for r in rs]),
                "succ_bz": _mean_safe([r["succ_bz"] for r in rs]),
                "vina": _mean_safe([r["vina"] for r in rs]),
                "cnn": _mean_safe([r["cnn"] for r in rs]),
                "pb75": _mean_safe([r["bz_pb75"] for r in rs]),
                "strain": _mean_safe([r["bz_strain"] for r in rs]),
                "qed": _mean_safe([r["qed"] for r in rs]),
                "sa": _mean_safe([r["sa"] for r in rs]),
                "alerts_rate": _mean_safe([r["alerts"] for r in rs]),
                "ref_sim": _mean_safe([r["ref_sim"] for r in rs]),
                "div": _ecfp4_diversity([r["smiles"] for r in rs]),
            }
        # Macro-average across targets (matching DBMol Table 1 target-level mean!)
        metrics = [
            "bz_pkt_ipsae", "px_pkt_ipsae", "of3_pkt_ipsae", "ch_pkt_ipsae", "m4_pkt",
            "bcov35_sh_bz", "bcov35_ref35_bz", "dist_bz", "succ_bz",
            "bcov35_sh_ch", "bcov35_ref35_ch", "dist_ch", "succ_ch",
            "vina", "cnn", "pb75", "strain", "qed", "sa", "alerts_rate", "ref_sim", "div",
        ]
        arm_summaries[arm] = {
            "n_targets": len(t_rows),
            "macro_all": {m: _mean_safe([tr[m] for tr in t_rows.values()]) for m in metrics},
            "macro_postcutoff4": {m: _mean_safe([t_rows[t][m] for t in ("21er", "9o0z", "9tht", "36en") if t in t_rows]) for m in metrics},
            "macro_dbmol4": {m: _mean_safe([t_rows[t][m] for t in ("2p15", "3zme", "4zzn", "2iok") if t in t_rows]) for m in metrics},
            "per_target": t_rows,
        }

    out_json = args.audit_dir / "baselines_5oracle_summary.json"
    out_json.write_text(json.dumps({"arms": arm_summaries, "items": per_item_rows}, indent=2))
    print(f"Wrote {out_json}", flush=True)

    # Also write readable Markdown summary
    def _f(v: float | None, fmt: str = ".3f") -> str:
        return format(v, fmt) if v is not None else "–"

    md_lines = [f"# Baseline 5-Oracle + DBMol-C.7 Summary (`{args.audit_dir.name}`)\n"]
    for split_key, split_label in (
        ("macro_all", "All 8 Targets (Macro Mean)"),
        ("macro_postcutoff4", "Strict Post-Cutoff 4 Targets (`21er, 9o0z, 9tht, 36en`)"),
        ("macro_dbmol4", "LIT-PCBA / DBMol 4 Targets (`2p15, 3zme, 4zzn, 2iok`)"),
    ):
        md_lines.extend([
            f"## {split_label}\n",
            "| Arm | `BZ` | `PX` | `OF3` | `Chai` | `m4` | `BCov_sh(BZ)` | `BCov_35(BZ)` | `Dist(BZ)` | `Succ(BZ)` | `Vina` | `CNN` | `PB75` | `ΔE` | `QED` | `SA` | `RefSim` | `Div` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, info in arm_summaries.items():
            m = info[split_key]
            md_lines.append(
                f"| `{arm}` | {_f(m['bz_pkt_ipsae'])} | {_f(m['px_pkt_ipsae'])} | {_f(m['of3_pkt_ipsae'])} | {_f(m['ch_pkt_ipsae'])} | {_f(m['m4_pkt'])} "
                f"| {_f(m['bcov35_sh_bz'])} | {_f(m['bcov35_ref35_bz'])} | {_f(m['dist_bz'], '.2f')} | {_f(m['succ_bz'], '.2f')} "
                f"| {_f(m['vina'], '+.2f')} | {_f(m['cnn'])} | {_f(m['pb75'], '.2f')} | {_f(m['strain'], '.1f')} "
                f"| {_f(m['qed'], '.2f')} | {_f(m['sa'], '.2f')} | {_f(m['ref_sim'], '.2f')} | {_f(m['div'], '.2f')} |"
            )
        md_lines.append("")
    out_md = args.audit_dir / "baselines_5oracle_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {out_md}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage", "summarize"], required=True)
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--inputs", nargs="+", default=[])
    ap.add_argument("--bz-seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-gnina", action="store_true")
    ap.add_argument("--gnina-chunk-size", type=int, default=4)
    ap.add_argument("--code-dir", type=Path, default=CODE_DIR)
    ap.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--scoring-dir", type=Path, default=DEFAULT_SCORING)
    ap.add_argument("--fix-dirs", type=str, default=DEFAULT_FIX_DIRS)
    args = ap.parse_args()

    if args.mode == "stage":
        stage_audit(args)
    else:
        summarize_audit(args)


if __name__ == "__main__":
    main()
