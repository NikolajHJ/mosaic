"""Stage 3B-HPC (DTU HPC GPU): Two-Tier Multi-Fidelity Adaptive Legal-Graph Search (v3)
on the remaining 4 DBMol paper targets (2V3D, 3A2I, 4ZZN, 5L2M) + BRD4 log-product & charged ablations.

Fast inner explorer: 10 rounds x 4 fast CPU Vina (--cnn_scoring none) evals per macro-step.
High-fidelity outer gate: Boltz-2 Confidence (ipTM) + Boltz-2 Affinity (aff_prob + aff_val) on top-3 diverse candidates.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
DEST = WORK / "stage3b_dbmol_rest"
GNINA = SCORING / "dock_binary.sh"
BOLTZ_BIN = SCORING / "envs" / "boltz" / "bin" / "boltz"
BOLTZ_CACHE = SCORING / "cache" / "boltz"

sys.path.insert(0, str(WORK))
from full_grammar_graph_v3 import (
    AdaptiveOpBandit,
    chem_profile,
    draw_edit_v3,
    drug_likeness_penalty,
)

# Runs: (run_label, target_name, start_id, start_smi, mode, allow_charges)
JOBS = [
    # Remaining 4 DBMol LIT-PCBA paper targets (exact matches to DBMol arXiv:2607.19237)
    ("2v3d_c25", "2v3d", "blank_c25", "C" * 25, "linear", False),
    ("2v3d_benz", "2v3d", "benzene", "c1ccccc1", "linear", False),
    ("3a2i_c25", "3a2i", "blank_c25", "C" * 25, "linear", False),
    ("3a2i_benz", "3a2i", "benzene", "c1ccccc1", "linear", False),
    ("4zzn_c25", "4zzn", "blank_c25", "C" * 25, "linear", False),
    ("4zzn_benz", "4zzn", "benzene", "c1ccccc1", "linear", False),
    ("5l2m_c25", "5l2m", "blank_c25", "C" * 25, "linear", False),
    ("5l2m_benz", "5l2m", "benzene", "c1ccccc1", "linear", False),
    # BRD4 ablations: log-product vs linear, and charged vs neutral on Two-Tier Boltz-2 + Vina!
    ("brd4_logprod_c25", "brd4", "blank_c25", "C" * 25, "logprod", False),
    ("brd4_logprod_benz", "brd4", "benzene", "c1ccccc1", "logprod", False),
    ("brd4_charged_c25", "brd4", "blank_c25", "C" * 25, "linear", True),
    ("brd4_charged_benz", "brd4", "benzene", "c1ccccc1", "linear", True),
]


def _dock_fast(args):
    smi, cache_dir_str, pdb_str, sdf_str = args
    cache_dir = Path(cache_dir_str)
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = cache_dir / h
    rpath = folder / "vina_fast.json"
    if rpath.exists():
        return smi, json.loads(rpath.read_text())
    folder.mkdir(exist_ok=True, parents=True)
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise ValueError("invalid")
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 35471
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mh, params) != 0:
                raise ValueError("conformer_failed")
        if AllChem.UFFHasAllMoleculeParams(mh):
            AllChem.UFFOptimizeMolecule(mh, maxIters=200)
        in_sdf = folder / "in.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mh)
        out_sdf = folder / "out.sdf"
        cmd = [
            str(GNINA), "-r", pdb_str, "-l", str(in_sdf),
            "--autobox_ligand", sdf_str, "--autobox_add", "4",
            "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
            "--seed", "6121703", "--cpu", "2", "--exhaustiveness", "4", "--num_modes", "1",
            "-o", str(out_sdf),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
        pose = Chem.SDMolSupplier(str(out_sdf))[0]
        if pose is None:
            raise ValueError("no_pose")
        res = {"status": "ok", "vina": float(pose.GetProp("minimizedAffinity"))}
    except Exception as e:
        res = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(res))
    return smi, res


def score_boltz2_outer(tname: str, seq: str, smi: str, cache_dir: Path) -> dict:
    h = hashlib.sha256(f"{tname}:{smi}".encode()).hexdigest()[:20]
    case_dir = cache_dir / f"{tname}_{h}"
    case_dir.mkdir(exist_ok=True, parents=True)
    rpath = case_dir / "boltz_outer.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    ypath = case_dir / f"{tname}_{h}.yaml"
    ypath.write_text(
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {seq}\n"
        "      msa: empty\n"
        "  - ligand:\n"
        "      id: B\n"
        f"      smiles: '{smi}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )
    pred_dir = case_dir / "pred"
    cmd = [
        str(BOLTZ_BIN), "predict", str(ypath),
        "--cache", str(BOLTZ_CACHE), "--out_dir", str(pred_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "1", "--sampling_steps", "20", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "20", "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction", "--seed", "29", "--no_kernels",
        "--output_format", "pdb", "--num_workers", "0",
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)
        aff_f = list(pred_dir.rglob("affinity_*.json"))
        cnf_f = list(pred_dir.rglob("confidence_*.json"))
        ad = json.loads(aff_f[0].read_text()) if aff_f else {}
        cd = json.loads(cnf_f[0].read_text()) if cnf_f else {}
        out = {
            "status": "ok",
            "sec": round(time.monotonic() - t0, 1),
            "iptm": float(cd["iptm"]),
            "ptm": float(cd["ptm"]),
            "confidence_score": float(cd["confidence_score"]),
            "aff_prob": float(ad["affinity_probability_binary"]),
            "aff_val": float(ad["affinity_pred_value"]),
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def outer_score(gn: dict, bz: dict, pen: float, mode: str) -> float:
    if mode == "logprod":
        s_v = max(0.10, -gn["vina"] - 3.5)
        s_tm = max(0.05, bz["iptm"])
        s_ap = max(0.02, bz["aff_prob"])
        s_av = max(0.10, 3.0 - bz["aff_val"])  # aff_val in [+2..-3] -> [1..6]
        return (0.30 * math.log(s_v) + 0.25 * math.log(s_tm) + 0.30 * math.log(s_ap) + 0.15 * math.log(s_av)) * 2.5 - 0.85 * pen
    return (-0.15 * gn["vina"]) + (1.20 * bz["iptm"]) + (1.50 * bz["aff_prob"]) + (-0.30 * bz["aff_val"]) - (0.85 * pen)


def run_job(label: str, tname: str, start_id: str, smi0: str, mode: str, allow_charges: bool, pool: ProcessPoolExecutor, macro_steps: int = 10, inner_rounds: int = 10):
    out_file = DEST / f"run_{label}.json"
    if out_file.exists():
        print(f"  [SKIP DONE] {label}", flush=True)
        return json.loads(out_file.read_text())

    tdir = FIX / tname
    pdb_str, sdf_str = str(tdir / "protein.pdb"), str(tdir / "reference.sdf")
    seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
    ref_mol = Chem.SDMolSupplier(sdf_str)[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    gn_cache = DEST / "gnina_cache" / tname
    gn_cache.mkdir(exist_ok=True, parents=True)
    bz_cache = DEST / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(smi0), isomericSmiles=True)
    _, gn0 = _dock_fast((smi0, str(gn_cache), pdb_str, sdf_str))
    bz0 = score_boltz2_outer(tname, seq, smi0, bz_cache)
    pen0 = drug_likeness_penalty(smi0, max_atoms=38)
    cur, cur_gn, cur_bz = smi0, gn0, bz0
    cur_outer = outer_score(gn0, bz0, pen0, mode)

    seen = {smi0}
    bandit = AdaptiveOpBandit(allow_charges=allow_charges)
    raw_direct, raw_final, raw_total = 0, 0, 0
    macro_stall = 0

    def snap(macro_i, smi, gn, bz, out_v, op_lbl):
        cp = chem_profile(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        return {
            "macro": macro_i, "op": op_lbl, "smi": smi, "outer": round(out_v, 4),
            "vina": round(gn["vina"], 3), "iptm": round(bz["iptm"], 4),
            "aff_prob": round(bz["aff_prob"], 4), "aff_val": round(bz["aff_val"], 3),
            "ref_tanimoto": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
            "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
            "qed": cp["qed"], "sa": cp["sa_proxy"], "logp": cp["logp"], "net_chg": cp["net_charge"],
        }

    history = [snap(0, smi0, gn0, bz0, cur_outer, "Start")]
    print(f"\n=== [{label}] ({tname}, mode={mode}, chg={allow_charges}) START outer={cur_outer:.3f} vina={gn0['vina']:.2f} iptm={bz0['iptm']:.3f} affP={bz0['aff_prob']:.3f} ===", flush=True)

    t_run = time.monotonic()
    for m_step in range(1, macro_steps + 1):
        if macro_stall >= 3:
            break
        in_cur, in_gn = cur, cur_gn
        in_val = (-0.28 * in_gn["vina"]) - (0.85 * drug_likeness_penalty(in_cur, max_atoms=38))
        top_pool = {}
        in_stall = 0

        for ir in range(inner_rounds):
            rng = random.Random(202612201 + abs(hash(label)) % 100000 + 1000 * m_step + 29 * ir)
            chosen_ops = bandit.select_batch(in_cur, 4, rng, max_atoms=38)
            props, used_set = [], set()
            for req_op in chosen_ops:
                raw_total += 1
                cand, used_op, ok = draw_edit_v3(in_cur, req_op, rng, allow_charges=allow_charges, max_atoms=38)
                if ok:
                    raw_direct += 1
                if cand:
                    raw_final += 1
                if cand and in_stall >= 3 and rng.random() < 0.5:
                    op2 = rng.choice(bandit.ops)
                    c2, u2, _ = draw_edit_v3(cand, op2, rng, allow_charges=allow_charges, max_atoms=38)
                    if c2 and c2 != in_cur:
                        cand, used_op = c2, f"{used_op}+{u2}"
                if cand and cand not in seen and cand not in used_set:
                    props.append((cand, used_op))
                    used_set.add(cand)
            if not props:
                in_stall += 1
                continue
            jobs = [(p[0], str(gn_cache), pdb_str, sdf_str) for p in props]
            best_in, best_c, best_gn = in_val, None, None
            for (cand, used_op), (_, gn) in zip(props, pool.map(_dock_fast, jobs)):
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if gn.get("status") != "ok":
                    bandit.update(base_op, 0.0)
                    continue
                sc = (-0.28 * gn["vina"]) - (0.85 * drug_likeness_penalty(cand, max_atoms=38))
                bandit.update(base_op, max(0.0, sc - in_val) * 2.0)
                if cand != cur:
                    top_pool[cand] = (sc, gn, used_op)
                if sc > best_in + 0.005:
                    best_in, best_c, best_gn = sc, cand, gn
            if best_c is not None:
                in_cur, in_gn, in_val, in_stall = best_c, best_gn, best_in, 0
            else:
                in_stall += 1

        ranked = sorted(top_pool.items(), key=lambda kv: kv[1][0], reverse=True)
        shortlist, short_fps = [], []
        for smi_c, meta_c in ranked:
            fp_c = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_c, f) < 0.85 for f in short_fps):
                shortlist.append((smi_c, meta_c[1], meta_c[2]))
                short_fps.append(fp_c)
            if len(shortlist) >= 3:
                break

        best_out, best_cand, best_gn_o, best_bz_o, best_op_o = cur_outer, None, None, None, None
        for smi_c, gn_c, op_c in shortlist:
            bz_c = score_boltz2_outer(tname, seq, smi_c, bz_cache)
            if bz_c.get("status") != "ok":
                continue
            ov = outer_score(gn_c, bz_c, drug_likeness_penalty(smi_c, max_atoms=38), mode)
            bandit.update(op_c.split("+")[0], max(0.0, ov - cur_outer) * 4.0)
            if ov > best_out + 0.01:
                best_out, best_cand, best_gn_o, best_bz_o, best_op_o = ov, smi_c, gn_c, bz_c, op_c

        if best_cand is not None:
            cur, cur_gn, cur_bz, cur_outer, macro_stall = best_cand, best_gn_o, best_bz_o, best_out, 0
            st = snap(m_step, cur, cur_gn, cur_bz, cur_outer, best_op_o)
            history.append(st)
            print(
                f"  [{label} m{m_step:2d}] ACCEPT outer={cur_outer:.3f} vina={st['vina']:.2f} "
                f"iptm={st['iptm']:.3f} affP={st['aff_prob']:.3f} affV={st['aff_val']:.2f} "
                f"sim={st['ref_tanimoto']:.3f} QED={st['qed']:.2f} chg={st['net_chg']} ({time.monotonic()-t_run:.0f}s)",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/3", flush=True)

    res = {
        "label": label, "target": tname, "start_id": start_id, "mode": mode, "allow_charges": allow_charges,
        "start": smi0, "end": cur, "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
        "elapsed_s": round(time.monotonic() - t_run, 1), "final": history[-1], "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2))
    return res


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    all_runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job in JOBS:
            all_runs.append(run_job(*job, pool))
    (DEST / "stage3b_dbmol_rest_all.json").write_text(json.dumps(all_runs, indent=2))
    (DEST / "done.txt").write_text("ALL_STAGE3B_DBMOL_REST_DONE\n")
    print("=== ALL_STAGE3B_DBMOL_REST_DONE ===", flush=True)


if __name__ == "__main__":
    main()
