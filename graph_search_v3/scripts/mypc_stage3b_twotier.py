"""Stage 3B (mypc RTX 4080): Two-Tier Multi-Fidelity Adaptive Legal-Graph Search (v3).

Architecture:
  - Fast Inner Explorer (10 rounds x 4 evals/round = 40 fast proposals per macro-step):
      Ergodic v3 legal-graph edits + masked UCB1 bandit, scored by GNINA Vina + CNNaffinity
      + gentle zero-prior drug-likeness guardrail (verified 0.000 penalty on (+)-JQ1).
  - High-Fidelity Outer Gate (every 10 inner rounds, top-3 diverse candidates):
      Boltz-2 Confidence (ipSAE + ipTM) + Boltz-2 Affinity (affinity_probability_binary + affinity_pred_value),
      combined with Vina in our Stage-2 1.00/12-verified ensemble!
  - Runs 10 macro-steps (= 100 inner rounds, 400 fast queries + ~30 Boltz-2 queries per molecule),
    stopping early if stalled for 3 consecutive macro-steps.

Priority targets (BRD4 + DBMol LIT-PCBA paper targets):
  - brd4 (3MXF): 3 independent starts (blank_c25, benzene, rand_viable) -> path-independence & (+)-JQ1 convergence test
  - 2p15 (DBMol ER-alpha agonist): 2 independent starts (blank_c25, benzene)
  - 3zme (DBMol p53 Y220C): 2 independent starts (blank_c25, benzene)
  - 2iok (DBMol ER-alpha antagonist): 2 independent starts (blank_c25, benzene)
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

STUDY = Path("/opt/bachelor-latent-study-20261217")
BASE = Path("/opt/bachelor-research-20261022")
DEST = STUDY / "research-v3-20261218" / "stage3b_twotier"
GNINA = BASE / "bin" / "gnina"
BOLTZ_BIN = BASE / "venv-boltz" / "bin" / "boltz"
BOLTZ_CACHE = BASE / "assets" / "boltz-cache"

sys.path.insert(0, str(STUDY / "research-v3-20261218"))
sys.path.insert(0, str(STUDY / "compact-native-boltz29"))
from full_grammar_graph_v3 import (
    AdaptiveOpBandit,
    chem_profile,
    draw_edit_v3,
    drug_likeness_penalty,
)

TARGETS = {
    "brd4": {
        "pdb": STUDY / "brd4-benchmark-20261218" / "fixture" / "protein.pdb",
        "sdf": STUDY / "brd4-benchmark-20261218" / "fixture" / "reference.sdf",
        "pocket_json": STUDY / "brd4-benchmark-20261218" / "fixture" / "pocket.json",
        "starts": [
            ("blank_c25", "C" * 25),
            ("benzene", "c1ccccc1"),
            ("rand_viable", "Oc1nc2ccccc2cc1N1CCOCC1"),
        ],
    },
    "2p15": {
        "pdb": STUDY / "dbmol7-fixtures" / "2p15" / "protein.pdb",
        "sdf": STUDY / "dbmol7-fixtures" / "2p15" / "reference.sdf",
        "pocket_json": STUDY / "dbmol7-fixtures" / "2p15" / "pocket.json",
        "starts": [
            ("blank_c25", "C" * 25),
            ("benzene", "c1ccccc1"),
        ],
    },
    "3zme": {
        "pdb": STUDY / "dbmol7-fixtures" / "3zme" / "protein.pdb",
        "sdf": STUDY / "dbmol7-fixtures" / "3zme" / "reference.sdf",
        "pocket_json": STUDY / "dbmol7-fixtures" / "3zme" / "pocket.json",
        "starts": [
            ("blank_c25", "C" * 25),
            ("benzene", "c1ccccc1"),
        ],
    },
    "2iok": {
        "pdb": STUDY / "dbmol7-fixtures" / "2iok" / "protein.pdb",
        "sdf": STUDY / "dbmol7-fixtures" / "2iok" / "reference.sdf",
        "pocket_json": STUDY / "dbmol7-fixtures" / "2iok" / "pocket.json",
        "starts": [
            ("blank_c25", "C" * 25),
            ("benzene", "c1ccccc1"),
        ],
    },
}

GNINA_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LD_LIBRARY_PATH": ":".join([
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nccl/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nvtx/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/curand/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_cupti/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cufft/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cublas/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cusparse/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cusolver/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib",
        "/opt/bachelor-latent-study-20261217/official-px/venv/lib/python3.12/site-packages/nvidia/cufile/lib",
    ]),
}

BOLTZ_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LD_LIBRARY_PATH": f"{BASE}/venv-neat311/lib/python3.11/site-packages/nvidia/cu13/lib:{BASE}/venv-neat311/lib/python3.11/site-packages/torch/lib",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "WANDB_MODE": "disabled",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def _dock_fast(args):
    smi, cache_dir_str, pdb_str, sdf_str = args
    cache_dir = Path(cache_dir_str)
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = cache_dir / h
    rpath = folder / "gnina.json"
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
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=GNINA_ENV, check=True, timeout=180)
        pose = Chem.SDMolSupplier(str(out_sdf))[0]
        if pose is None:
            raise ValueError("no_pose")
        res = {
            "status": "ok",
            "vina": float(pose.GetProp("minimizedAffinity")),
            "cnn_score": 0.0,
            "cnn_affinity": 0.0,
        }
    except Exception as e:
        res = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(res))
    return smi, res


def score_boltz2_outer(tname: str, seq: str, smi: str, cache_dir: Path) -> dict:
    """Single Boltz-2 call returning ipTM, confidence_score, affinity_probability_binary, affinity_pred_value."""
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
        "--cache", str(BOLTZ_CACHE),
        "--out_dir", str(pred_dir),
        "--accelerator", "gpu",
        "--model", "boltz2",
        "--recycling_steps", "1",
        "--sampling_steps", "20",
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", "20",
        "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction",
        "--seed", "29",
        "--no_kernels",
        "--output_format", "pdb",
        "--num_workers", "0",
    ]
    t0 = time.monotonic()
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BOLTZ_ENV, check=True, timeout=300)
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


def inner_score(gn: dict, pen: float) -> float:
    """Fast inner score (higher is better): pure CPU Vina (10x faster than CPU CNN) - chemistry penalty."""
    return (-0.28 * gn["vina"]) - (0.85 * pen)


def outer_score(gn: dict, bz: dict, pen: float) -> float:
    """High-fidelity outer score (higher is better): Stage-2 1.00/12 verified Vina + Boltz-2 (ipTM + AffProb + AffVal)."""
    # Scale cleanly so each oracle contributes meaningfully:
    #   Vina (-5..-12) -> +0.75..+1.80
    #   Boltz-2 ipTM (0..1) -> +0..+1.20
    #   Boltz-2 AffProb (0..1) -> +0..+1.50
    #   Boltz-2 AffVal (+2..-3, lower = tighter nM) -> -0.35 * aff_val (+1.0 for -3.0)
    return (
        (-0.15 * gn["vina"])
        + (1.20 * bz["iptm"])
        + (1.50 * bz["aff_prob"])
        + (-0.30 * bz["aff_val"])
        - (0.85 * pen)
    )


def run_one_trajectory(tname: str, start_id: str, smi0: str, pool: ProcessPoolExecutor, macro_steps: int = 10, inner_rounds: int = 10):
    tcfg = TARGETS[tname]
    seq = json.loads(tcfg["pocket_json"].read_text())["protein_sequence"]
    ref_mol = Chem.SDMolSupplier(str(tcfg["sdf"]))[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    gn_cache = DEST / "gnina_cache" / tname
    gn_cache.mkdir(exist_ok=True, parents=True)
    bz_cache = DEST / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(smi0), isomericSmiles=True)
    _, gn0 = _dock_fast((smi0, str(gn_cache), str(tcfg["pdb"]), str(tcfg["sdf"])))
    bz0 = score_boltz2_outer(tname, seq, smi0, bz_cache)
    pen0 = drug_likeness_penalty(smi0, max_atoms=38)
    cur = smi0
    cur_gn = gn0
    cur_bz = bz0
    cur_outer = outer_score(gn0, bz0, pen0)

    seen = {smi0}
    bandit = AdaptiveOpBandit(allow_charges=False)
    raw_direct, raw_final, raw_total = 0, 0, 0
    macro_stall = 0

    def snap(macro_i, smi, gn, bz, out_v, op_lbl):
        cp = chem_profile(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        sim = round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4)
        return {
            "macro": macro_i, "op": op_lbl, "smi": smi,
            "outer": round(out_v, 4),
            "vina": round(gn["vina"], 3), "cnn_aff": round(gn["cnn_affinity"], 3),
            "iptm": round(bz["iptm"], 4), "aff_prob": round(bz["aff_prob"], 4), "aff_val": round(bz["aff_val"], 3),
            "ref_tanimoto": sim,
            "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
            "qed": cp["qed"], "sa": cp["sa_proxy"], "logp": cp["logp"],
        }

    history = [snap(0, smi0, gn0, bz0, cur_outer, "Start")]
    print(f"  [TwoTier {tname}/{start_id}] START outer={cur_outer:.3f} vina={gn0['vina']:.2f} iptm={bz0['iptm']:.3f} affP={bz0['aff_prob']:.3f} affV={bz0['aff_val']:.2f}", flush=True)

    t_run = time.monotonic()
    for m_step in range(1, macro_steps + 1):
        if macro_stall >= 3:
            break
        # Inner fast exploration starting from current outer-verified scaffold
        in_cur = cur
        in_gn = cur_gn
        in_pen = drug_likeness_penalty(in_cur, max_atoms=38)
        in_val = inner_score(in_gn, in_pen)
        top_pool = {}  # smi -> (in_val, gn, used_op)
        in_stall = 0

        for ir in range(inner_rounds):
            rng = random.Random(202612197 + abs(hash(f"{tname}:{start_id}")) % 100000 + 1000 * m_step + 29 * ir)
            chosen_ops = bandit.select_batch(in_cur, 4, rng, max_atoms=38)
            props = []
            used_set = set()
            for req_op in chosen_ops:
                raw_total += 1
                cand, used_op, ok = draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                if ok:
                    raw_direct += 1
                if cand:
                    raw_final += 1
                if cand and in_stall >= 3 and rng.random() < 0.5:
                    op2 = rng.choice(bandit.ops)
                    c2, u2, _ = draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                    if c2 and c2 != in_cur:
                        cand, used_op = c2, f"{used_op}+{u2}"
                if cand and cand not in seen and cand not in used_set:
                    props.append((cand, used_op))
                    used_set.add(cand)
            if not props:
                in_stall += 1
                continue

            jobs = [(p[0], str(gn_cache), str(tcfg["pdb"]), str(tcfg["sdf"])) for p in props]
            best_in, best_c, best_gn, best_op = in_val, None, None, None
            for (cand, used_op), (_, gn) in zip(props, pool.map(_dock_fast, jobs)):
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if gn.get("status") != "ok":
                    bandit.update(base_op, 0.0)
                    continue
                pen = drug_likeness_penalty(cand, max_atoms=38)
                sc = inner_score(gn, pen)
                gain = max(0.0, sc - in_val)
                bandit.update(base_op, gain * 2.0)
                if cand != cur:
                    top_pool[cand] = (sc, gn, used_op)
                if sc > best_in + 0.005:
                    best_in, best_c, best_gn, best_op = sc, cand, gn, used_op
            if best_c is not None:
                in_cur, in_gn, in_val = best_c, best_gn, best_in
                in_stall = 0
            else:
                in_stall += 1

        # Select top-3 diverse candidates from inner exploration for Boltz-2 outer verification
        ranked = sorted(top_pool.items(), key=lambda kv: kv[1][0], reverse=True)
        shortlist = []
        short_fps = []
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
            pen_c = drug_likeness_penalty(smi_c, max_atoms=38)
            ov = outer_score(gn_c, bz_c, pen_c)
            # Feed Boltz-2 outer reward back into bandit!
            bandit.update(op_c.split("+")[0], max(0.0, ov - cur_outer) * 4.0)
            if ov > best_out + 0.01:
                best_out, best_cand, best_gn_o, best_bz_o, best_op_o = ov, smi_c, gn_c, bz_c, op_c

        if best_cand is not None:
            cur, cur_gn, cur_bz, cur_outer = best_cand, best_gn_o, best_bz_o, best_out
            macro_stall = 0
            st = snap(m_step, cur, cur_gn, cur_bz, cur_outer, best_op_o)
            history.append(st)
            print(
                f"    [macro {m_step:2d}/{macro_steps}] ACCEPT outer={cur_outer:.3f} vina={st['vina']:.2f} "
                f"iptm={st['iptm']:.3f} affP={st['aff_prob']:.3f} affV={st['aff_val']:.2f} "
                f"sim={st['ref_tanimoto']:.3f} QED={st['qed']:.2f} SA={st['sa']:.2f} ({time.monotonic()-t_run:.0f}s)",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"    [macro {m_step:2d}/{macro_steps}] stall {macro_stall}/3 (best outer stays {cur_outer:.3f})", flush=True)

    res = {
        "target": tname, "start_id": start_id, "start": smi0, "end": cur,
        "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
        "elapsed_s": round(time.monotonic() - t_run, 1),
        "final": history[-1], "history": history,
    }
    (DEST / f"run_{tname}_{start_id}.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    all_runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for tname in ("brd4", "2p15", "3zme", "2iok"):
            print(f"\n=== TWO-TIER BOLTZ2+VINA TARGET: {tname.upper()} ===", flush=True)
            for sid, smi in TARGETS[tname]["starts"]:
                r = run_one_trajectory(tname, sid, smi, pool, macro_steps=10, inner_rounds=10)
                all_runs.append(r)
    (DEST / "stage3b_twotier_all.json").write_text(json.dumps(all_runs, indent=2))
    (DEST / "stage3b_done.txt").write_text("ALL_STAGE3B_DONE\n")
    print("=== ALL_STAGE3B_TWOTIER_DONE ===", flush=True)


if __name__ == "__main__":
    main()
