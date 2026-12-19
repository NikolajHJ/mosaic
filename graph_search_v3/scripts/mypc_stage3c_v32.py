"""Stage 3C-MYPC (v3.2): Evidence-Backed Multi-Fidelity Two-Tier Legal-Graph Search on RTX 4080.

Directly implements the 3 upgrades validated by our 11-target oracle audit and BRD4 3-start audit:
  1. Adds GNINA CNNscore (+1.50 * cnn_score) to the outer gate alongside Vina + Boltz-2
     (ipTM, AffProb, AffVal) -- proven to cut DBMol 7-target cognate rank from 3.29 to 1.86/12.
  2. Uses official RDKit Ertl sascorer (penalizing SA > 3.6) + QED floor (> 0.50) to keep
     generated molecules genuinely synthesizable without hurting potency.
  3. Removes the 10-step cap (max_macro=20, patience=4) and maintains a diverse top-2 beam
     (Tanimoto < 0.70) so search escapes single-scaffold local traps.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, RDConfig

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

ROOT = Path("/opt/bachelor-latent-study-20261217")
WORK = ROOT / "research-v3-20261218"
DEST = WORK / "stage3c_v32"
GNINA = "/opt/bachelor-research-20261022/bin/gnina"
BOLTZ_BIN = "/opt/bachelor-research-20261022/venv-boltz/bin/boltz"
BOLTZ_CACHE = "/opt/bachelor-research-20261022/assets/boltz-cache"
BASE = "/opt/bachelor-research-20261022"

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

sys.path.insert(0, str(WORK))
from full_grammar_graph_v3 import (
    AdaptiveOpBandit,
    chem_profile,
    draw_edit_v3,
    drug_likeness_penalty,
)

TARGETS = {
    "brd4": {
        "pdb": str(ROOT / "brd4-benchmark-20261218/fixture/protein.pdb"),
        "sdf": str(ROOT / "brd4-benchmark-20261218/fixture/reference.sdf"),
        "seq": "NPPPPETSNPNKPKRQTNQLQYLLRVVLKTLWKHQFAWPFQQPVDAVKLNLPDYYKIIKTPMDMGTIKKRLENNYYWNAQECIQDFNTMFTNCYIYNKPGDDIVLMAEALEKLFLQKINELPTEETE",
    },
    "2p15": {
        "pdb": str(ROOT / "dbmol7-fixtures/2p15/protein.pdb"),
        "sdf": str(ROOT / "dbmol7-fixtures/2p15/reference.sdf"),
        "pocket_json": str(ROOT / "dbmol7-fixtures/2p15/pocket.json"),
    },
    "3zme": {
        "pdb": str(ROOT / "dbmol7-fixtures/3zme/protein.pdb"),
        "sdf": str(ROOT / "dbmol7-fixtures/3zme/reference.sdf"),
        "pocket_json": str(ROOT / "dbmol7-fixtures/3zme/pocket.json"),
    },
    "2iok": {
        "pdb": str(ROOT / "dbmol7-fixtures/2iok/protein.pdb"),
        "sdf": str(ROOT / "dbmol7-fixtures/2iok/reference.sdf"),
        "pocket_json": str(ROOT / "dbmol7-fixtures/2iok/pocket.json"),
    },
}

RAND_VIABLE = "Cc1ccc(C(=O)Nc2cccc(F)c2)cc1"

JOBS = [
    # BRD4 v3.2 full convergence & objective/charge ablation suite
    ("v32_brd4_c25", "brd4", "blank_c25", "C" * 25, "linear", False),
    ("v32_brd4_benz", "brd4", "benzene", "c1ccccc1", "linear", False),
    ("v32_brd4_rand", "brd4", "rand_viable", RAND_VIABLE, "linear", False),
    ("v32_brd4_logprod_c25", "brd4", "blank_c25", "C" * 25, "logprod", False),
    ("v32_brd4_logprod_benz", "brd4", "benzene", "c1ccccc1", "logprod", False),
    ("v32_brd4_charged_c25", "brd4", "blank_c25", "C" * 25, "linear", True),
    ("v32_brd4_charged_benz", "brd4", "benzene", "c1ccccc1", "linear", True),
    # DBMol targets on v3.2 (head-to-head vs v3.1 on mypc's 3 DBMol targets)
    ("v32_2p15_c25", "2p15", "blank_c25", "C" * 25, "linear", False),
    ("v32_2p15_benz", "2p15", "benzene", "c1ccccc1", "linear", False),
    ("v32_3zme_c25", "3zme", "blank_c25", "C" * 25, "linear", False),
    ("v32_3zme_benz", "3zme", "benzene", "c1ccccc1", "linear", False),
    ("v32_2iok_c25", "2iok", "blank_c25", "C" * 25, "linear", False),
    ("v32_2iok_benz", "2iok", "benzene", "c1ccccc1", "linear", False),
]


def get_seq(tname: str) -> str:
    cfg = TARGETS[tname]
    if "seq" in cfg:
        return cfg["seq"]
    return json.loads(Path(cfg["pocket_json"]).read_text())["protein_sequence"]


def ertl_penalty(smi: str, max_atoms: int = 38) -> tuple[float, float]:
    base_pen = drug_likeness_penalty(smi, max_atoms=max_atoms)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return base_pen + 5.0, 10.0
    sa = float(sascorer.calculateScore(m))
    sa_pen = max(0.0, sa - 3.6) * 0.65
    qed = float(QED.qed(m))
    qed_pen = max(0.0, 0.50 - qed) * 1.2
    return base_pen + sa_pen + qed_pen, round(sa, 3)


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
            GNINA, "-r", pdb_str, "-l", str(in_sdf),
            "--autobox_ligand", sdf_str, "--autobox_add", "4",
            "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
            "--seed", "6121703", "--cpu", "2", "--exhaustiveness", "4", "--num_modes", "1",
            "-o", str(out_sdf),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=GNINA_ENV, check=True, timeout=180)
        pose = Chem.SDMolSupplier(str(out_sdf))[0]
        if pose is None:
            raise ValueError("no_pose")
        res = {"status": "ok", "vina": float(pose.GetProp("minimizedAffinity"))}
    except Exception as e:
        res = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(res))
    return smi, res


def rescore_cnn_outer(smi: str, cache_dir: Path, pdb_str: str, sdf_str: str) -> dict:
    """Fast GPU CNN rescoring on RTX 4080 (~1s per shortlisted candidate)."""
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = cache_dir / h
    rpath = folder / "cnn_outer.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    pose_sdf = folder / "out.sdf"
    if not pose_sdf.exists():
        _, gn = _dock_fast((smi, str(cache_dir), pdb_str, sdf_str))
        if gn.get("status") != "ok":
            return {"status": "failed", "cnn_score": 0.0, "cnn_affinity": 0.0}
    try:
        out_cnn = folder / "out_cnn.sdf"
        cmd = [
            GNINA, "-r", pdb_str, "-l", str(pose_sdf),
            "--score_only", "--cnn_scoring", "rescore",
            "-o", str(out_cnn),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=GNINA_ENV, check=True, timeout=120)
        cnn_sc, cnn_aff = 0.0, 0.0
        for line in proc.stdout.splitlines():
            if "CNNscore:" in line:
                cnn_sc = float(line.split("CNNscore:")[1].strip().split()[0])
            elif "CNNaffinity:" in line:
                cnn_aff = float(line.split("CNNaffinity:")[1].strip().split()[0])
        res = {"status": "ok", "cnn_score": round(cnn_sc, 4), "cnn_affinity": round(cnn_aff, 4)}
    except Exception as e:
        res = {"status": "failed", "reason": str(e), "cnn_score": 0.0, "cnn_affinity": 0.0}
    rpath.write_text(json.dumps(res))
    return res


def score_boltz2_outer(tname: str, seq: str, smi: str, cache_dir: Path) -> dict:
    h = hashlib.sha256(f"{tname}:{smi}".encode()).hexdigest()[:20]
    case_dir = cache_dir / f"{tname}_{h}"
    case_dir.mkdir(exist_ok=True, parents=True)
    rpath = case_dir / "boltz_outer.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    # Also reuse v3.1 Boltz-2 cache if exact match exists!
    v31_path = WORK / "stage3b_twotier" / "boltz_cache" / f"{tname}_{h}" / "boltz_outer.json"
    if v31_path.exists():
        data = json.loads(v31_path.read_text())
        if data.get("status") == "ok":
            rpath.write_text(json.dumps(data, indent=2))
            return data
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
        BOLTZ_BIN, "predict", str(ypath),
        "--cache", BOLTZ_CACHE, "--out_dir", str(pred_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", "1", "--sampling_steps", "20", "--diffusion_samples", "1",
        "--sampling_steps_affinity", "20", "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction", "--seed", "29", "--no_kernels",
        "--output_format", "pdb", "--num_workers", "0",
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
        # Clean bulky Boltz-2 processed/msa npz intermediates to preserve WSL disk space (keep PDB + JSONs!)
        for junk in pred_dir.rglob("*.npz"):
            try:
                junk.unlink()
            except Exception:
                pass
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def outer_score_v32(gn: dict, cnn: dict, bz: dict, pen: float, mode: str) -> float:
    cnn_s = float(cnn.get("cnn_score", 0.0))
    if mode == "logprod":
        s_v = max(0.10, -gn["vina"] - 3.5)
        s_c = max(0.05, cnn_s)
        s_tm = max(0.05, bz["iptm"])
        s_ap = max(0.02, bz["aff_prob"])
        s_av = max(0.10, 3.0 - bz["aff_val"])
        return (
            0.22 * math.log(s_v)
            + 0.22 * math.log(s_c)
            + 0.20 * math.log(s_tm)
            + 0.24 * math.log(s_ap)
            + 0.12 * math.log(s_av)
        ) * 3.0 - 0.85 * pen
    return (
        (-0.15 * gn["vina"])
        + (1.50 * cnn_s)
        + (1.20 * bz["iptm"])
        + (1.50 * bz["aff_prob"])
        + (-0.30 * bz["aff_val"])
        - (0.85 * pen)
    )


def run_job(label, tname, start_id, smi0, mode, allow_charges, pool, macro_steps=20, inner_rounds=10):
    out_file = DEST / f"run_{label}.json"
    if out_file.exists():
        print(f"  [SKIP DONE] {label}", flush=True)
        return json.loads(out_file.read_text())

    cfg = TARGETS[tname]
    pdb_str, sdf_str = cfg["pdb"], cfg["sdf"]
    seq = get_seq(tname)
    ref_mol = Chem.SDMolSupplier(sdf_str)[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    gn_cache = DEST / "gnina_cache" / tname
    gn_cache.mkdir(exist_ok=True, parents=True)
    bz_cache = DEST / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(smi0), isomericSmiles=True)
    _, gn0 = _dock_fast((smi0, str(gn_cache), pdb_str, sdf_str))
    cnn0 = rescore_cnn_outer(smi0, gn_cache, pdb_str, sdf_str)
    bz0 = score_boltz2_outer(tname, seq, smi0, bz_cache)
    pen0, sa0 = ertl_penalty(smi0, max_atoms=38)
    out0 = outer_score_v32(gn0, cnn0, bz0, pen0, mode)

    beam = [(out0, smi0, gn0, cnn0, bz0)]
    seen = {smi0}
    bandit = AdaptiveOpBandit(allow_charges=allow_charges)
    raw_direct, raw_final, raw_total = 0, 0, 0
    macro_stall = 0

    def snap(macro_i, smi, gn, cnn, bz, out_v, op_lbl):
        cp = chem_profile(smi)
        _, ertl_sa = ertl_penalty(smi, max_atoms=38)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        return {
            "macro": macro_i, "op": op_lbl, "smi": smi, "outer": round(out_v, 4),
            "vina": round(gn["vina"], 3), "cnn_score": round(cnn.get("cnn_score", 0.0), 4),
            "cnn_aff": round(cnn.get("cnn_affinity", 0.0), 3),
            "iptm": round(bz["iptm"], 4), "aff_prob": round(bz["aff_prob"], 4),
            "aff_val": round(bz["aff_val"], 3),
            "ref_tanimoto": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
            "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
            "qed": cp["qed"], "ertl_sa": ertl_sa, "logp": cp["logp"], "net_chg": cp["net_charge"],
        }

    history = [snap(0, smi0, gn0, cnn0, bz0, out0, "Start")]
    print(
        f"\n=== [{label}] ({tname}, v3.2 mode={mode}, chg={allow_charges}) START "
        f"outer={out0:.3f} vina={gn0['vina']:.2f} cnnS={cnn0['cnn_score']:.3f} "
        f"iptm={bz0['iptm']:.3f} affP={bz0['aff_prob']:.3f} SA={sa0:.2f} ===",
        flush=True,
    )

    t_run = time.monotonic()
    for m_step in range(1, macro_steps + 1):
        if macro_stall >= 4:
            break
        parent_idx = 0 if (len(beam) == 1 or macro_stall == 0) else (macro_stall % len(beam))
        _, in_cur, in_gn, _, _ = beam[parent_idx]
        p_in, _ = ertl_penalty(in_cur, max_atoms=38)
        in_val = (-0.28 * in_gn["vina"]) - (0.85 * p_in)
        top_pool = {}
        in_stall = 0

        for ir in range(inner_rounds):
            rng = random.Random(202612229 + abs(hash(label)) % 100000 + 1000 * m_step + 31 * ir)
            chosen_ops = bandit.select_batch(in_cur, 4, rng, max_atoms=38)
            props, used_set = [], set()
            for req_op in chosen_ops:
                raw_total += 1
                cand, used_op, ok = draw_edit_v3(in_cur, req_op, rng, allow_charges=allow_charges, max_atoms=38)
                if ok:
                    raw_direct += 1
                if cand:
                    raw_final += 1
                if cand and in_stall >= 2 and rng.random() < 0.55:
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
                p_c, _ = ertl_penalty(cand, max_atoms=38)
                sc = (-0.28 * gn["vina"]) - (0.85 * p_c)
                bandit.update(base_op, max(0.0, sc - in_val) * 2.0)
                if cand not in {b[1] for b in beam}:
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
            if all(DataStructs.TanimotoSimilarity(fp_c, f) < 0.82 for f in short_fps):
                shortlist.append((smi_c, meta_c[1], meta_c[2]))
                short_fps.append(fp_c)
            if len(shortlist) >= 3:
                break

        prev_best_out = beam[0][0]
        improved_top = False
        best_step_entry = None
        for smi_c, gn_c, op_c in shortlist:
            cnn_c = rescore_cnn_outer(smi_c, gn_cache, pdb_str, sdf_str)
            bz_c = score_boltz2_outer(tname, seq, smi_c, bz_cache)
            if bz_c.get("status") != "ok":
                continue
            p_c, _ = ertl_penalty(smi_c, max_atoms=38)
            ov = outer_score_v32(gn_c, cnn_c, bz_c, p_c, mode)
            bandit.update(op_c.split("+")[0], max(0.0, ov - prev_best_out) * 4.0)
            beam.append((ov, smi_c, gn_c, cnn_c, bz_c))
            if ov > prev_best_out + 0.01 and (best_step_entry is None or ov > best_step_entry[0]):
                improved_top = True
                best_step_entry = (ov, smi_c, gn_c, cnn_c, bz_c, op_c)

        beam.sort(key=lambda x: x[0], reverse=True)
        new_beam, beam_fps = [], []
        for entry in beam:
            fp_e = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(entry[1]), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_e, bf) < 0.70 for bf in beam_fps):
                new_beam.append(entry)
                beam_fps.append(fp_e)
            if len(new_beam) >= 2:
                break
        beam = new_beam

        if improved_top and best_step_entry is not None:
            macro_stall = 0
            ov, smi_w, gn_w, cnn_w, bz_w, op_w = best_step_entry
            st = snap(m_step, smi_w, gn_w, cnn_w, bz_w, ov, op_w)
            history.append(st)
            print(
                f"  [{label} m{m_step:2d}] ACCEPT outer={ov:.3f} vina={st['vina']:.2f} "
                f"cnnS={st['cnn_score']:.3f} iptm={st['iptm']:.3f} affP={st['aff_prob']:.3f} "
                f"affV={st['aff_val']:.2f} QED={st['qed']:.2f} SA={st['ertl_sa']:.2f} chg={st['net_chg']} ({time.monotonic()-t_run:.0f}s)",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/4 (best={beam[0][0]:.3f})", flush=True)

    res = {
        "label": label, "version": "v3.2", "target": tname, "start_id": start_id,
        "mode": mode, "allow_charges": allow_charges, "start": smi0, "end": beam[0][1],
        "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
        "elapsed_s": round(time.monotonic() - t_run, 1),
        "final": history[-1], "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2))
    return res


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    all_runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job in JOBS:
            all_runs.append(run_job(*job, pool))
    (DEST / "stage3c_v32_all.json").write_text(json.dumps(all_runs, indent=2))
    (DEST / "done.txt").write_text("ALL_STAGE3C_V32_MYPC_DONE\n")
    print("=== ALL_STAGE3C_V32_MYPC_DONE ===", flush=True)


if __name__ == "__main__":
    main()
