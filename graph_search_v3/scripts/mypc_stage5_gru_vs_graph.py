"""Stage 5 (Phase 2 — MYPC RTX 4080): Paired Equal-Budget Head-to-Head Comparison:
  Arm A: Pure Ergodic v3.2 Legal-Graph Search (log-product, Vina + CNNscore + Boltz-2 + Ertl SA)
  Arm B: Trained Natural-Size Recurrent GRU VAE (natural-gru-1024) Latent Two-Tier Search
         (combining multi-scale full-z jumps + autoregressive suffix-targeted latent mutations!)
  Arm C: Hybrid (Recurrent GRU global/suffix proposals + Ergodic v3.2 local graph edits)

All 3 arms run under the EXACT SAME v3.2 log-product multi-fidelity oracle, official Ertl SA
penalty, diverse 2-beam archive, and equal oracle budget (12 macro-steps x 10 inner rounds x 4
proposals = 480 fast inner Vina evals + up to 36 high-fidelity CNNscore + Boltz-2 outer evals),
starting from strictly zero-leakage target-blind starts:
  - 3 fresh Gaussian prior draws z0 ~ N(0, I) from natural-gru-1024 (identical starts for A/B/C!)
  - plus blank C25 & benzene for Arm A statistical scaling (n=5 total zero-leakage starts on BRD4)
  - plus 2P15 (DBMol target) paired GRU vs Ergodic Graph check (n=2 prior draws)!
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

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, QED, RDConfig

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

STUDY = Path("/opt/bachelor-latent-study-20261217")
ARCH = STUDY / "flua-architecture-fallback-1217"
TRAIN = ARCH / "size-training"
WORK = STUDY / "research-v3-20261218"
DEST = WORK / "stage5_phase2_gru_vs_graph"
GNINA = "/opt/bachelor-research-20261022/bin/gnina"
BOLTZ_BIN = "/opt/bachelor-research-20261022/venv-boltz/bin/boltz"
BOLTZ_CACHE = "/opt/bachelor-research-20261022/assets/boltz-cache"
BASE = "/opt/bachelor-research-20261022"

for p in [
    str(STUDY / "decoder_protein"),
    str(WORK),
    str(STUDY / "fluorescein-hallucination-v1"),
    str(ARCH),
    str(TRAIN),
    str(STUDY / "official-px" / "feature-deps"),
    str(STUDY / "official-px"),
    str(STUDY / "native_t4l"),
    str(STUDY),
    str(STUDY / "fixed_pc"),
    str(STUDY / "fixed_pc" / "archive_code"),
    "/opt/vae-validity-20261215",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

from free_data import decode as vae_decode  # type: ignore
from free_vae import STEPS as VAE_STEPS, VOCAB as VAE_VOCAB, generate as vae_generate  # type: ignore
from flua_selected_structure import load_spec, native_specs  # type: ignore
from full_grammar_graph_v3 import (
    AdaptiveOpBandit,
    _has_forbidden_motif,
    chem_profile,
    draw_edit_v3,
    drug_likeness_penalty,
)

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

TARGETS = {
    "brd4": {
        "pdb": str(STUDY / "brd4-benchmark-20261218/fixture/protein.pdb"),
        "sdf": str(STUDY / "brd4-benchmark-20261218/fixture/reference.sdf"),
        "seq": "NPPPPETSNPNKPKRQTNQLQYLLRVVLKTLWKHQFAWPFQQPVDAVKLNLPDYYKIIKTPMDMGTIKKRLENNYYWNAQECIQDFNTMFTNCYIYNKPGDDIVLMAEALEKLFLQKINELPTEETE",
    },
    "2p15": {
        "pdb": str(STUDY / "dbmol7-fixtures/2p15/protein.pdb"),
        "sdf": str(STUDY / "dbmol7-fixtures/2p15/reference.sdf"),
        "pocket_json": str(STUDY / "dbmol7-fixtures/2p15/pocket.json"),
    },
}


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
        cmd = [GNINA, "-r", pdb_str, "-l", str(pose_sdf), "--score_only", "--cnn_scoring", "rescore", "-o", str(out_cnn)]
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
    for prev_dir in [WORK / "stage3c_v32" / "boltz_cache", WORK / "stage3b_twotier" / "boltz_cache"]:
        pp = prev_dir / f"{tname}_{h}" / "boltz_outer.json"
        if pp.exists():
            data = json.loads(pp.read_text())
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
        for junk in pred_dir.rglob("*.npz"):
            try:
                junk.unlink()
            except Exception:
                pass
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return out


def outer_logprod(gn: dict, cnn: dict, bz: dict, pen: float) -> float:
    s_v = max(0.10, -gn["vina"] - 3.5)
    s_c = max(0.05, float(cnn.get("cnn_score", 0.0)))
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


@torch.no_grad()
def gru_decode_batch(decoder, z_batch: torch.Tensor) -> list[tuple[str | None, torch.Tensor]]:
    trace, _ = vae_generate(decoder, z_batch)
    out = []
    for i, actions in enumerate(trace):
        smi, _ = vae_decode(actions.cpu().numpy())
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None and 5 <= m.GetNumHeavyAtoms() <= 38:
                out.append((Chem.MolToSmiles(m, isomericSmiles=True), z_batch[i:i+1].clone()))
                continue
        out.append((None, z_batch[i:i+1].clone()))
    return out


def sample_gru_prior_starts(decoder, n: int = 3, seed: int = 20261219) -> list[tuple[str, str, torch.Tensor]]:
    """Sample n target-blind, chemically sane starting molecules from z ~ N(0, I)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    starts = []
    seen = set()
    total_draws = 0
    for _ in range(100):
        z = torch.randn((8, VAE_STEPS, VAE_VOCAB), generator=gen)
        for smi, zi in gru_decode_batch(decoder, z):
            total_draws += 1
            if smi and smi not in seen:
                m = Chem.MolFromSmiles(smi)
                if m is not None and 10 <= m.GetNumHeavyAtoms() <= 28 and not _has_forbidden_motif(m):
                    seen.add(smi)
                    starts.append((f"clean_gru_{len(starts)+1:02d}", smi, zi))
                    if len(starts) >= n:
                        print(f"  [GRU Prior Filter] Found {n} medchem-sane starts out of {total_draws} draws ({100*n/total_draws:.1f}%)", flush=True)
                        return starts
    return starts


def propose_gru_neighbors(decoder, z_cur: torch.Tensor, n_props: int, rng_seed: int, stall: int) -> list[tuple[str, str, torch.Tensor]]:
    """Propose valid molecules around z_cur using both suffix-targeted local edits and full-z jumps."""
    gen = torch.Generator(device="cpu").manual_seed(rng_seed)
    z_list, labels = [], []
    # 2 suffix-targeted local latent mutations (preserving prefix scaffold) + 2 multi-scale full jumps
    configs = [
        ("gru_suffix_late", 0.55 if stall < 2 else 0.85, 0.50),
        ("gru_suffix_mid", 0.45 if stall < 2 else 0.75, 0.25),
        ("gru_local_full", 0.25 if stall < 2 else 0.50, 0.0),
        ("gru_jump_full", 0.65 if stall < 2 else 1.15, 0.0),
    ]
    for lbl, sigma, frac in configs[:n_props]:
        eps = torch.randn(z_cur.shape, generator=gen)
        k_start = int(VAE_STEPS * frac)
        if k_start > 0:
            eps[:, :k_start, :] = 0.0
        zn = (z_cur + sigma * eps) / math.sqrt(1.0 + sigma * sigma)
        if k_start > 0:
            zn[:, :k_start, :] = z_cur[:, :k_start, :]
        z_list.append(zn)
        labels.append(lbl)
    decoded = gru_decode_batch(decoder, torch.cat(z_list, dim=0))
    out = []
    for lbl, (smi, zi) in zip(labels, decoded):
        if smi:
            out.append((smi, lbl, zi))
    return out


def run_arm(
    arm: str,
    label: str,
    tname: str,
    start_id: str,
    smi0: str,
    z0: torch.Tensor | None,
    decoder,
    pool: ProcessPoolExecutor,
    macro_steps: int = 12,
    inner_rounds: int = 10,
):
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
    out0 = outer_logprod(gn0, cnn0, bz0, pen0)

    # Beam entry: (outer_val, smi, gn, cnn, bz, z_tensor_or_None)
    beam = [(out0, smi0, gn0, cnn0, bz0, z0)]
    seen = {smi0}
    bandit = AdaptiveOpBandit(allow_charges=False)
    raw_valid, raw_total = 0, 0
    macro_stall = 0

    def snap(macro_i, smi, gn, cnn, bz, out_v, op_lbl):
        cp = chem_profile(smi)
        _, ertl_sa = ertl_penalty(smi, max_atoms=38)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        return {
            "macro": macro_i, "op": op_lbl, "smi": smi, "outer": round(out_v, 4),
            "vina": round(gn["vina"], 3), "cnn_score": round(cnn.get("cnn_score", 0.0), 4),
            "iptm": round(bz["iptm"], 4), "aff_prob": round(bz["aff_prob"], 4),
            "aff_val": round(bz["aff_val"], 3),
            "ref_tanimoto": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
            "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
            "qed": cp["qed"], "ertl_sa": ertl_sa, "logp": cp["logp"],
        }

    history = [snap(0, smi0, gn0, cnn0, bz0, out0, "Start")]
    print(
        f"\n=== [{label}] arm={arm} ({tname}, start={start_id}) START "
        f"outer={out0:.3f} vina={gn0['vina']:.2f} cnnS={cnn0['cnn_score']:.3f} "
        f"iptm={bz0['iptm']:.3f} affP={bz0['aff_prob']:.3f} SA={sa0:.2f} ===",
        flush=True,
    )

    t_run = time.monotonic()
    for m_step in range(1, macro_steps + 1):
        if macro_stall >= 4:
            break
        parent_idx = 0 if (len(beam) == 1 or macro_stall == 0) else (macro_stall % len(beam))
        _, in_cur, in_gn, _, _, in_z = beam[parent_idx]
        p_in, _ = ertl_penalty(in_cur, max_atoms=38)
        in_val = (-0.28 * in_gn["vina"]) - (0.85 * p_in)
        top_pool = {}
        in_stall = 0

        for ir in range(inner_rounds):
            seed_i = 202612241 + abs(hash(label)) % 100000 + 1000 * m_step + 37 * ir
            rng = random.Random(seed_i)
            props = []  # (cand_smi, op_lbl, z_cand_or_None)
            used_set = set()

            if arm == "gru_latent":
                raw_total += 4
                for smi_c, lbl_c, z_c in propose_gru_neighbors(decoder, in_z, 4, seed_i, in_stall):
                    raw_valid += 1
                    if smi_c not in seen and smi_c not in used_set:
                        props.append((smi_c, lbl_c, z_c))
                        used_set.add(smi_c)
            elif arm == "ergodic_graph":
                for req_op in bandit.select_batch(in_cur, 4, rng, max_atoms=38):
                    raw_total += 1
                    cand, used_op, ok = draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                    if cand:
                        raw_valid += 1
                    if cand and in_stall >= 2 and rng.random() < 0.55:
                        op2 = rng.choice(bandit.ops)
                        c2, u2, _ = draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                        if c2 and c2 != in_cur:
                            cand, used_op = c2, f"{used_op}+{u2}"
                    if cand and cand not in seen and cand not in used_set:
                        props.append((cand, used_op, None))
                        used_set.add(cand)
            elif arm == "hybrid_gru_graph":
                # 1 GRU latent proposal (global/suffix jump when z available) + 3 ergodic graph edits
                n_graph = 4
                if in_z is not None:
                    raw_total += 1
                    n_graph = 3
                    for smi_c, lbl_c, z_c in propose_gru_neighbors(decoder, in_z, 1, seed_i, in_stall):
                        m_c = Chem.MolFromSmiles(smi_c)
                        if m_c is not None and not _has_forbidden_motif(m_c):
                            raw_valid += 1
                            if smi_c not in seen and smi_c not in used_set:
                                props.append((smi_c, lbl_c, z_c))
                                used_set.add(smi_c)
                for req_op in bandit.select_batch(in_cur, n_graph, rng, max_atoms=38):
                    raw_total += 1
                    cand, used_op, ok = draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                    if cand:
                        raw_valid += 1
                    if cand and in_stall >= 2 and rng.random() < 0.55:
                        op2 = rng.choice(bandit.ops)
                        c2, u2, _ = draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                        if c2 and c2 != in_cur:
                            cand, used_op = c2, f"{used_op}+{u2}"
                    if cand and cand not in seen and cand not in used_set:
                        props.append((cand, used_op, in_z))
                        used_set.add(cand)

            if not props:
                in_stall += 1
                continue
            jobs = [(p[0], str(gn_cache), pdb_str, sdf_str) for p in props]
            best_in, best_c, best_gn, best_z = in_val, None, None, in_z
            for (cand, used_op, z_c), (_, gn) in zip(props, pool.map(_dock_fast, jobs)):
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if gn.get("status") != "ok":
                    if base_op in bandit.ops:
                        bandit.update(base_op, 0.0)
                    continue
                p_c, _ = ertl_penalty(cand, max_atoms=38)
                sc = (-0.28 * gn["vina"]) - (0.85 * p_c)
                if base_op in bandit.ops:
                    bandit.update(base_op, max(0.0, sc - in_val) * 2.0)
                if cand not in {b[1] for b in beam}:
                    top_pool[cand] = (sc, gn, used_op, z_c)
                if sc > best_in + 0.005:
                    best_in, best_c, best_gn, best_z = sc, cand, gn, z_c
            if best_c is not None:
                in_cur, in_gn, in_val, in_z, in_stall = best_c, best_gn, best_in, best_z, 0
            else:
                in_stall += 1

        ranked = sorted(top_pool.items(), key=lambda kv: kv[1][0], reverse=True)
        shortlist, short_fps = [], []
        for smi_c, meta_c in ranked:
            fp_c = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_c, f) < 0.82 for f in short_fps):
                shortlist.append((smi_c, meta_c[1], meta_c[2], meta_c[3]))
                short_fps.append(fp_c)
            if len(shortlist) >= 3:
                break

        prev_best_out = beam[0][0]
        improved_top = False
        best_step_entry = None
        for smi_c, gn_c, op_c, z_c in shortlist:
            cnn_c = rescore_cnn_outer(smi_c, gn_cache, pdb_str, sdf_str)
            bz_c = score_boltz2_outer(tname, seq, smi_c, bz_cache)
            if bz_c.get("status") != "ok":
                continue
            p_c, _ = ertl_penalty(smi_c, max_atoms=38)
            ov = outer_logprod(gn_c, cnn_c, bz_c, p_c)
            base_op = op_c.split("+")[0]
            if base_op in bandit.ops:
                bandit.update(base_op, max(0.0, ov - prev_best_out) * 4.0)
            beam.append((ov, smi_c, gn_c, cnn_c, bz_c, z_c))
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
                f"affV={st['aff_val']:.2f} QED={st['qed']:.2f} SA={st['ertl_sa']:.2f} op={op_w} ({time.monotonic()-t_run:.0f}s)",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/4 (best={beam[0][0]:.3f})", flush=True)

    res = {
        "label": label, "arm": arm, "target": tname, "start_id": start_id,
        "start": smi0, "end": beam[0][1], "raw_valid": raw_valid, "raw_total": raw_total,
        "elapsed_s": round(time.monotonic() - t_run, 1),
        "final": history[-1], "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2))
    return res


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    spec = [s for s in native_specs(TRAIN) if s["reference"] == "natural-gru-1024"][0]
    decoder = load_spec(TRAIN, spec)
    decoder.eval()

    prior_starts = sample_gru_prior_starts(decoder, n=3, seed=20261219)
    print("=== SAMPLED 3 TARGET-BLIND RECURRENT GRU PRIOR STARTS ===", flush=True)
    for sid, smi, _ in prior_starts:
        print(f"  {sid}: {smi}", flush=True)

    all_runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        # 1. Paired 3-arm head-to-head on BRD4 across the exact same 3 zero-leakage GRU prior starts!
        for sid, smi, zi in prior_starts:
            for arm in ("gru_latent", "ergodic_graph", "hybrid_gru_graph"):
                all_runs.append(run_arm(arm, f"brd4_{arm}_{sid}", "brd4", sid, smi, zi, decoder, pool))
        # 2. Paired head-to-head on DBMol target 2P15 across 2 GRU prior starts!
        for sid, smi, zi in prior_starts[:2]:
            for arm in ("gru_latent", "ergodic_graph", "hybrid_gru_graph"):
                all_runs.append(run_arm(arm, f"2p15_{arm}_{sid}", "2p15", sid, smi, zi, decoder, pool))

    (DEST / "stage5_phase2_all.json").write_text(json.dumps(all_runs, indent=2))
    (DEST / "done.txt").write_text("ALL_STAGE5_PHASE2_DONE\n")
    print("=== ALL_STAGE5_PHASE2_DONE ===", flush=True)


if __name__ == "__main__":
    main()
