"""Stage 11 (RunPod Self-Contained Batched Suite): Objective Ablations, Charge vs. Neutral, & 6-Seed BRD4 Convergence.

100% complementary to the DTU HPC DBMol v3.3 wave campaign (zero overlap):
  - Stage 11A (8 runs): Objective & component ablation on BRD4 & 4ZZN (benzene, blank_c25):
      * vina_only  (4 runs): Vina + Ertl SA + PAINS/Brenk gate (ZERO Boltz-2, ZERO CNN)
      * boltz_only (4 runs): Boltz-2 + Ertl SA + PAINS/Brenk gate (ZERO Vina, ZERO CNN)
  - Stage 11B (6 runs): Formal charge vs. neutral ablation (allow_charges=True) on BRD4, 4ZZN, and polar 2V3D
      (paired directly against neutral v3.3 runs; tests whether formal charges unlock the polar 2V3D pocket).
  - Stage 11C (4 runs): Multi-start zero-leakage BRD4 convergence matrix (rand_viable_01, 03, 04, 07)
      completing N=6 independent zero-leakage v3.3 BRD4 trajectories with full pairwise convergence audit.
  - Stage 11D (inline strict held-out): Single batched `boltz predict <yaml_dir>/` (seed=42, 3 rec / 50 steps)
      + 2-seed GNINA (--no_gpu, exhaustiveness=8) + exact Stage 8 3D vdW Clash / Bond-Error + PAINS/Brenk + Ro5.

All Boltz-2 calls are strictly wave-batched (`boltz predict <yaml_dir>/`) so checkpoints load ONCE per wave,
and all GNINA docking runs in parallel across all available vCPUs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, RDConfig, rdMolDescriptors, rdMolTransforms

rdBase.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import full_grammar_graph_v3_patched as fg

WORK = Path(os.environ.get("STAGE11_WORK", "/workspace/stage11"))
FIX = Path(os.environ.get("STAGE11_FIX", "/workspace/fixtures"))
GNINA = Path(os.environ.get("STAGE11_GNINA", "/workspace/gnina"))
BOLTZ_BIN = os.environ.get("STAGE11_BOLTZ_BIN", shutil.which("boltz") or "boltz")
BOLTZ_CACHE = Path(os.environ.get("BOLTZ_CACHE", "/workspace/boltz_cache"))
USE_NO_KERNELS = os.environ.get("STAGE11_NO_KERNELS", "1") == "1"

_PAINS_P = FilterCatalog.FilterCatalogParams()
_PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_P)

_BRENK_P = FilterCatalog.FilterCatalogParams()
_BRENK_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CAT = FilterCatalog.FilterCatalog(_BRENK_P)

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
    "B": 1.92, "Si": 2.10, "Se": 1.90,
}

# Zero-leakage starting points (identical to our HPC / thesis suite)
STARTS = {
    "blank_c25":     "C" * 25,
    "benzene":       "c1ccccc1",
    "rand_viable_01": "O=C1NN(c2ccc3ccsc3c2)CCO1",
    "rand_viable_03": "Nc1cc(C(=O)O)c2cc(-c3ccccc3)nnc2c1",
    "rand_viable_04": "Oc1nc2ccccc2cc1N1CCOCC1",
    "rand_viable_07": "Cc1c(O)nc(-c2cccnc2)c2ccccc12",
}

# (label, arm, target, start_id, allow_charges)
ROSTER = [
    # Stage 11A: Objective & Component Ablation (Vina-only vs Boltz-2-only)
    ("s11_vina_brd4_benz",  "vina_only",   "brd4", "benzene",        False),
    ("s11_vina_brd4_c25",   "vina_only",   "brd4", "blank_c25",      False),
    ("s11_vina_4zzn_benz",  "vina_only",   "4zzn", "benzene",        False),
    ("s11_vina_4zzn_c25",   "vina_only",   "4zzn", "blank_c25",      False),
    ("s11_boltz_brd4_benz", "boltz_only",  "brd4", "benzene",        False),
    ("s11_boltz_brd4_c25",  "boltz_only",  "brd4", "blank_c25",      False),
    ("s11_boltz_4zzn_benz", "boltz_only",  "4zzn", "benzene",        False),
    ("s11_boltz_4zzn_c25",  "boltz_only",  "4zzn", "blank_c25",      False),
    # Stage 11B: Formal Charge vs Neutral Ablation (allow_charges=True)
    ("s11_chg_brd4_benz",   "v33_charge",  "brd4", "benzene",        True),
    ("s11_chg_brd4_c25",    "v33_charge",  "brd4", "blank_c25",      True),
    ("s11_chg_4zzn_benz",   "v33_charge",  "4zzn", "benzene",        True),
    ("s11_chg_4zzn_c25",    "v33_charge",  "4zzn", "blank_c25",      True),
    ("s11_chg_2v3d_benz",   "v33_charge",  "2v3d", "benzene",        True),
    ("s11_chg_2v3d_c25",    "v33_charge",  "2v3d", "blank_c25",      True),
    # Stage 11C: 6-Seed Zero-Leakage BRD4 Convergence (paired with completed c25 & benz)
    ("s11_conv_brd4_rv1",   "v33_conv",    "brd4", "rand_viable_01", False),
    ("s11_conv_brd4_rv3",   "v33_conv",    "brd4", "rand_viable_03", False),
    ("s11_conv_brd4_rv4",   "v33_conv",    "brd4", "rand_viable_04", False),
    ("s11_conv_brd4_rv7",   "v33_conv",    "brd4", "rand_viable_07", False),
]

MACRO_STEPS = int(os.environ.get("STAGE11_MAX_MACRO", "20"))
PATIENCE = int(os.environ.get("STAGE11_PATIENCE", "6"))
INNER_ROUNDS = int(os.environ.get("STAGE11_INNER_ROUNDS", "10"))


def alert_counts(smi: str) -> tuple[int, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 99, 99
    return len(PAINS_CAT.GetMatches(m)), len(BRENK_CAT.GetMatches(m))


def passes_monotonic_gate(cand_smi: str, parent_brenk: int) -> bool:
    p_n, b_n = alert_counts(cand_smi)
    return (p_n == 0) and (b_n <= parent_brenk)


def ertl_penalty(smi: str, max_atoms: int = 38) -> tuple[float, float]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 10.0, 10.0
    sa = float(sascorer.calculateScore(m))
    pen = 0.0
    if sa > 3.6:
        pen += 0.55 * ((sa - 3.6) ** 1.6)
    if sa > 5.0:
        pen += 1.50 * (sa - 5.0)
    if m.GetNumHeavyAtoms() > max_atoms:
        pen += 0.35 * (m.GetNumHeavyAtoms() - max_atoms)
    if m.GetNumHeavyAtoms() < 12:
        pen += 0.12 * (12 - m.GetNumHeavyAtoms())
    return round(pen, 4), round(sa, 3)


def outer_score_v33(gn: dict, cnn: dict, bz: dict, pen: float) -> float:
    s_v = max(0.10, -gn["vina"] - 3.5)
    s_c = max(0.05, float(cnn.get("cnn_score", 0.0)))
    s_tm = max(0.05, bz["iptm"])
    s_ap = max(0.02, bz["aff_prob"])
    s_av = max(0.10, 3.0 - bz["aff_val"])
    return (
        0.22 * math.log(s_v)
        + 0.22 * math.log(s_c)
        + 0.20 * math.log(s_tm)
        + 0.22 * math.log(s_ap)
        + 0.14 * math.log(s_av)
        - 0.55 * pen
    )


def outer_score_boltz_only(bz: dict, pen: float) -> float:
    s_tm = max(0.05, bz["iptm"])
    s_ap = max(0.02, bz["aff_prob"])
    s_av = max(0.10, 3.0 - bz["aff_val"])
    return (
        0.35 * math.log(s_tm)
        + 0.40 * math.log(s_ap)
        + 0.25 * math.log(s_av)
        - 0.55 * pen
    )


def outer_score_vina_only(gn: dict, pen: float) -> float:
    return (-0.28 * gn["vina"]) - (0.85 * pen)


def _prep_3d_mol(smi: str, name: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 6121703
    if AllChem.EmbedMolecule(mh, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, params) != 0:
            return None
    if AllChem.UFFHasAllMoleculeParams(mh):
        AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    mh.SetProp("_Name", name)
    return mh


def _dock_batch_protein(args: tuple[str, list[str], str, str, str, int]) -> dict[str, dict]:
    """Dock ALL unique uncached ligands for ONE protein in a single multi-SDF GNINA call.

    Bit-for-bit identical Vina scores to single-ligand calls, while computing the receptor
    grid and loading the GNINA binary ONCE per batch instead of once per molecule.
    """
    tname, smis, cache_str, pdb_str, sdf_str, cpus = args
    cache_dir = Path(cache_str)
    out_map: dict[str, dict] = {}
    todo: list[tuple[str, str, Path]] = []
    seen_h = set()

    for smi in smis:
        h = hashlib.sha256(smi.encode()).hexdigest()[:20]
        folder = cache_dir / h
        rpath = folder / "dock.json"
        if rpath.exists():
            out_map[smi] = json.loads(rpath.read_text())
        elif h not in seen_h:
            seen_h.add(h)
            todo.append((smi, h, folder))

    if not todo:
        return out_map

    batch_tag = hashlib.sha256(f"{tname}:{time.time_ns()}:{len(todo)}".encode()).hexdigest()[:12]
    tmp_dir = cache_dir / f"_batch_{batch_tag}"
    tmp_dir.mkdir(exist_ok=True, parents=True)
    in_multi = tmp_dir / "in_multi.sdf"
    out_multi = tmp_dir / "out_multi.sdf"

    h_to_smi: dict[str, tuple[str, Path]] = {}
    n_written = 0
    with Chem.SDWriter(str(in_multi)) as w:
        for smi, h, folder in todo:
            folder.mkdir(exist_ok=True, parents=True)
            mh = _prep_3d_mol(smi, h)
            if mh is None:
                res = {"status": "failed", "reason": "embed_failed"}
                (folder / "dock.json").write_text(json.dumps(res))
                out_map[smi] = res
                continue
            w.write(mh)
            h_to_smi[h] = (smi, folder)
            n_written += 1

    if n_written > 0:
        try:
            cmd = [
                str(GNINA), "-r", pdb_str, "-l", str(in_multi),
                "--autobox_ligand", sdf_str, "--autobox_add", "4",
                "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
                "--seed", "6121703", "--cpu", str(cpus), "--exhaustiveness", "4", "--num_modes", "1",
                "-o", str(out_multi),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=600)
            if out_multi.exists():
                for pose in Chem.SDMolSupplier(str(out_multi)):
                    if pose is None:
                        continue
                    h = pose.GetProp("_Name").strip()
                    if h not in h_to_smi or h_to_smi[h][0] in out_map:
                        continue
                    smi, folder = h_to_smi[h]
                    with Chem.SDWriter(str(folder / "out.sdf")) as sw:
                        sw.write(pose)
                    res = {"status": "ok", "vina": float(pose.GetProp("minimizedAffinity"))}
                    (folder / "dock.json").write_text(json.dumps(res))
                    out_map[smi] = res
        except Exception as e:
            print(f"  [WARN batch dock {tname} failed ({e}); falling back to single]", flush=True)

    # Mark/fallback any missed ligands
    for h, (smi, folder) in h_to_smi.items():
        if smi not in out_map:
            _, res = _dock_fast((smi, cache_str, pdb_str, sdf_str))
            out_map[smi] = res

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_map


def _cnn_batch_protein(tname: str, smis: list[str], cache_str: str, pdb_str: str, sdf_str: str) -> dict[str, dict]:
    """Batch-rescore all shortlist poses for ONE protein in a single GPU GNINA CNN call."""
    cache_dir = Path(cache_str)
    out_map: dict[str, dict] = {}
    todo: list[tuple[str, str, Path]] = []
    seen_h = set()

    for smi in smis:
        h = hashlib.sha256(smi.encode()).hexdigest()[:20]
        folder = cache_dir / h
        rpath = folder / "cnn_outer.json"
        if rpath.exists():
            out_map[smi] = json.loads(rpath.read_text())
        elif h not in seen_h:
            seen_h.add(h)
            todo.append((smi, h, folder))

    if not todo:
        return out_map

    batch_tag = hashlib.sha256(f"cnn:{tname}:{time.time_ns()}".encode()).hexdigest()[:12]
    tmp_dir = cache_dir / f"_cnn_{batch_tag}"
    tmp_dir.mkdir(exist_ok=True, parents=True)
    in_multi = tmp_dir / "poses_in.sdf"
    out_multi = tmp_dir / "poses_cnn.sdf"

    h_to_smi: dict[str, tuple[str, Path]] = {}
    n_written = 0
    with Chem.SDWriter(str(in_multi)) as w:
        for smi, h, folder in todo:
            pose_sdf = folder / "out.sdf"
            if not pose_sdf.exists():
                _, gn = _dock_fast((smi, cache_str, pdb_str, sdf_str))
                if gn.get("status") != "ok" or not pose_sdf.exists():
                    out_map[smi] = {"status": "failed", "cnn_score": 0.0, "cnn_affinity": 0.0}
                    continue
            pose = Chem.SDMolSupplier(str(pose_sdf))[0]
            if pose is None:
                out_map[smi] = {"status": "failed", "cnn_score": 0.0, "cnn_affinity": 0.0}
                continue
            pose.SetProp("_Name", h)
            w.write(pose)
            h_to_smi[h] = (smi, folder)
            n_written += 1

    if n_written > 0:
        try:
            cmd = [
                str(GNINA), "-r", pdb_str, "-l", str(in_multi),
                "--score_only", "--cnn_scoring", "rescore",
                "-o", str(out_multi),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
            if out_multi.exists():
                for pose in Chem.SDMolSupplier(str(out_multi)):
                    if pose is None:
                        continue
                    h = pose.GetProp("_Name").strip()
                    if h not in h_to_smi:
                        continue
                    smi, folder = h_to_smi[h]
                    res = {
                        "status": "ok",
                        "cnn_score": round(float(pose.GetProp("CNNscore")), 4),
                        "cnn_affinity": round(float(pose.GetProp("CNNaffinity")), 4),
                    }
                    (folder / "cnn_outer.json").write_text(json.dumps(res))
                    out_map[smi] = res
        except Exception as e:
            print(f"  [WARN GPU CNN batch {tname} failed ({e}); falling back to CPU single]", flush=True)

    for h, (smi, folder) in h_to_smi.items():
        if smi not in out_map:
            _, res = _cnn_rescore((smi, cache_str, pdb_str, sdf_str))
            out_map[smi] = res

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_map


def _dock_fast(args: tuple[str, str, str, str]) -> tuple[str, dict]:
    smi, cache_str, pdb_str, sdf_str = args
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = Path(cache_str) / h
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "dock.json"
    if rpath.exists():
        return smi, json.loads(rpath.read_text())
    try:
        m = Chem.MolFromSmiles(smi)
        mh = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 6121703
        if AllChem.EmbedMolecule(mh, params) != 0:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mh, params)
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


def _cnn_rescore(args: tuple[str, str, str, str]) -> tuple[str, dict]:
    smi, cache_str, pdb_str, sdf_str = args
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = Path(cache_str) / h
    rpath = folder / "cnn_outer.json"
    if rpath.exists():
        return smi, json.loads(rpath.read_text())
    pose_sdf = folder / "out.sdf"
    if not pose_sdf.exists():
        _, gn = _dock_fast(args)
        if gn.get("status") != "ok":
            return smi, {"status": "failed", "cnn_score": 0.0, "cnn_affinity": 0.0}
    try:
        out_cnn = folder / "out_cnn.sdf"
        cmd = [
            str(GNINA), "-r", pdb_str, "-l", str(pose_sdf),
            "--score_only", "--cnn_scoring", "rescore", "--no_gpu", "--cpu", "2",
            "-o", str(out_cnn),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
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
    return smi, res


def _dock_2seed_heldout(args: tuple[str, str, str, str, str]) -> tuple[str, dict]:
    key, tname, smi, pdb_str, sdf_str = args
    gn_cache = WORK / "heldout_gnina_cache"
    h = hashlib.sha256(f"gn2:{tname}:{smi}".encode()).hexdigest()[:20]
    folder = gn_cache / f"{tname}_{h}"
    folder.mkdir(exist_ok=True, parents=True)
    rpath = folder / "gnina_heldout.json"
    if rpath.exists():
        return key, json.loads(rpath.read_text())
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
        for seed in (7771, 7772):
            out_sdf = folder / f"out_{seed}.sdf"
            cmd = [
                str(GNINA), "-r", pdb_str, "-l", str(in_sdf),
                "--autobox_ligand", sdf_str, "--autobox_add", "4",
                "--cnn_scoring", "rescore", "--scoring", "vina", "--no_gpu",
                "--seed", str(seed), "--cpu", "1", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(out_sdf),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=240)
            pose = Chem.SDMolSupplier(str(out_sdf))[0]
            if pose is not None:
                vinas.append(float(pose.GetProp("minimizedAffinity")))
                cnns.append(float(pose.GetProp("CNNscore")))
                cnna.append(float(pose.GetProp("CNNaffinity")))
        out = {
            "status": "ok" if vinas else "failed",
            "vina_2s_mean": round(sum(vinas) / len(vinas), 3) if vinas else 0.0,
            "vina_2s_best": round(min(vinas), 3) if vinas else 0.0,
            "cnn_score_2s": round(sum(cnns) / len(cnns), 4) if cnns else 0.0,
            "cnn_aff_2s": round(sum(cnna) / len(cnna), 3) if cnna else 0.0,
        }
    except Exception as e:
        out = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(out, indent=2))
    return key, out


def write_boltz_yaml(path: Path, seq: str, smi: str) -> None:
    path.write_text(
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


def run_boltz_batch(
    yaml_dir: Path,
    out_dir: Path,
    *,
    recycles: int,
    steps: int,
    seed: int,
    write_pae: bool = False,
) -> float:
    yamls = list(yaml_dir.glob("*.yaml"))
    if not yamls:
        return 0.0
    out_dir.mkdir(exist_ok=True, parents=True)
    cmd = [
        BOLTZ_BIN, "predict", str(yaml_dir),
        "--cache", str(BOLTZ_CACHE),
        "--out_dir", str(out_dir),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", str(recycles),
        "--sampling_steps", str(steps),
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", str(steps),
        "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction",
        "--seed", str(seed),
        "--output_format", "pdb",
        "--num_workers", "2",
        "--preprocessing-threads", "4",
        "--override",
    ]
    if USE_NO_KERNELS:
        cmd.append("--no_kernels")
    if write_pae:
        cmd.append("--write_full_pae")
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    return round(time.monotonic() - t0, 1)


def compute_ipsae_from_pae(pae_npz: Path, n_prot: int) -> float:
    pae = np.load(pae_npz)["pae"]
    sub_pl = pae[:n_prot, n_prot:]
    sub_lp = pae[n_prot:, :n_prot]

    def dir_score(mat: np.ndarray) -> float:
        best = 0.0
        for row in mat:
            valid = row[row <= 10.0]
            if valid.size == 0:
                continue
            n0 = max(1.0, float(valid.size))
            d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    return round(max(dir_score(sub_pl), dir_score(sub_lp)), 4)


def parse_pdb_contacts(pdb_path: Path) -> tuple[set[str], list]:
    prot, lig = [], []
    for ln in pdb_path.read_text().splitlines():
        if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
            continue
        ch = ln[21:22].strip()
        el = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
        if el.upper() == "H":
            continue
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        res = f"{ln[17:20].strip()}{ln[22:26].strip()}"
        aname = ln[12:16].strip()
        if ch == "A":
            prot.append((x, y, z, res, aname, el.upper()))
        elif ch == "B":
            lig.append((x, y, z, aname, el.upper()))
    contacts = set()
    hbonds = []
    if not prot or not lig:
        return contacts, hbonds
    P = np.array([[p[0], p[1], p[2]] for p in prot])
    L = np.array([[l[0], l[1], l[2]] for l in lig])
    dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
    pi, li = np.where(dmat <= 4.0)
    for i, j in zip(pi, li):
        contacts.add(prot[i][3])
        if dmat[i, j] <= 3.5 and prot[i][5] in ("N", "O") and lig[j][4] in ("N", "O"):
            hbonds.append((round(float(dmat[i, j]), 2), f"{prot[i][3]}.{prot[i][4]}", f"LIG.{lig[j][3]}"))
    hbonds.sort()
    return contacts, hbonds[:8]


def check_3d_geometry(pdb_path: Path, smi: str) -> dict:
    out = {
        "pdb_exists": pdb_path.exists(), "lig_sanitized": False,
        "max_bond_err_A": None, "n_internal_clashes": None,
        "n_pl_vdw_clashes": None, "min_pl_dist_A": None, "geom_clash_pass": False,
    }
    if not pdb_path.exists():
        return out
    try:
        prot_c, prot_e, lig_c, lig_e, lig_lines = [], [], [], [], []
        for ln in pdb_path.read_text().splitlines():
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            ch = ln[21:22].strip()
            el = ln[76:78].strip() if len(ln) >= 78 else ln[12:16].strip()[0]
            el = el.capitalize() if len(el) <= 2 else el[0].upper()
            if el == "H":
                continue
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            if ch == "A":
                prot_c.append((x, y, z)); prot_e.append(el)
            elif ch == "B":
                lig_c.append((x, y, z)); lig_e.append(el); lig_lines.append(ln)
        P, L = np.array(prot_c), np.array(lig_c)
        dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
        min_pl = float(dmat.min())
        pr = np.array([VDW_RADII.get(e, 1.70) for e in prot_e])[:, None]
        lr = np.array([VDW_RADII.get(e, 1.70) for e in lig_e])[None, :]
        n_vdw = int((dmat < 0.65 * (pr + lr)).sum())

        lig_mol = Chem.MolFromPDBBlock("\n".join(lig_lines) + "\nEND\n", sanitize=False, removeHs=True)
        tmpl = Chem.MolFromSmiles(smi)
        sanitized, max_berr, n_int = False, None, None
        if lig_mol is not None and tmpl is not None:
            try:
                mol_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, lig_mol)
                Chem.SanitizeMol(mol_bo)
                sanitized = True
                conf = mol_bo.GetConformer()
                ref = Chem.AddHs(Chem.Mol(mol_bo))
                AllChem.EmbedMolecule(ref, AllChem.ETKDGv3())
                if AllChem.MMFFHasAllMoleculeParams(ref):
                    AllChem.MMFFOptimizeMolecule(ref, maxIters=200)
                ref = Chem.RemoveHs(ref)
                rconf = ref.GetConformer()
                errs = [
                    abs(rdMolTransforms.GetBondLength(conf, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        - rdMolTransforms.GetBondLength(rconf, b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                    for b in mol_bo.GetBonds()
                ]
                max_berr = float(max(errs)) if errs else 0.0
                dm = Chem.GetDistanceMatrix(mol_bo)
                pos = conf.GetPositions()
                pd = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                nb = (dm >= 3.0) & np.triu(np.ones_like(dm, dtype=bool), k=1)
                n_int = int((pd[nb] < 1.15).sum()) if nb.any() else 0
            except Exception:
                pass
        out.update({
            "lig_sanitized": sanitized,
            "max_bond_err_A": round(max_berr, 3) if max_berr is not None else None,
            "n_internal_clashes": n_int,
            "n_pl_vdw_clashes": n_vdw,
            "min_pl_dist_A": round(min_pl, 3),
            "geom_clash_pass": bool(sanitized and max_berr is not None and max_berr < 0.25 and n_int == 0 and n_vdw == 0 and 1.80 <= min_pl <= 5.00),
        })
    except Exception as e:
        out["geom_err"] = str(e)[:120]
    return out


def pains_brenk_chem(smi: str, ref_sdf: str) -> dict:
    m = Chem.MolFromSmiles(smi)
    ref_m = Chem.SDMolSupplier(ref_sdf)[0]
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    rfp = AllChem.GetMorganFingerprintAsBitVect(ref_m, 2, nBits=2048)
    ref_h = Chem.AddHs(ref_m, addCoords=True)
    if ref_h.GetNumConformers() == 0:
        AllChem.EmbedMolecule(ref_h, AllChem.ETKDGv3())
    rusr = rdMolDescriptors.GetUSRCAT(ref_h)
    mh = Chem.AddHs(m)
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=5, params=AllChem.ETKDGv3()))
    usr = max(rdMolDescriptors.GetUSRScore(rusr, rdMolDescriptors.GetUSRCAT(mh, confId=c)) for c in cids) if cids else 0.0
    pm = [x.GetDescription() for x in PAINS_CAT.GetMatches(m)]
    bm = [x.GetDescription() for x in BRENK_CAT.GetMatches(m)]
    mw, logp = float(Descriptors.MolWt(m)), float(Descriptors.MolLogP(m))
    hbd, hba = int(rdMolDescriptors.CalcNumHBD(m)), int(rdMolDescriptors.CalcNumHBA(m))
    ro5_v = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "qed": round(float(QED.qed(m)), 4),
        "ertl_sa": round(float(sascorer.calculateScore(m)), 3),
        "morgan_ref": round(float(DataStructs.TanimotoSimilarity(rfp, fp)), 4),
        "usrcat_ref": round(float(usr), 4),
        "atoms": m.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "net_charge": Chem.GetFormalCharge(m),
        "pains_ok": len(pm) == 0,
        "brenk_ok": len(bm) == 0,
        "pains_brenk_ok": (len(pm) == 0 and len(bm) == 0),
        "pains_alerts": pm[:3],
        "brenk_alerts": bm[:3],
        "mw": round(mw, 1), "logp": round(logp, 2), "hbd": hbd, "hba": hba,
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(m)), 1),
        "rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(m)),
        "ro5_violations": ro5_v, "ro5_pass": ro5_v <= 1,
    }


def bz_cid(tname: str, smi: str) -> str:
    return f"{tname}_{hashlib.sha256(f'{tname}:{smi}'.encode()).hexdigest()[:20]}"


def main():
    t_all = time.monotonic()
    WORK.mkdir(exist_ok=True, parents=True)
    bz_cache = WORK / "boltz_search_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)
    ncpu = int(os.environ.get("STAGE11_NCPU", str(os.cpu_count() or 8)))
    n_workers = int(os.environ.get("STAGE11_WORKERS", str(max(2, min(8, ncpu // 2)))))
    print(f"=== STAGE 11 RUNPOD BATCHED SUITE === ncpu={ncpu} workers={n_workers} no_kernels={USE_NO_KERNELS}", flush=True)

    # Load target assets
    assets = {}
    for _, _, t, _, _ in ROSTER:
        if t not in assets:
            td = FIX / t
            seq = json.loads((td / "pocket.json").read_text())["protein_sequence"]
            rm = Chem.SDMolSupplier(str(td / "reference.sdf"))[0]
            rfp = AllChem.GetMorganFingerprintAsBitVect(rm, 2, nBits=2048)
            assets[t] = (str(td / "protein.pdb"), str(td / "reference.sdf"), seq, rfp)
            (WORK / "gnina_cache" / t).mkdir(exist_ok=True, parents=True)

    def get_bz_cached(tname: str, smi: str) -> dict | None:
        rp = bz_cache / bz_cid(tname, smi) / "boltz_outer.json"
        if rp.exists():
            d = json.loads(rp.read_text())
            if d.get("status") == "ok":
                return d
        return None

    def score_boltz_wave(pairs: list[tuple[str, str]], wave_tag: str) -> dict[tuple[str, str], dict]:
        out = {}
        wdir = WORK / "waves" / wave_tag
        ydir = wdir / "yamls"
        ydir.mkdir(exist_ok=True, parents=True)
        for old in ydir.glob("*.yaml"):
            old.unlink()
        todo = {}
        for t, smi in pairs:
            c = get_bz_cached(t, smi)
            if c is not None:
                out[(t, smi)] = c
            else:
                cid = bz_cid(t, smi)
                if cid not in todo:
                    write_boltz_yaml(ydir / f"{cid}.yaml", assets[t][2], smi)
                    todo[cid] = (t, smi)
        if todo:
            dt = run_boltz_batch(ydir, wdir / "boltz_out", recycles=1, steps=20, seed=29, write_pae=False)
            print(f"  [GPU WAVE {wave_tag}] {len(todo)} complexes in {dt}s ({dt/len(todo):.1f}s/complex)", flush=True)
            for cid, (t, smi) in todo.items():
                pdirs = list((wdir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
                res = {"status": "failed"}
                if pdirs:
                    af = list(pdirs[0].glob("affinity_*.json"))
                    cf = list(pdirs[0].glob("confidence_*.json"))
                    if af and cf:
                        ad, cd = json.loads(af[0].read_text()), json.loads(cf[0].read_text())
                        res = {
                            "status": "ok",
                            "iptm": float(cd["iptm"]), "ptm": float(cd["ptm"]),
                            "confidence_score": float(cd["confidence_score"]),
                            "aff_prob": float(ad["affinity_probability_binary"]),
                            "aff_val": float(ad["affinity_pred_value"]),
                        }
                cdir = bz_cache / cid
                cdir.mkdir(exist_ok=True, parents=True)
                (cdir / "boltz_outer.json").write_text(json.dumps(res, indent=2))
                out[(t, smi)] = res
        return out

    def make_snap(m_i, smi, gn, cnn, bz, ov, op_lbl, rfp):
        cp = fg.chem_profile(smi)
        _, sa = ertl_penalty(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
        pn, bn = alert_counts(smi)
        return {
            "macro": m_i, "op": op_lbl, "smi": smi, "outer": round(ov, 4),
            "vina": round(gn.get("vina", 0.0), 3),
            "cnn_score": round(cnn.get("cnn_score", 0.0), 4),
            "iptm": round(bz.get("iptm", 0.0), 4),
            "aff_prob": round(bz.get("aff_prob", 0.0), 4),
            "aff_val": round(bz.get("aff_val", 9.0), 3),
            "ref_tanimoto": round(float(DataStructs.TanimotoSimilarity(rfp, fp)), 4),
            "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
            "qed": cp["qed"], "ertl_sa": sa, "net_chg": cp["net_charge"],
            "pains_n": pn, "brenk_n": bn,
        }

    # --- STEP 1: Initialize all 18 trajectories (load done runs / ckpts or initialize starts in ONE batch) ---
    trajs = {}
    init_dock_jobs, init_cnn_jobs, init_bz_pairs = [], [], []
    need_init = []
    for label, arm, t, sid, allow_chg in ROSTER:
        rfile = WORK / f"run_{label}.json"
        if rfile.exists():
            print(f"  [SKIP DONE] {label}", flush=True)
            continue
        smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(STARTS[sid]), isomericSmiles=True)
        cfile = WORK / f"ckpt_{label}.json"
        if cfile.exists():
            ck = json.loads(cfile.read_text())
            bandit = fg.AdaptiveOpBandit(allow_charges=allow_chg)
            bandit.counts.update(ck["bandit_counts"])
            bandit.rewards.update(ck["bandit_rewards"])
            bandit.total = int(ck["bandit_total"])
            trajs[label] = {
                "label": label, "arm": arm, "target": t, "start_id": sid, "smi0": smi0,
                "allow_charges": allow_chg, "beam": [tuple(x) for x in ck["beam"]],
                "seen": set(ck["seen"]), "history": ck["history"], "bandit": bandit,
                "m_step": int(ck["last_m_step"]), "stall": int(ck["macro_stall"]),
                "raw_total": int(ck["raw_total"]), "gate_rejected": int(ck["gate_rejected"]),
            }
            print(f"  [RESUME] {label} m={ck['last_m_step']} stall={ck['macro_stall']}/{PATIENCE} best={ck['beam'][0][0]:.3f}", flush=True)
        else:
            need_init.append((label, arm, t, sid, smi0, allow_chg))
            pdb_s, sdf_s, _, _ = assets[t]
            gnc = str(WORK / "gnina_cache" / t)
            if arm != "boltz_only":
                init_dock_jobs.append((smi0, gnc, pdb_s, sdf_s))
            if arm in ("v33_charge", "v33_conv"):
                init_cnn_jobs.append((smi0, gnc, pdb_s, sdf_s))
            if arm != "vina_only":
                init_bz_pairs.append((t, smi0))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        if need_init:
            gn_init = dict(pool.map(_dock_fast, list(set(init_dock_jobs)))) if init_dock_jobs else {}
            cnn_init = dict(pool.map(_cnn_rescore, list(set(init_cnn_jobs)))) if init_cnn_jobs else {}
            bz_init = score_boltz_wave(list(set(init_bz_pairs)), "wave_000_init") if init_bz_pairs else {}
            for label, arm, t, sid, smi0, allow_chg in need_init:
                gn0 = gn_init.get(smi0, {"status": "ok", "vina": 0.0})
                cnn0 = cnn_init.get(smi0, {"status": "ok", "cnn_score": 0.0, "cnn_affinity": 0.0})
                bz0 = bz_init.get((t, smi0), {"status": "ok", "iptm": 0.0, "aff_prob": 0.0, "aff_val": 9.0})
                pen0, _ = ertl_penalty(smi0)
                if arm == "vina_only":
                    ov0 = outer_score_vina_only(gn0, pen0)
                elif arm == "boltz_only":
                    ov0 = outer_score_boltz_only(bz0, pen0)
                else:
                    ov0 = outer_score_v33(gn0, cnn0, bz0, pen0)
                bandit = fg.AdaptiveOpBandit(allow_charges=allow_chg)
                trajs[label] = {
                    "label": label, "arm": arm, "target": t, "start_id": sid, "smi0": smi0,
                    "allow_charges": allow_chg, "beam": [(ov0, smi0, gn0, cnn0, bz0)],
                    "seen": {smi0}, "history": [make_snap(0, smi0, gn0, cnn0, bz0, ov0, "Start", assets[t][3])],
                    "bandit": bandit, "m_step": 0, "stall": 0, "raw_total": 0, "gate_rejected": 0,
                }
                print(f"  [INIT {label:22s}] ({arm:10s}) outer={ov0:.3f}", flush=True)

        # --- STEP 2: Lockstep Batched Search Waves (1..MACRO_STEPS) ---
        for wave in range(1, MACRO_STEPS + 1):
            active = [tr for tr in trajs.values() if tr["stall"] < PATIENCE and tr["m_step"] < MACRO_STEPS]
            if not active:
                break
            tw = time.monotonic()
            print(f"\n=== WAVE {wave:02d}/{MACRO_STEPS} | active={len(active)} trajectories ===", flush=True)

            vina_runners = []
            boltz_only_shortlists = {}

            for tr in active:
                tr["m_step"] += 1
                m_step = tr["m_step"]
                lseed = int(hashlib.md5(tr["label"].encode()).hexdigest()[:8], 16) % 100000
                pidx = 0 if (len(tr["beam"]) == 1 or tr["stall"] == 0) else (tr["stall"] % len(tr["beam"]))
                _, in_cur, in_gn, _, _ = tr["beam"][pidx]

                if tr["arm"] == "boltz_only":
                    # Pure Boltz-2 ablation: zero Vina; draw 4 diverse gated proposals directly for Boltz-2 batch
                    rng = random.Random(202612241 + lseed + 1000 * m_step)
                    chosen_ops = tr["bandit"].select_batch(in_cur, 4, rng, max_atoms=38)
                    _, pb = alert_counts(in_cur)
                    sl, used = [], set()
                    for req_op in chosen_ops:
                        for _ in range(8):
                            tr["raw_total"] += 1
                            cand, uop, _ = fg.draw_edit_v3(in_cur, req_op, rng, allow_charges=tr["allow_charges"], max_atoms=38)
                            if cand and tr["stall"] >= 2 and rng.random() < 0.55:
                                op2 = rng.choice(tr["bandit"].ops)
                                c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=tr["allow_charges"], max_atoms=38)
                                if c2 and c2 != in_cur:
                                    cand, uop = c2, f"{uop}+{u2}"
                            if not cand or cand in tr["seen"] or cand in used:
                                continue
                            if not passes_monotonic_gate(cand, pb):
                                tr["gate_rejected"] += 1
                                continue
                            tr["seen"].add(cand)
                            used.add(cand)
                            sl.append((cand, {"status": "ok", "vina": 0.0}, uop))
                            break
                    boltz_only_shortlists[tr["label"]] = sl
                else:
                    p_in, _ = ertl_penalty(in_cur)
                    vina_runners.append({
                        "tr": tr, "lseed": lseed, "in_cur": in_cur, "in_gn": in_gn,
                        "in_val": (-0.28 * in_gn["vina"]) - (0.85 * p_in),
                        "in_stall": 0, "top_pool": {},
                    })

            # Run 10 inner Vina rounds in parallel across all Vina-using trajectories
            if vina_runners:
                for ir in range(INNER_ROUNDS):
                    flat_jobs, flat_meta = [], []
                    for ridx, r in enumerate(vina_runners):
                        tr = r["tr"]
                        rng = random.Random(202612241 + r["lseed"] + 1000 * tr["m_step"] + 31 * ir)
                        chosen_ops = tr["bandit"].select_batch(r["in_cur"], 4, rng, max_atoms=38)
                        _, pb = alert_counts(r["in_cur"])
                        props, used = [], set()
                        for req_op in chosen_ops:
                            for _ in range(5):
                                tr["raw_total"] += 1
                                cand, uop, _ = fg.draw_edit_v3(r["in_cur"], req_op, rng, allow_charges=tr["allow_charges"], max_atoms=38)
                                if cand and r["in_stall"] >= 2 and rng.random() < 0.55:
                                    op2 = rng.choice(tr["bandit"].ops)
                                    c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=tr["allow_charges"], max_atoms=38)
                                    if c2 and c2 != r["in_cur"]:
                                        cand, uop = c2, f"{uop}+{u2}"
                                if not cand or cand in tr["seen"] or cand in used:
                                    continue
                                if not passes_monotonic_gate(cand, pb):
                                    tr["gate_rejected"] += 1
                                    continue
                                props.append((cand, uop))
                                used.add(cand)
                                break
                        if not props:
                            r["in_stall"] += 1
                            continue
                        pdb_s, sdf_s, _, _ = assets[tr["target"]]
                        gnc = str(WORK / "gnina_cache" / tr["target"])
                        for cand, uop in props:
                            flat_jobs.append((cand, gnc, pdb_s, sdf_s))
                            flat_meta.append((ridx, cand, uop, pb))
                    if not flat_jobs:
                        continue
                    # Group by protein target and dock in parallel multi-SDF batches (grid computed ONCE per target!)
                    by_prot: dict[str, list[str]] = {}
                    for smi_j, _, _, _ in flat_jobs:
                        pass
                    for (ridx, cand, uop, pb), (smi_j, gnc, pdb_s, sdf_s) in zip(flat_meta, flat_jobs):
                        t_j = vina_runners[ridx]["tr"]["target"]
                        by_prot.setdefault(t_j, []).append(smi_j)
                    # Split large protein batches (e.g. brd4 with 32 ligands) into 2 chunks across 4 workers
                    batch_tasks = []
                    for t_j, smi_list in by_prot.items():
                        uniq_smis = list(dict.fromkeys(smi_list))
                        pdb_s, sdf_s, _, _ = assets[t_j]
                        gnc = str(WORK / "gnina_cache" / t_j)
                        if len(uniq_smis) > 16:
                            mid = len(uniq_smis) // 2
                            batch_tasks.append((t_j, uniq_smis[:mid], gnc, pdb_s, sdf_s, 2))
                            batch_tasks.append((t_j, uniq_smis[mid:], gnc, pdb_s, sdf_s, 2))
                        else:
                            batch_tasks.append((t_j, uniq_smis, gnc, pdb_s, sdf_s, 2))
                    dock_lookup: dict[tuple[str, str], dict] = {}
                    for task_arg, bmap in zip(batch_tasks, pool.map(_dock_batch_protein, batch_tasks)):
                        t_j = task_arg[0]
                        for smi_k, gn_v in bmap.items():
                            dock_lookup[(t_j, smi_k)] = gn_v
                    by_r: dict[int, list] = {}
                    for ridx, cand, uop, pb in flat_meta:
                        t_j = vina_runners[ridx]["tr"]["target"]
                        gn = dock_lookup.get((t_j, cand), {"status": "failed"})
                        by_r.setdefault(ridx, []).append((cand, uop, pb, gn))
                    for ridx, items in by_r.items():
                        r = vina_runners[ridx]
                        tr = r["tr"]
                        best_in, best_c, best_gn = r["in_val"], None, None
                        bm_smis = {b[1] for b in tr["beam"]}
                        for cand, uop, pb, gn in items:
                            tr["seen"].add(cand)
                            bop = uop.split("+")[0]
                            if gn.get("status") != "ok":
                                tr["bandit"].update(bop, 0.0)
                                continue
                            pc, _ = ertl_penalty(cand)
                            _, bc = alert_counts(cand)
                            bonus = 0.20 if (pb > 0 and bc == 0) else 0.0
                            sc = (-0.28 * gn["vina"]) - (0.85 * pc) + bonus
                            tr["bandit"].update(bop, max(0.0, sc - r["in_val"]) * 2.0)
                            if cand not in bm_smis:
                                r["top_pool"][cand] = (sc, gn, uop)
                            if sc > best_in + 0.005:
                                best_in, best_c, best_gn = sc, cand, gn
                        if best_c is not None:
                            r["in_cur"], r["in_gn"], r["in_val"], r["in_stall"] = best_c, best_gn, best_in, 0
                        else:
                            r["in_stall"] += 1

            # Build top-3 diverse shortlists + dispatch CNN (for v33 arms) + ONE SINGLE batched Boltz-2 GPU call!
            shortlists = dict(boltz_only_shortlists)
            cnn_jobs, cnn_keys = [], []
            bz_pairs = []

            for r in vina_runners:
                tr = r["tr"]
                ranked = sorted(r["top_pool"].items(), key=lambda kv: kv[1][0], reverse=True)
                sl, fps = [], []
                for smi_c, meta_c in ranked:
                    fp_c = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
                    if all(DataStructs.TanimotoSimilarity(fp_c, f) < 0.82 for f in fps):
                        sl.append((smi_c, meta_c[1], meta_c[2]))
                        fps.append(fp_c)
                    if len(sl) >= 3:
                        break
                shortlists[tr["label"]] = sl
                if tr["arm"] in ("v33_charge", "v33_conv"):
                    pdb_s, sdf_s, _, _ = assets[tr["target"]]
                    gnc = str(WORK / "gnina_cache" / tr["target"])
                    for smi_c, _, _ in sl:
                        cnn_jobs.append((smi_c, gnc, pdb_s, sdf_s))
                        cnn_keys.append((tr["label"], smi_c))
                        bz_pairs.append((tr["target"], smi_c))

            for lbl, sl in boltz_only_shortlists.items():
                t = trajs[lbl]["target"]
                for smi_c, _, _ in sl:
                    bz_pairs.append((t, smi_c))

            cnn_map = {}
            if cnn_jobs:
                cnn_by_prot: dict[str, list[str]] = {}
                for (lbl, smi_c), (_, gnc, pdb_s, sdf_s) in zip(cnn_keys, cnn_jobs):
                    t_c = trajs[lbl]["target"]
                    cnn_by_prot.setdefault(t_c, []).append(smi_c)
                for t_c, smi_list in cnn_by_prot.items():
                    pdb_s, sdf_s, _, _ = assets[t_c]
                    gnc = str(WORK / "gnina_cache" / t_c)
                    cmap = _cnn_batch_protein(t_c, smi_list, gnc, pdb_s, sdf_s)
                    for lbl, smi_c in cnn_keys:
                        if trajs[lbl]["target"] == t_c and smi_c in cmap:
                            cnn_map[(lbl, smi_c)] = cmap[smi_c]

            wave_num = max(tr["m_step"] for tr in active)
            bz_map = score_boltz_wave(list(set(bz_pairs)), f"wave_{wave_num:03d}") if bz_pairs else {}

            # Update beams, bandits, stalls, and atomic checkpoints
            for tr in active:
                lbl, arm, t = tr["label"], tr["arm"], tr["target"]
                prev_best = tr["beam"][0][0]
                improved, best_ent = False, None
                for smi_c, gn_c, op_c in shortlists.get(lbl, []):
                    pc, _ = ertl_penalty(smi_c)
                    cnn_c = cnn_map.get((lbl, smi_c), {"status": "ok", "cnn_score": 0.0, "cnn_affinity": 0.0})
                    bz_c = bz_map.get((t, smi_c), {"status": "ok", "iptm": 0.0, "aff_prob": 0.0, "aff_val": 9.0})
                    if arm != "vina_only" and bz_c.get("status") != "ok":
                        continue
                    if arm == "vina_only":
                        ov = outer_score_vina_only(gn_c, pc)
                    elif arm == "boltz_only":
                        ov = outer_score_boltz_only(bz_c, pc)
                    else:
                        ov = outer_score_v33(gn_c, cnn_c, bz_c, pc)
                    tr["bandit"].update(op_c.split("+")[0], max(0.0, ov - prev_best) * 4.0)
                    tr["beam"].append((ov, smi_c, gn_c, cnn_c, bz_c))
                    if ov > prev_best + 0.01 and (best_ent is None or ov > best_ent[0]):
                        improved = True
                        best_ent = (ov, smi_c, gn_c, cnn_c, bz_c, op_c)

                tr["beam"].sort(key=lambda x: x[0], reverse=True)
                nb, bfps = [], []
                for be in tr["beam"]:
                    fpe = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(be[1]), 2, nBits=2048)
                    if all(DataStructs.TanimotoSimilarity(fpe, bf) < 0.70 for bf in bfps):
                        nb.append(be); bfps.append(fpe)
                    if len(nb) >= 3:
                        break
                tr["beam"] = nb

                if improved and best_ent is not None:
                    tr["stall"] = 0
                    ov, sw, gw, cw, bw, ow = best_ent
                    st = make_snap(tr["m_step"], sw, gw, cw, bw, ov, ow, assets[t][3])
                    tr["history"].append(st)
                    print(
                        f"  [{lbl:20s} m{tr['m_step']:2d}] ACCEPT outer={ov:.3f} Vina={st['vina']:.2f} "
                        f"CNN={st['cnn_score']:.3f} ipTM={st['iptm']:.3f} AffP={st['aff_prob']:.3f} "
                        f"chg={st['net_chg']:+d} SA={st['ertl_sa']:.2f}",
                        flush=True,
                    )
                else:
                    tr["stall"] += 1

                # Checkpoint or finalize
                cfile = WORK / f"ckpt_{lbl}.json"
                if tr["stall"] >= PATIENCE or tr["m_step"] >= MACRO_STEPS:
                    res = {
                        "label": lbl, "arm": arm, "version": "stage11-runpod",
                        "target": t, "start_id": tr["start_id"],
                        "allow_charges": tr["allow_charges"],
                        "start": tr["smi0"], "end": tr["beam"][0][1],
                        "raw_total": tr["raw_total"], "gate_rejected": tr["gate_rejected"],
                        "final": tr["history"][-1], "history": tr["history"],
                    }
                    (WORK / f"run_{lbl}.json").write_text(json.dumps(res, indent=2))
                    if cfile.exists():
                        cfile.unlink()
                    print(f"  [CONVERGED {lbl}] m={tr['m_step']} best_outer={tr['beam'][0][0]:.3f}", flush=True)
                else:
                    cfile.write_text(json.dumps({
                        "last_m_step": tr["m_step"], "macro_stall": tr["stall"],
                        "beam": [list(x) for x in tr["beam"]], "seen": sorted(tr["seen"]),
                        "history": tr["history"], "raw_total": tr["raw_total"], "gate_rejected": tr["gate_rejected"],
                        "bandit_counts": tr["bandit"].counts, "bandit_rewards": tr["bandit"].rewards,
                        "bandit_total": tr["bandit"].total,
                    }))
            print(f"  [WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

        # --- STEP 3: Stage 11D Strict Held-Out Cross-Examination (ALL 18 Winners + 3 Crystals in ONE GPU Batch!) ---
        print("\n=== STAGE 11D: STRICT HELD-OUT (Boltz-2 s42 3 rec/50 steps + 2-seed GNINA + 3D Clash) ===", flush=True)
        ho_dir = WORK / "heldout_s42"
        ho_ydir = ho_dir / "yamls"
        ho_ydir.mkdir(exist_ok=True, parents=True)
        for old in ho_ydir.glob("*.yaml"):
            old.unlink()

        runs = [json.loads((WORK / f"run_{r[0]}.json").read_text()) for r in ROSTER if (WORK / f"run_{r[0]}.json").exists()]
        targets_used = sorted({r["target"] for r in runs})
        ref_cids = {}
        ho_meta = {}

        for t in targets_used:
            rm = Chem.SDMolSupplier(assets[t][1])[0]
            rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
            rcid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{rsmi}'.encode()).hexdigest()[:20]}"
            ref_cids[t] = rcid
            write_boltz_yaml(ho_ydir / f"{rcid}.yaml", assets[t][2], rsmi)
            ho_meta[rcid] = (t, rsmi)

        dock_jobs = []
        for idx, r in enumerate(runs):
            t, smi = r["target"], r["end"]
            cid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{smi}'.encode()).hexdigest()[:20]}"
            if cid not in ho_meta:
                write_boltz_yaml(ho_ydir / f"{cid}.yaml", assets[t][2], smi)
                ho_meta[cid] = (t, smi)
            dock_jobs.append((f"{idx}:{cid}", t, smi, assets[t][0], assets[t][1]))

        dt_ho = run_boltz_batch(ho_ydir, ho_dir / "boltz_out", recycles=3, steps=50, seed=42, write_pae=True)
        print(f"  [HELDOUT GPU BATCH] {len(ho_meta)} complexes (3 rec/50 steps) in {dt_ho}s", flush=True)

        gn2_map = dict(pool.map(_dock_2seed_heldout, dock_jobs))

        # Parse held-out Boltz-2 outputs
        bz_ho = {}
        for cid, (t, smi) in ho_meta.items():
            pdirs = list((ho_dir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
            if not pdirs:
                bz_ho[cid] = {"status": "failed"}
                continue
            pdir = pdirs[0]
            af = list(pdir.glob("affinity_*.json"))
            cf = list(pdir.glob("confidence_*.json"))
            pf = list(pdir.glob("pae_*.npz"))
            pdb = list(pdir.glob("*_model_0.pdb"))
            ad = json.loads(af[0].read_text()) if af else {}
            cd = json.loads(cf[0].read_text()) if cf else {}
            ipsae = compute_ipsae_from_pae(pf[0], len(assets[t][2])) if pf else 0.0
            contacts, hbonds = parse_pdb_contacts(pdb[0]) if pdb else (set(), [])
            geom = check_3d_geometry(pdb[0], smi) if pdb else {"geom_clash_pass": False}
            bz_ho[cid] = {
                "status": "ok", "ipsae_s42": ipsae,
                "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
                "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
                "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
                "contacts": sorted(contacts), "hbonds": hbonds, **geom,
            }

        ref_contacts = {t: set(bz_ho.get(ref_cids[t], {}).get("contacts", [])) for t in targets_used}

        final_rows = []
        for idx, r in enumerate(runs):
            t, smi = r["target"], r["end"]
            cid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{smi}'.encode()).hexdigest()[:20]}"
            bz = bz_ho.get(cid, {})
            gn = gn2_map.get(f"{idx}:{cid}", {})
            ch = pains_brenk_chem(smi, assets[t][1])
            cset = set(bz.get("contacts", []))
            rset = ref_contacts.get(t, set())
            jacc = round(len(cset & rset) / max(len(cset | rset), 1), 4) if rset else 0.0
            row = {
                "label": r["label"], "arm": r["arm"], "target": t, "start_id": r["start_id"],
                "allow_charges": r["allow_charges"], "smi": smi,
                **ch, **gn,
                "ipsae_s42": bz.get("ipsae_s42"), "iptm_s42": bz.get("iptm_s42"),
                "aff_prob_s42": bz.get("aff_prob_s42"), "aff_val_s42": bz.get("aff_val_s42"),
                "pocket_jaccard_vs_crystal": jacc, "n_hbonds": len(bz.get("hbonds", [])),
                "top_hbonds": bz.get("hbonds", [])[:5],
                "contacts": bz.get("contacts", []),
                "max_bond_err_A": bz.get("max_bond_err_A"),
                "n_internal_clashes": bz.get("n_internal_clashes"),
                "n_pl_vdw_clashes": bz.get("n_pl_vdw_clashes"),
                "min_pl_dist_A": bz.get("min_pl_dist_A"),
                "geom_clash_pass": bz.get("geom_clash_pass"),
            }
            final_rows.append(row)
            print(
                f"  [S11 HELDOUT] {row['label']:20s} ({row['arm']:10s}, {t}) | "
                f"ipSAE={row['ipsae_s42']} ipTM={row['iptm_s42']} AffP={row['aff_prob_s42']} "
                f"Vina={row['vina_2s_mean']} CNN={row['cnn_score_2s']} PktJ={jacc} "
                f"chg={row['net_charge']:+d} QED={row['qed']} SA={row['ertl_sa']} "
                f"3D={row['geom_clash_pass']} P+B={row['pains_brenk_ok']}",
                flush=True,
            )

        out_path = WORK / "stage11_runpod_heldout_results.json"
        out_path.write_text(json.dumps(final_rows, indent=2))
        (WORK / "STAGE11_DONE.txt").write_text(f"DONE in {time.monotonic()-t_all:.1f}s ({len(final_rows)} runs)\n")
        print(f"\n=== STAGE 11 COMPLETE in {time.monotonic()-t_all:.0f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
