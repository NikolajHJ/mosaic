"""Stage 12 (RunPod Batched Cross-Oracle Suite):
  - Stage 12A: Complete 3-Oracle Audit on ALL 18 Stage 11 winners + 3 crystals:
      * Unseen Protenix Base v1.0.0 (1 single batched GPU call, 21 complexes)
      * Complete 2-seed held-out GNINA (GPU CNN rescore, exhaustiveness=8, 0 timeouts)
  - Stage 12B: Folding-Model & Dual-Oracle Ablation (6 trajectories, m=10, zero-leakage):
      * 4x Protenix-Tiny + GNINA (BRD4 & 4ZZN x benzene & blank_c25)
      * 2x Dual-Oracle (Boltz-2 + Protenix-Tiny) + GNINA (4ZZN x benzene & blank_c25)
        -> Directly tests symmetrical cross-oracle transfer AND whether dual folding
           closes the Stage 10 4ZZN Protenix-Base gap!
  - Stage 12C: Strict 3-Oracle Held-Out on ALL 6 Stage 12B winners
      (Boltz-2 s42 3 rec/50 steps + Protenix Base v1.0.0 + 2-seed GNINA + 3D Clash + PAINS/Brenk).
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
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import full_grammar_graph_v3_patched as fg
import runpod_stage11_suite as s11

WORK12 = Path(os.environ.get("STAGE12_WORK", "/workspace/stage12"))
FIX = Path(os.environ.get("STAGE11_FIX", "/workspace/fixtures"))
GNINA = Path(os.environ.get("STAGE11_GNINA", "/workspace/gnina_wrap.sh"))
PX_PY = os.environ.get("STAGE12_PX_PY", "/workspace/env_px/bin/python")
PX_READOUT = Path(os.environ.get("STAGE12_PX_READOUT", "/workspace/protenix_readout.py"))
PX_ROOT = Path(os.environ.get("PROTENIX_ROOT_DIR", "/workspace/protenix_cache"))
STAGE11_JSON = Path(os.environ.get("STAGE12_S11_JSON", "/workspace/stage11_m4_enriched_summary.json"))

MAX_MACRO = int(os.environ.get("STAGE12_MAX_MACRO", "10"))
PATIENCE = int(os.environ.get("STAGE12_PATIENCE", "5"))
INNER_ROUNDS = int(os.environ.get("STAGE12_INNER_ROUNDS", "6"))
PX_DTYPE = os.environ.get("STAGE12_PX_DTYPE", "bf16")

ROSTER_12B = [
    ("s12_pxtiny_brd4_benz", "pxtiny", "brd4", "benzene"),
    ("s12_pxtiny_brd4_c25",  "pxtiny", "brd4", "blank_c25"),
    ("s12_pxtiny_4zzn_benz", "pxtiny", "4zzn", "benzene"),
    ("s12_pxtiny_4zzn_c25",  "pxtiny", "4zzn", "blank_c25"),
    ("s12_dual_4zzn_benz",   "dual",   "4zzn", "benzene"),
    ("s12_dual_4zzn_c25",    "dual",   "4zzn", "blank_c25"),
]


def dunbrack_ipsae(pae: np.ndarray, n_prot: int) -> float:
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


def run_protenix_batch(
    items: list[tuple[str, str, str]],  # (px_name, target, smi)
    model_name: str,
    out_dir: Path,
    *,
    cycles: int = 4,
    steps: int = 25,
    seed: int = 17,
) -> dict[str, dict]:
    """Run ONE batched Protenix call (loads checkpoint ONCE!) and return parsed metrics per px_name."""
    if not items:
        return {}
    out_dir.mkdir(exist_ok=True, parents=True)
    seqs = {}
    px_inputs = []
    seen = set()
    for name, t, smi in items:
        if name in seen:
            continue
        seen.add(name)
        if t not in seqs:
            seqs[t] = json.loads((FIX / t / "pocket.json").read_text())["protein_sequence"]
        px_inputs.append({
            "name": name,
            "sequences": [
                {"proteinChain": {"sequence": seqs[t], "count": 1}},
                {"ligand": {"ligand": smi, "count": 1}},
            ],
        })

    in_json = out_dir / "protenix_inputs.json"
    in_json.write_text(json.dumps(px_inputs, indent=2))
    env = dict(os.environ)
    env.update({
        "PROTENIX_ROOT_DIR": str(PX_ROOT),
        "LAYERNORM_TYPE": "torch",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    })
    cmd = [
        PX_PY, "-u", str(PX_READOUT), "pred",
        "-i", str(in_json), "-o", str(out_dir / "px_out"),
        "-n", model_name,
        "-s", str(seed), "-c", str(cycles), "-p", str(steps), "-e", "1",
        "--use_msa", "false", "--use_template", "false", "--use_default_params", "false",
        "--need_atom_confidence", "true",
        "--triatt_kernel", "torch", "--trimul_kernel", "torch",
        "--enable_fusion", "false", "--dtype", PX_DTYPE,
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    dt = round(time.monotonic() - t0, 1)
    print(f"  [PROTENIX {model_name}] {len(px_inputs)} complexes in {dt}s ({dt/len(px_inputs):.1f}s/complex)", flush=True)

    results = {}
    for name, t, smi in items:
        n_prot = len(seqs[t])
        pdir = out_dir / "px_out" / name / f"seed_{seed}" / "predictions"
        try:
            full_p = pdir / f"{name}_full_data_sample_0.json"
            summ_p = pdir / f"{name}_summary_confidence_sample_0.json"
            prob_p = pdir / "pocket_probabilities.npy"
            summ = json.loads(summ_p.read_text())
            full = json.loads(full_p.read_text())
            pae = np.asarray(full["token_pair_pae"], dtype=np.float64)
            frames = np.asarray(full["token_has_frame"])[:n_prot].astype(bool)
            block = pae[:n_prot, n_prot:][frames]
            ipsae_d0_2 = float((1.0 / (1.0 + (block / 2.0) ** 2)).mean(axis=1).max())
            ipsae_std = dunbrack_ipsae(pae, n_prot)
            sub = np.load(prob_p, allow_pickle=False)
            loss = -np.log(np.maximum(sub, 1e-8))
            contact_prob = round(float(sub.max(axis=0).mean()), 4)
            pocket_loss = round(float((loss.min(axis=1).mean() + loss.min()) / 2.0), 4)
            results[name] = {
                "px_status": "ok",
                "px_ipsae_d0_2A": round(ipsae_d0_2, 4),
                "px_ipsae_std": ipsae_std,
                "px_iptm": round(float(summ.get("iptm", 0.0)), 4),
                "px_ptm": round(float(summ.get("ptm", 0.0)), 4),
                "px_contact_prob": contact_prob,
                "px_pocket_loss": pocket_loss,
            }
        except Exception as e:
            results[name] = {"px_status": "failed", "px_reason": str(e)[:140]}
    return results


def dock_2seed_fast_gpu_cnn(items: list[tuple[str, str, str]]) -> dict[str, dict]:
    """2-seed held-out GNINA (exhaustiveness=8, seeds 7771 & 7772) using fast GPU CNN rescoring.
    Runs CPU Vina search (--cnn_scoring none, batched multi-SDF per protein per seed) followed by
    ONE fast GPU CNN rescore call -> 10x faster, ZERO timeouts, exact same 2-seed protocol!
    """
    cache_root = WORK12 / "gnina_2s_heldout"
    cache_root.mkdir(exist_ok=True, parents=True)
    by_prot: dict[str, list[tuple[str, str]]] = {}
    for key, t, smi in items:
        by_prot.setdefault(t, []).append((key, smi))

    out_map: dict[str, dict] = {}
    for t, pairs in by_prot.items():
        pdb_s = str(FIX / t / "protein.pdb")
        sdf_s = str(FIX / t / "reference.sdf")
        tdir = cache_root / t
        tdir.mkdir(exist_ok=True, parents=True)
        in_sdf = tdir / "in_multi.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            for key, smi in pairs:
                mh = s11._prep_3d_mol(smi, key)
                if mh is not None:
                    w.write(mh)
        per_key: dict[str, dict[str, list[float]]] = {k: {"v": [], "cs": [], "ca": []} for k, _ in pairs}
        for seed in (7771, 7772):
            dock_out = tdir / f"dock_{seed}.sdf"
            cnn_out = tdir / f"cnn_{seed}.sdf"
            # Step A: CPU Vina search (all ligands for this target in one batch, --cpu 8)
            subprocess.run([
                str(GNINA), "-r", pdb_s, "-l", str(in_sdf),
                "--autobox_ligand", sdf_s, "--autobox_add", "4",
                "--cnn_scoring", "none", "--scoring", "vina", "--no_gpu",
                "--seed", str(seed), "--cpu", "8", "--exhaustiveness", "8", "--num_modes", "1",
                "-o", str(dock_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=600)
            # Step B: GPU CNN rescoring on ALL docked poses in one ~4s batch!
            subprocess.run([
                str(GNINA), "-r", pdb_s, "-l", str(dock_out),
                "--score_only", "--cnn_scoring", "rescore",
                "-o", str(cnn_out),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
            for pose in Chem.SDMolSupplier(str(cnn_out)):
                if pose is None:
                    continue
                k = pose.GetProp("_Name").strip()
                if k in per_key:
                    per_key[k]["v"].append(float(pose.GetProp("minimizedAffinity")))
                    per_key[k]["cs"].append(float(pose.GetProp("CNNscore")))
                    per_key[k]["ca"].append(float(pose.GetProp("CNNaffinity")))
        for k, vals in per_key.items():
            if vals["v"]:
                out_map[k] = {
                    "status": "ok",
                    "vina_2s_mean": round(sum(vals["v"]) / len(vals["v"]), 3),
                    "vina_2s_best": round(min(vals["v"]), 3),
                    "cnn_score_2s": round(sum(vals["cs"]) / len(vals["cs"]), 4),
                    "cnn_aff_2s": round(sum(vals["ca"]) / len(vals["ca"]), 3),
                }
            else:
                out_map[k] = {"status": "failed"}
    return out_map


def outer_score_pxtiny(gn: dict, cnn: dict, px: dict, pen: float) -> float:
    s_v = max(0.10, -gn["vina"] - 3.5)
    s_c = max(0.05, float(cnn.get("cnn_score", 0.0)))
    s_tm = max(0.05, float(px.get("px_iptm", 0.0)))
    s_cp = max(0.02, float(px.get("px_contact_prob", 0.0)))
    s_ip = max(0.005, float(px.get("px_ipsae_d0_2A", 0.0)))
    return (
        0.24 * math.log(s_v)
        + 0.20 * math.log(s_c)
        + 0.22 * math.log(s_tm)
        + 0.20 * math.log(s_cp)
        + 0.14 * math.log(s_ip * 20.0)
        - 0.55 * pen
    )


def outer_score_dual(gn: dict, cnn: dict, bz: dict, px: dict, pen: float) -> float:
    s_v = max(0.10, -gn["vina"] - 3.5)
    s_c = max(0.05, float(cnn.get("cnn_score", 0.0)))
    s_btm = max(0.05, bz["iptm"])
    s_bap = max(0.02, bz["aff_prob"])
    s_bav = max(0.10, 3.0 - bz["aff_val"])
    s_ptm = max(0.05, float(px.get("px_iptm", 0.0)))
    s_pcp = max(0.02, float(px.get("px_contact_prob", 0.0)))
    return (
        0.16 * math.log(s_v)
        + 0.14 * math.log(s_c)
        + 0.14 * math.log(s_btm)
        + 0.16 * math.log(s_bap)
        + 0.10 * math.log(s_bav)
        + 0.16 * math.log(s_ptm)
        + 0.14 * math.log(s_pcp)
        - 0.55 * pen
    )


def run_stage_12a() -> None:
    """Stage 12A: Unseen Protenix Base v1.0.0 + Fast 2-Seed GNINA on all 18 Stage 11 winners + 3 crystals."""
    out_p = WORK12 / "stage12a_stage11_3oracle_results.json"
    if out_p.exists():
        print("[STAGE 12A] Already completed; skipping.", flush=True)
        return
    print("\n=== STAGE 12A: UNSEEN PROTENIX BASE v1.0.0 + 2-SEED GNINA ON ALL 18 STAGE 11 WINNERS ===", flush=True)
    s11_data = json.loads(STAGE11_JSON.read_text())
    s11_rows = s11_data["results"]

    px_items = []
    gn_items = []
    crys_keys = {}
    for t in ("brd4", "4zzn", "2v3d"):
        rm = Chem.SDMolSupplier(str(FIX / t / "reference.sdf"))[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        nm = f"{t}_crystal"
        crys_keys[t] = (nm, rsmi)
        px_items.append((nm, t, rsmi))

    row_keys = []
    for r in s11_rows:
        t, smi = r["target"], r["smi"]
        h = hashlib.sha256(f"s12a:{t}:{smi}".encode()).hexdigest()[:14]
        nm = f"{t}_{h}"
        row_keys.append((nm, r))
        px_items.append((nm, t, smi))
        gn_items.append((r["label"], t, smi))

    px_map = run_protenix_batch(px_items, "protenix_base_default_v1.0.0", WORK12 / "s12a_pxbase", cycles=4, steps=25, seed=17)
    t_gn = time.monotonic()
    gn_map = dock_2seed_fast_gpu_cnn(gn_items)
    print(f"  [STAGE 12A 2-SEED GNINA] {len(gn_items)} complexes done in {time.monotonic()-t_gn:.1f}s", flush=True)

    crystals_out = {}
    for t, (nm, rsmi) in crys_keys.items():
        crystals_out[t] = {**s11_data["crystals"].get(t, {}), **px_map.get(nm, {}), "smi": rsmi}
        px = px_map.get(nm, {})
        print(f"  [S12A CRYSTAL {t:4s}] px_ipTM={px.get('px_iptm')} px_ipSAE2={px.get('px_ipsae_d0_2A')} px_Cont={px.get('px_contact_prob')}", flush=True)

    merged = []
    for nm, r in row_keys:
        px = px_map.get(nm, {})
        gn = gn_map.get(r["label"], {})
        m = {**r, **gn, **px}
        merged.append(m)
        print(
            f"  [S12A] {m['label']:20s} ({m['arm']:10s},{m['target']:4s}) | "
            f"bz_ipSAE={m.get('ipsae_s42')} AffP={m.get('aff_prob_s42')} | "
            f"px_ipTM={m.get('px_iptm')} px_ipSAE2={m.get('px_ipsae_d0_2A')} px_Cont={m.get('px_contact_prob')} | "
            f"Vina2s={m.get('vina_2s_mean')} CNN2s={m.get('cnn_score_2s')}",
            flush=True,
        )

    out_p.write_text(json.dumps({"crystals": crystals_out, "results": merged}, indent=2))
    print(f"[STAGE 12A SAVED] -> {out_p}", flush=True)


def run_stage_12b_and_12c() -> None:
    """Stage 12B (6 trajectories: Protenix-Tiny vs Dual-Oracle) + Stage 12C (3-Oracle Strict Held-Out)."""
    print("\n=== STAGE 12B: PROTENIX-TINY vs DUAL-ORACLE (BOLTZ-2 + PROTENIX-TINY) ABLATION ===", flush=True)
    w12b = WORK12 / "s12b_search"
    w12b.mkdir(exist_ok=True, parents=True)
    bz_cache = w12b / "boltz_cache"
    px_cache = w12b / "pxtiny_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)
    px_cache.mkdir(exist_ok=True, parents=True)

    assets = {}
    for _, _, t, _ in ROSTER_12B:
        if t not in assets:
            td = FIX / t
            seq = json.loads((td / "pocket.json").read_text())["protein_sequence"]
            rm = Chem.SDMolSupplier(str(td / "reference.sdf"))[0]
            rfp = AllChem.GetMorganFingerprintAsBitVect(rm, 2, nBits=2048)
            assets[t] = (str(td / "protein.pdb"), str(td / "reference.sdf"), seq, rfp)
            (w12b / "gnina_cache" / t).mkdir(exist_ok=True, parents=True)

    def px_id(t: str, smi: str) -> str:
        return f"{t}_{hashlib.sha256(f'pxtiny:{t}:{smi}'.encode()).hexdigest()[:16]}"

    def score_pxtiny_wave(pairs: list[tuple[str, str]], tag: str) -> dict[tuple[str, str], dict]:
        out, todo = {}, []
        seen_ids = set()
        for t, smi in pairs:
            pid = px_id(t, smi)
            rp = px_cache / f"{pid}.json"
            if rp.exists():
                out[(t, smi)] = json.loads(rp.read_text())
            elif pid not in seen_ids:
                seen_ids.add(pid)
                todo.append((pid, t, smi))
        if todo:
            res = run_protenix_batch(todo, "protenix_tiny_default_v0.5.0", w12b / "px_waves" / tag, cycles=2, steps=15, seed=29)
            for pid, t, smi in todo:
                d = res.get(pid, {"px_status": "failed"})
                (px_cache / f"{pid}.json").write_text(json.dumps(d))
                out[(t, smi)] = d
        return out

    def score_boltz_wave(pairs: list[tuple[str, str]], tag: str) -> dict[tuple[str, str], dict]:
        out, todo = {}, {}
        wdir = w12b / "bz_waves" / tag
        ydir = wdir / "yamls"
        ydir.mkdir(exist_ok=True, parents=True)
        for old in ydir.glob("*.yaml"):
            old.unlink()
        for t, smi in pairs:
            cid = s11.bz_cid(t, smi)
            rp = bz_cache / cid / "boltz_outer.json"
            if rp.exists():
                out[(t, smi)] = json.loads(rp.read_text())
            elif cid not in todo:
                s11.write_boltz_yaml(ydir / f"{cid}.yaml", assets[t][2], smi)
                todo[cid] = (t, smi)
        if todo:
            dt = s11.run_boltz_batch(ydir, wdir / "boltz_out", recycles=1, steps=20, seed=29, write_pae=False)
            print(f"  [BOLTZ WAVE {tag}] {len(todo)} complexes in {dt}s", flush=True)
            for cid, (t, smi) in todo.items():
                pdirs = list((wdir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
                res = {"status": "failed"}
                if pdirs:
                    af, cf = list(pdirs[0].glob("affinity_*.json")), list(pdirs[0].glob("confidence_*.json"))
                    if af and cf:
                        ad, cd = json.loads(af[0].read_text()), json.loads(cf[0].read_text())
                        res = {
                            "status": "ok", "iptm": float(cd["iptm"]), "ptm": float(cd["ptm"]),
                            "confidence_score": float(cd["confidence_score"]),
                            "aff_prob": float(ad["affinity_probability_binary"]),
                            "aff_val": float(ad["affinity_pred_value"]),
                        }
                (bz_cache / cid).mkdir(exist_ok=True, parents=True)
                (bz_cache / cid / "boltz_outer.json").write_text(json.dumps(res))
                out[(t, smi)] = res
        return out

    # Initialize 6 trajectories
    trajs = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        init_by_prot: dict[str, list[str]] = {}
        init_px, init_bz = [], []
        for lbl, arm, t, sid in ROSTER_12B:
            smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(s11.STARTS[sid]), isomericSmiles=True)
            init_by_prot.setdefault(t, []).append(smi0)
            init_px.append((t, smi0))
            if arm == "dual":
                init_bz.append((t, smi0))

        gn_init = {}
        cnn_init = {}
        for t, smis in init_by_prot.items():
            pdb_s, sdf_s, _, _ = assets[t]
            gnc = str(w12b / "gnina_cache" / t)
            gn_init[t] = s11._dock_batch_protein((t, list(dict.fromkeys(smis)), gnc, pdb_s, sdf_s, 4))
            cnn_init[t] = s11._cnn_batch_protein(t, list(dict.fromkeys(smis)), gnc, pdb_s, sdf_s)
        px_init = score_pxtiny_wave(init_px, "wave_000")
        bz_init = score_boltz_wave(init_bz, "wave_000") if init_bz else {}

        for lbl, arm, t, sid in ROSTER_12B:
            smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(s11.STARTS[sid]), isomericSmiles=True)
            gn0 = gn_init[t][smi0]
            cnn0 = cnn_init[t][smi0]
            px0 = px_init[(t, smi0)]
            bz0 = bz_init.get((t, smi0), {"status": "ok", "iptm": 0.0, "aff_prob": 0.0, "aff_val": 9.0})
            pen0, _ = s11.ertl_penalty(smi0)
            ov0 = outer_score_dual(gn0, cnn0, bz0, px0, pen0) if arm == "dual" else outer_score_pxtiny(gn0, cnn0, px0, pen0)
            trajs[lbl] = {
                "label": lbl, "arm": arm, "target": t, "start_id": sid, "smi0": smi0,
                "beam": [(ov0, smi0, gn0, cnn0, bz0, px0)], "seen": {smi0},
                "history": [{"macro": 0, "smi": smi0, "outer": round(ov0, 4), "vina": round(gn0["vina"], 3),
                             "px_iptm": px0.get("px_iptm"), "px_cont": px0.get("px_contact_prob")}],
                "bandit": fg.AdaptiveOpBandit(allow_charges=False), "m_step": 0, "stall": 0,
            }
            print(f"  [INIT {lbl:22s}] outer={ov0:.3f} Vina={gn0['vina']:.2f} px_ipTM={px0.get('px_iptm')} px_Cont={px0.get('px_contact_prob')}", flush=True)

        # Lockstep waves 1..MAX_MACRO
        for wave in range(1, MAX_MACRO + 1):
            active = [tr for tr in trajs.values() if tr["stall"] < PATIENCE and tr["m_step"] < MAX_MACRO]
            if not active:
                break
            tw = time.monotonic()
            print(f"\n=== STAGE 12B WAVE {wave:02d}/{MAX_MACRO} | active={len(active)} ===", flush=True)
            runners = []
            for tr in active:
                tr["m_step"] += 1
                pidx = 0 if (len(tr["beam"]) == 1 or tr["stall"] == 0) else (tr["stall"] % len(tr["beam"]))
                _, in_cur, in_gn, _, _, _ = tr["beam"][pidx]
                p_in, _ = s11.ertl_penalty(in_cur)
                runners.append({
                    "tr": tr, "lseed": int(hashlib.md5(tr["label"].encode()).hexdigest()[:8], 16) % 100000,
                    "in_cur": in_cur, "in_gn": in_gn, "in_val": (-0.28 * in_gn["vina"]) - (0.85 * p_in),
                    "in_stall": 0, "top_pool": {},
                })

            for ir in range(INNER_ROUNDS):
                by_prot: dict[str, list[str]] = {}
                flat_meta = []
                for ridx, r in enumerate(runners):
                    tr = r["tr"]
                    rng = random.Random(202612252 + r["lseed"] + 1000 * tr["m_step"] + 31 * ir)
                    chosen_ops = tr["bandit"].select_batch(r["in_cur"], 4, rng, max_atoms=38)
                    _, pb = s11.alert_counts(r["in_cur"])
                    used = set()
                    props = []
                    for req_op in chosen_ops:
                        for _ in range(5):
                            cand, uop, _ = fg.draw_edit_v3(r["in_cur"], req_op, rng, allow_charges=False, max_atoms=38)
                            if cand and r["in_stall"] >= 2 and rng.random() < 0.55:
                                op2 = rng.choice(tr["bandit"].ops)
                                c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                                if c2 and c2 != r["in_cur"]:
                                    cand, uop = c2, f"{uop}+{u2}"
                            if not cand or cand in tr["seen"] or cand in used:
                                continue
                            if not s11.passes_monotonic_gate(cand, pb):
                                continue
                            props.append((cand, uop))
                            used.add(cand)
                            break
                    if not props:
                        r["in_stall"] += 1
                        continue
                    for cand, uop in props:
                        by_prot.setdefault(tr["target"], []).append(cand)
                        flat_meta.append((ridx, cand, uop, pb))

                if not flat_meta:
                    continue
                batch_tasks = []
                for t_j, smis in by_prot.items():
                    uniq = list(dict.fromkeys(smis))
                    pdb_s, sdf_s, _, _ = assets[t_j]
                    gnc = str(w12b / "gnina_cache" / t_j)
                    batch_tasks.append((t_j, uniq, gnc, pdb_s, sdf_s, 4))
                dock_lookup = {}
                for targ, bmap in zip(batch_tasks, pool.map(s11._dock_batch_protein, batch_tasks)):
                    for smi_k, gn_v in bmap.items():
                        dock_lookup[(targ[0], smi_k)] = gn_v
                by_r: dict[int, list] = {}
                for ridx, cand, uop, pb in flat_meta:
                    by_r.setdefault(ridx, []).append((cand, uop, pb, dock_lookup.get((runners[ridx]["tr"]["target"], cand), {"status": "failed"})))
                for ridx, items_r in by_r.items():
                    r = runners[ridx]
                    tr = r["tr"]
                    best_in, best_c, best_gn = r["in_val"], None, None
                    bm_smis = {b[1] for b in tr["beam"]}
                    for cand, uop, pb, gn in items_r:
                        tr["seen"].add(cand)
                        bop = uop.split("+")[0]
                        if gn.get("status") != "ok":
                            tr["bandit"].update(bop, 0.0)
                            continue
                        pc, _ = s11.ertl_penalty(cand)
                        _, bc = s11.alert_counts(cand)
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

            # Shortlist top-3 per trajectory -> GPU CNN + Protenix-Tiny + (Boltz-2 for dual)
            shortlists = {}
            cnn_by_prot: dict[str, list[str]] = {}
            px_pairs, bz_pairs = [], []
            for r in runners:
                tr = r["tr"]
                ranked = sorted(r["top_pool"].items(), key=lambda kv: kv[1][0], reverse=True)
                sl, fps = [], []
                for smi_c, meta_c in ranked:
                    fpc = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
                    if all(DataStructs.TanimotoSimilarity(fpc, f) < 0.82 for f in fps):
                        sl.append((smi_c, meta_c[1], meta_c[2]))
                        fps.append(fpc)
                    if len(sl) >= 3:
                        break
                shortlists[tr["label"]] = sl
                for smi_c, _, _ in sl:
                    cnn_by_prot.setdefault(tr["target"], []).append(smi_c)
                    px_pairs.append((tr["target"], smi_c))
                    if tr["arm"] == "dual":
                        bz_pairs.append((tr["target"], smi_c))

            cnn_map = {}
            for t_c, smis in cnn_by_prot.items():
                pdb_s, sdf_s, _, _ = assets[t_c]
                gnc = str(w12b / "gnina_cache" / t_c)
                cmap = s11._cnn_batch_protein(t_c, list(dict.fromkeys(smis)), gnc, pdb_s, sdf_s)
                for smi_k, cv in cmap.items():
                    cnn_map[(t_c, smi_k)] = cv
            px_map = score_pxtiny_wave(px_pairs, f"wave_{wave:03d}")
            bz_map = score_boltz_wave(bz_pairs, f"wave_{wave:03d}") if bz_pairs else {}

            for tr in active:
                lbl, arm, t = tr["label"], tr["arm"], tr["target"]
                prev_best = tr["beam"][0][0]
                improved, best_ent = False, None
                for smi_c, gn_c, op_c in shortlists.get(lbl, []):
                    pc, _ = s11.ertl_penalty(smi_c)
                    cnn_c = cnn_map.get((t, smi_c), {"cnn_score": 0.0, "cnn_affinity": 0.0})
                    px_c = px_map.get((t, smi_c), {"px_status": "failed"})
                    bz_c = bz_map.get((t, smi_c), {"status": "ok", "iptm": 0.0, "aff_prob": 0.0, "aff_val": 9.0})
                    if px_c.get("px_status") != "ok":
                        continue
                    if arm == "dual" and bz_c.get("status") != "ok":
                        continue
                    ov = outer_score_dual(gn_c, cnn_c, bz_c, px_c, pc) if arm == "dual" else outer_score_pxtiny(gn_c, cnn_c, px_c, pc)
                    tr["bandit"].update(op_c.split("+")[0], max(0.0, ov - prev_best) * 4.0)
                    tr["beam"].append((ov, smi_c, gn_c, cnn_c, bz_c, px_c))
                    if ov > prev_best + 0.01 and (best_ent is None or ov > best_ent[0]):
                        improved = True
                        best_ent = (ov, smi_c, gn_c, cnn_c, bz_c, px_c, op_c)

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
                    ov, sw, gw, cw, bw, pw, ow = best_ent
                    _, sa = s11.ertl_penalty(sw)
                    tr["history"].append({
                        "macro": tr["m_step"], "op": ow, "smi": sw, "outer": round(ov, 4),
                        "vina": round(gw["vina"], 3), "cnn": cw.get("cnn_score"),
                        "px_iptm": pw.get("px_iptm"), "px_cont": pw.get("px_contact_prob"),
                        "bz_iptm": bw.get("iptm"), "bz_affp": bw.get("aff_prob"), "sa": sa,
                    })
                    print(
                        f"  [{lbl:20s} m{tr['m_step']:2d}] ACCEPT outer={ov:.3f} Vina={gw['vina']:.2f} "
                        f"CNN={cw.get('cnn_score',0):.3f} pxTM={pw.get('px_iptm')} pxC={pw.get('px_contact_prob')} "
                        f"bzTM={bw.get('iptm',0):.3f} SA={sa:.2f}",
                        flush=True,
                    )
                else:
                    tr["stall"] += 1
            print(f"  [STAGE 12B WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

    # Save all 6 Stage 12B runs
    runs_12b = []
    for lbl, arm, t, sid in ROSTER_12B:
        tr = trajs[lbl]
        res = {
            "label": lbl, "arm": arm, "target": t, "start_id": sid,
            "start": tr["smi0"], "end": tr["beam"][0][1],
            "m_step": tr["m_step"], "best_outer": round(tr["beam"][0][0], 4),
            "history": tr["history"],
        }
        (w12b / f"run_{lbl}.json").write_text(json.dumps(res, indent=2))
        runs_12b.append(res)

    # --- STAGE 12C: STRICT 3-ORACLE HELD-OUT ON ALL 6 STAGE 12B WINNERS ---
    print("\n=== STAGE 12C: STRICT 3-ORACLE HELD-OUT (Boltz-2 s42 + Protenix Base v1.0.0 + 2-Seed GNINA + 3D Clash) ===", flush=True)
    ho_dir = WORK12 / "s12c_heldout"
    ho_ydir = ho_dir / "yamls"
    ho_ydir.mkdir(exist_ok=True, parents=True)
    for old in ho_ydir.glob("*.yaml"):
        old.unlink()

    ref_cids, ho_meta = {}, {}
    px_items, gn_items = [], []
    for t in ("brd4", "4zzn"):
        rm = Chem.SDMolSupplier(assets[t][1])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        rcid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{rsmi}'.encode()).hexdigest()[:20]}"
        ref_cids[t] = rcid
        s11.write_boltz_yaml(ho_ydir / f"{rcid}.yaml", assets[t][2], rsmi)
        ho_meta[rcid] = (t, rsmi)
        px_items.append((f"{t}_crystal", t, rsmi))

    for r in runs_12b:
        t, smi = r["target"], r["end"]
        cid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{smi}'.encode()).hexdigest()[:20]}"
        r["cid"] = cid
        r["px_name"] = f"{t}_{r['label']}"
        if cid not in ho_meta:
            s11.write_boltz_yaml(ho_ydir / f"{cid}.yaml", assets[t][2], smi)
            ho_meta[cid] = (t, smi)
        px_items.append((r["px_name"], t, smi))
        gn_items.append((r["label"], t, smi))

    dt_bz = s11.run_boltz_batch(ho_ydir, ho_dir / "boltz_out", recycles=3, steps=50, seed=42, write_pae=True)
    print(f"  [S12C BOLTZ-2 s42] {len(ho_meta)} complexes in {dt_bz}s", flush=True)
    px_map = run_protenix_batch(px_items, "protenix_base_default_v1.0.0", ho_dir / "pxbase", cycles=4, steps=25, seed=17)
    gn_map = dock_2seed_fast_gpu_cnn(gn_items)

    bz_ho = {}
    for cid, (t, smi) in ho_meta.items():
        pdirs = list((ho_dir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
        if not pdirs:
            bz_ho[cid] = {"status": "failed"}; continue
        pdir = pdirs[0]
        af, cf, pf, pdb = list(pdir.glob("affinity_*.json")), list(pdir.glob("confidence_*.json")), list(pdir.glob("pae_*.npz")), list(pdir.glob("*_model_0.pdb"))
        ad = json.loads(af[0].read_text()) if af else {}
        cd = json.loads(cf[0].read_text()) if cf else {}
        ipsae = s11.compute_ipsae_from_pae(pf[0], len(assets[t][2])) if pf else 0.0
        contacts, hbonds = s11.parse_pdb_contacts(pdb[0]) if pdb else (set(), [])
        geom = s11.check_3d_geometry(pdb[0], smi) if pdb else {"geom_clash_pass": False}
        bz_ho[cid] = {
            "status": "ok", "ipsae_s42": ipsae,
            "iptm_s42": round(float(cd.get("iptm", 0.0)), 4),
            "aff_prob_s42": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
            "aff_val_s42": round(float(ad.get("affinity_pred_value", 9.0)), 3),
            "contacts": sorted(contacts), "hbonds": hbonds, **geom,
        }
    ref_contacts = {t: set(bz_ho.get(ref_cids[t], {}).get("contacts", [])) for t in ("brd4", "4zzn")}

    rows_12c = []
    for r in runs_12b:
        t, smi, cid = r["target"], r["end"], r["cid"]
        bz = bz_ho.get(cid, {})
        px = px_map.get(r["px_name"], {})
        gn = gn_map.get(r["label"], {})
        ch = s11.pains_brenk_chem(smi, assets[t][1])
        cset, rset = set(bz.get("contacts", [])), ref_contacts[t]
        jacc = round(len(cset & rset) / max(len(cset | rset), 1), 4) if rset else 0.0
        row = {
            "label": r["label"], "arm": r["arm"], "target": t, "start_id": r["start_id"],
            "m_step": r["m_step"], "smi": smi, **ch, **gn, **px,
            "ipsae_s42": bz.get("ipsae_s42"), "iptm_s42": bz.get("iptm_s42"),
            "aff_prob_s42": bz.get("aff_prob_s42"), "aff_val_s42": bz.get("aff_val_s42"),
            "pocket_jaccard_vs_crystal": jacc, "top_hbonds": bz.get("hbonds", [])[:5],
            "max_bond_err_A": bz.get("max_bond_err_A"), "geom_clash_pass": bz.get("geom_clash_pass"),
        }
        rows_12c.append(row)
        print(
            f"  [S12C] {row['label']:20s} ({row['arm']:6s},{t:4s}) | "
            f"bz_ipSAE={row.get('ipsae_s42')} AffP={row.get('aff_prob_s42')} PktJ={jacc} | "
            f"px_ipTM={row.get('px_iptm')} px_ipSAE2={row.get('px_ipsae_d0_2A')} px_Cont={row.get('px_contact_prob')} | "
            f"Vina2s={row.get('vina_2s_mean')} CNN2s={row.get('cnn_score_2s')} | QED={row['qed']} SA={row['ertl_sa']} 3D={row['geom_clash_pass']} PB={row['pains_brenk_ok']}",
            flush=True,
        )

    out_12c = WORK12 / "stage12b_cross_oracle_heldout_results.json"
    out_12c.write_text(json.dumps({
        "crystals": {t: {**bz_ho.get(ref_cids[t], {}), **px_map.get(f"{t}_crystal", {})} for t in ("brd4", "4zzn")},
        "results": rows_12c,
    }, indent=2))
    print(f"[STAGE 12C SAVED] -> {out_12c}", flush=True)


def main():
    t0 = time.monotonic()
    WORK12.mkdir(exist_ok=True, parents=True)
    run_stage_12a()
    run_stage_12b_and_12c()
    (WORK12 / "STAGE12_DONE.txt").write_text(f"STAGE 12 DONE in {time.monotonic()-t0:.1f}s\n")
    print(f"\n=== STAGE 12 ALL COMPLETE in {time.monotonic()-t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
