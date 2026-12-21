"""Stage 9B/9D Refactored (CPU-Only on -q hpc): Wave-Batched Pure Ergodic Graph v3.3.

Zero-GPU CPU driver that advances K active v3.3 Deep-30 trajectories in lockstep:
  1. `apply` (if a completed wave's boltz_out/ exists): harvests ALL batched Boltz-2
     outputs into canonical `stage9b_v33_deep30/boltz_cache/`, updates every trajectory's
     top-3 diverse beam, adaptive operator bandit, stall counter, and atomic
     `ckpt_<label>.json` (or writes `run_<label>.json` when converged/finished).
  2. `prepare`: for every remaining active trajectory, runs ALL 10 inner Vina (--no_gpu)
     rounds + outer shortlist GNINA CNNscore (--no_gpu) in parallel across CPU cores on
     `-q hpc`, then writes ALL 3*K unique uncached candidate YAMLs into ONE single
     directory `<wave_dir>/yamls/` for a single pure-GPU `boltz predict <yaml_dir>/` call!

Algorithmically 100% faithful to `hpc_stage9b_v33_deep30_dbmol.py` (patched grammar,
monotonic RDKit PAINS+Brenk proposal gate, Ertl SA penalty, logprod outer objective,
top-3 diverse beam Tanimoto < 0.70, max_macro=30, patience=8) and 100% checkpoint-compatible
with existing `ckpt_*.json` and `boltz_cache/` files.

Usage:
  python hpc_v33_cpu_wave.py step <wave_id>      # apply previous wave (if any) + prepare <wave_id>
  python hpc_v33_cpu_wave.py apply <wave_id>     # apply <wave_id> only
  python hpc_v33_cpu_wave.py prepare <wave_id>   # prepare <wave_id> only
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, FilterCatalog

rdBase.DisableLog("rdApp.*")

WORK = Path("/work3/s224177/research_v3_20261218")
sys.path.insert(0, str(WORK))

import full_grammar_graph_v3_patched as fg
import hpc_stage3c_twotier_v32 as v32

DEST = WORK / "stage9b_v33_deep30"
WAVES_DIR = DEST / "waves"
BZ_CACHE = DEST / "boltz_cache"
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"

_PAINS_P = FilterCatalog.FilterCatalogParams()
_PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_P)

_BRENK_P = FilterCatalog.FilterCatalogParams()
_BRENK_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CAT = FilterCatalog.FilterCatalog(_BRENK_P)

# Complete remaining 10/16 zero-leakage c25/benzene v3.3 Deep-30 trajectories across all 8 targets
# PLUS 8 target-blind zero-leakage rand_viable_04 starts across all 8 targets (3 independent starts
# per protein, AND keeps GPU waves heavily batched at 30-54 YAMLs per single `boltz predict` call!).
RAND_V04 = "Oc1nc2ccccc2cc1N1CCOCC1"
ROSTER = [
    ("v33_deep30_2p15_benz", "2p15", "benzene",       "c1ccccc1"),
    ("v33_deep30_3a2i_benz", "3a2i", "benzene",       "c1ccccc1"),
    ("v33_deep30_brd4_benz", "brd4", "benzene",       "c1ccccc1"),
    ("v33_deep30_2v3d_benz", "2v3d", "benzene",       "c1ccccc1"),
    ("v33_deep30_3zme_benz", "3zme", "benzene",       "c1ccccc1"),
    ("v33_deep30_5l2m_benz", "5l2m", "benzene",       "c1ccccc1"),
    ("v33_deep30_2iok_c25",  "2iok", "blank_c25",     "C" * 25),
    ("v33_deep30_3a2i_c25",  "3a2i", "blank_c25",     "C" * 25),
    ("v33_deep30_3zme_c25",  "3zme", "blank_c25",     "C" * 25),
    ("v33_deep30_5l2m_c25",  "5l2m", "blank_c25",     "C" * 25),
    ("v33_deep30_brd4_rv4",  "brd4", "rand_viable_04", RAND_V04),
    ("v33_deep30_2iok_rv4",  "2iok", "rand_viable_04", RAND_V04),
    ("v33_deep30_2p15_rv4",  "2p15", "rand_viable_04", RAND_V04),
    ("v33_deep30_2v3d_rv4",  "2v3d", "rand_viable_04", RAND_V04),
    ("v33_deep30_3a2i_rv4",  "3a2i", "rand_viable_04", RAND_V04),
    ("v33_deep30_3zme_rv4",  "3zme", "rand_viable_04", RAND_V04),
    ("v33_deep30_4zzn_rv4",  "4zzn", "rand_viable_04", RAND_V04),
    ("v33_deep30_5l2m_rv4",  "5l2m", "rand_viable_04", RAND_V04),
]

MACRO_STEPS = 30
PATIENCE = 8
INNER_ROUNDS = 10


def alert_counts(smi: str) -> tuple[int, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 99, 99
    return len(PAINS_CAT.GetMatches(m)), len(BRENK_CAT.GetMatches(m))


def passes_monotonic_gate(cand_smi: str, parent_brenk: int) -> bool:
    p_n, b_n = alert_counts(cand_smi)
    return (p_n == 0) and (b_n <= parent_brenk)


def bz_case_id(tname: str, smi: str) -> str:
    h = hashlib.sha256(f"{tname}:{smi}".encode()).hexdigest()[:20]
    return f"{tname}_{h}"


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


def load_cached_boltz(tname: str, smi: str) -> dict | None:
    cid = bz_case_id(tname, smi)
    # Check primary Stage 9B cache first, then read-only fallback to identical seed=29 caches
    for root in (
        BZ_CACHE,
        WORK / "stage8b_pains_gate" / "boltz_cache",
        WORK / "stage7_sa_pareto" / "boltz_cache",
        WORK / "stage7_deep" / "boltz_cache",
    ):
        rp = root / cid / "boltz_outer.json"
        if rp.exists():
            try:
                d = json.loads(rp.read_text())
                if d.get("status") == "ok":
                    return d
            except Exception:
                pass
    return None


def harvest_wave_boltz(wave_dir: Path, yaml_meta: dict[str, dict]) -> dict[str, dict]:
    """Copy batched Boltz-2 predictions from wave_dir/boltz_out/ into canonical BZ_CACHE."""
    boltz_out = wave_dir / "boltz_out"
    out_map: dict[str, dict] = {}
    for cid, meta in yaml_meta.items():
        case_dir = BZ_CACHE / cid
        rpath = case_dir / "boltz_outer.json"
        pred_dirs = list(boltz_out.glob(f"boltz_results_*/predictions/{cid}"))
        if pred_dirs:
            pdir = pred_dirs[0]
            aff_f = list(pdir.glob("affinity_*.json"))
            cnf_f = list(pdir.glob("confidence_*.json"))
            if aff_f and cnf_f:
                ad = json.loads(aff_f[0].read_text())
                cd = json.loads(cnf_f[0].read_text())
                res = {
                    "status": "ok",
                    "iptm": float(cd["iptm"]),
                    "ptm": float(cd["ptm"]),
                    "confidence_score": float(cd["confidence_score"]),
                    "aff_prob": float(ad["affinity_probability_binary"]),
                    "aff_val": float(ad["affinity_pred_value"]),
                }
                case_dir.mkdir(exist_ok=True, parents=True)
                rpath.write_text(json.dumps(res, indent=2))
                out_map[cid] = res
                continue
        cached = load_cached_boltz(meta["target"], meta["smi"])
        out_map[cid] = cached if cached is not None else {"status": "failed", "reason": "missing_wave_output"}
    return out_map


def make_snap(macro_i: int, smi: str, gn: dict, cnn: dict, bz: dict, out_v: float, op_lbl: str, ref_fp) -> dict:
    cp = fg.chem_profile(smi)
    _, ertl_sa = v32.ertl_penalty(smi, max_atoms=38)
    fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
    pn, bn = alert_counts(smi)
    return {
        "macro": macro_i, "op": op_lbl, "smi": smi, "outer": round(out_v, 4),
        "vina": round(gn["vina"], 3), "cnn_score": round(cnn.get("cnn_score", 0.0), 4),
        "cnn_aff": round(cnn.get("cnn_affinity", 0.0), 3),
        "iptm": round(bz["iptm"], 4), "aff_prob": round(bz["aff_prob"], 4),
        "aff_val": round(bz["aff_val"], 3),
        "ref_tanimoto": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
        "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
        "qed": cp["qed"], "ertl_sa": ertl_sa, "logp": cp["logp"], "net_chg": cp["net_charge"],
        "pains_n": pn, "brenk_n": bn,
    }


def _cnn_worker(args: tuple[str, str, str, str]) -> tuple[str, dict]:
    smi, gn_cache_str, pdb_str, sdf_str = args
    return smi, v32.rescore_cnn_outer(smi, Path(gn_cache_str), pdb_str, sdf_str)


def target_assets(tname: str) -> tuple[str, str, str, object]:
    tdir = FIX / tname
    pdb_str, sdf_str = str(tdir / "protein.pdb"), str(tdir / "reference.sdf")
    seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
    ref_mol = Chem.SDMolSupplier(sdf_str)[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    return pdb_str, sdf_str, seq, ref_fp


def save_ckpt(label: str, state: dict) -> None:
    ckpt_file = DEST / f"ckpt_{label}.json"
    ck_tmp = DEST / f"ckpt_{label}.tmp.json"
    ck_tmp.write_text(json.dumps(state))
    ck_tmp.replace(ckpt_file)


def finalize_run(label: str, tname: str, start_id: str, smi0: str, state: dict) -> None:
    out_file = DEST / f"run_{label}.json"
    res = {
        "label": label, "version": "v3.3-deep30", "target": tname, "start_id": start_id,
        "mode": "logprod", "allow_charges": False, "start": smi0, "end": state["beam"][0][1],
        "raw_direct": state["raw_direct"], "raw_final": state["raw_final"],
        "raw_total": state["raw_total"], "gate_rejected": state["gate_rejected"],
        "elapsed_s": state["elapsed_s"],
        "final": state["history"][-1], "history": state["history"],
    }
    out_file.write_text(json.dumps(res, indent=2))
    ckpt_file = DEST / f"ckpt_{label}.json"
    if ckpt_file.exists():
        ckpt_file.unlink()
    fin = res["final"]
    print(
        f"  [DONE {label}] m={state['last_m_step']} stall={state['macro_stall']}/{PATIENCE} "
        f"outer={fin['outer']:.3f} Vina={fin['vina']:.2f} CNN={fin['cnn_score']:.3f} "
        f"ipTM={fin['iptm']:.3f} AffP={fin['aff_prob']:.3f} QED={fin['qed']:.2f} SA={fin['ertl_sa']:.2f} "
        f"alerts=({fin['pains_n']},{fin['brenk_n']})",
        flush=True,
    )


def apply_wave(wave_id: int) -> None:
    wave_dir = WAVES_DIR / f"wave_{wave_id:03d}"
    pending_path = wave_dir / "pending_wave.json"
    applied_marker = wave_dir / "applied.ok"
    if not pending_path.exists():
        print(f"[APPLY wave_{wave_id:03d}] No pending_wave.json found; skipping.", flush=True)
        return
    if applied_marker.exists():
        print(f"[APPLY wave_{wave_id:03d}] Already applied; skipping.", flush=True)
        return

    pend = json.loads(pending_path.read_text())
    bz_results = harvest_wave_boltz(wave_dir, pend["yaml_meta"])
    ok_n = sum(1 for v in bz_results.values() if v.get("status") == "ok")
    print(f"[APPLY wave_{wave_id:03d}] Harvested {ok_n}/{len(bz_results)} Boltz-2 outputs into {BZ_CACHE}", flush=True)

    roster_map = {r[0]: r for r in ROSTER}
    for label, entry in pend["trajectories"].items():
        _, tname, start_id, raw_smi0 = roster_map[label]
        smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(raw_smi0), isomericSmiles=True)
        _, _, _, ref_fp = target_assets(tname)

        if entry["kind"] == "init":
            cid0 = entry["cid"]
            bz0 = bz_results.get(cid0) or load_cached_boltz(tname, smi0)
            if not bz0 or bz0.get("status") != "ok":
                print(f"  [WARN {label}] Init Boltz-2 failed; will retry next wave.", flush=True)
                continue
            gn0, cnn0 = entry["gn0"], entry["cnn0"]
            pen0, sa0 = v32.ertl_penalty(smi0, max_atoms=38)
            out0 = v32.outer_score_v32(gn0, cnn0, bz0, pen0, "logprod")
            bandit = fg.AdaptiveOpBandit(allow_charges=False)
            state = {
                "last_m_step": 0, "macro_stall": 0,
                "beam": [[out0, smi0, gn0, cnn0, bz0]],
                "seen": [smi0],
                "history": [make_snap(0, smi0, gn0, cnn0, bz0, out0, "Start", ref_fp)],
                "raw_direct": 0, "raw_final": 0, "raw_total": 0, "gate_rejected": 0,
                "elapsed_s": entry.get("cpu_s", 0.0),
                "bandit_counts": bandit.counts, "bandit_rewards": bandit.rewards, "bandit_total": bandit.total,
            }
            save_ckpt(label, state)
            print(
                f"  [INIT {label}] outer={out0:.3f} Vina={gn0['vina']:.2f} ipTM={bz0['iptm']:.3f} SA={sa0:.2f}",
                flush=True,
            )
            continue

        # Normal macro step update
        state = entry["pre_state"]
        m_step = int(entry["m_step"])
        beam = [tuple(x) for x in state["beam"]]
        bandit = fg.AdaptiveOpBandit(allow_charges=False)
        bandit.counts.update(state["bandit_counts"])
        bandit.rewards.update(state["bandit_rewards"])
        bandit.total = int(state["bandit_total"])

        prev_best_out = beam[0][0]
        improved_top = False
        best_step_entry = None
        for cand in entry["shortlist"]:
            smi_c, gn_c, cnn_c, op_c, cid_c = cand["smi"], cand["gn"], cand["cnn"], cand["op"], cand["cid"]
            bz_c = bz_results.get(cid_c) or load_cached_boltz(tname, smi_c)
            if not bz_c or bz_c.get("status") != "ok":
                continue
            p_c, _ = v32.ertl_penalty(smi_c, max_atoms=38)
            ov = v32.outer_score_v32(gn_c, cnn_c, bz_c, p_c, "logprod")
            bandit.update(op_c.split("+")[0], max(0.0, ov - prev_best_out) * 4.0)
            beam.append((ov, smi_c, gn_c, cnn_c, bz_c))
            if ov > prev_best_out + 0.01 and (best_step_entry is None or ov > best_step_entry[0]):
                improved_top = True
                best_step_entry = (ov, smi_c, gn_c, cnn_c, bz_c, op_c)

        beam.sort(key=lambda x: x[0], reverse=True)
        new_beam, beam_fps = [], []
        for b_ent in beam:
            fp_e = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(b_ent[1]), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_e, bf) < 0.70 for bf in beam_fps):
                new_beam.append(b_ent)
                beam_fps.append(fp_e)
            if len(new_beam) >= 3:
                break
        beam = new_beam

        history = state["history"]
        macro_stall = int(state["macro_stall"])
        if improved_top and best_step_entry is not None:
            macro_stall = 0
            ov, smi_w, gn_w, cnn_w, bz_w, op_w = best_step_entry
            st = make_snap(m_step, smi_w, gn_w, cnn_w, bz_w, ov, op_w, ref_fp)
            history.append(st)
            print(
                f"  [{label} m{m_step:2d}] ACCEPT outer={ov:.3f} Vina={st['vina']:.2f} "
                f"CNN={st['cnn_score']:.3f} ipTM={st['iptm']:.3f} AffP={st['aff_prob']:.3f} "
                f"QED={st['qed']:.2f} SA={st['ertl_sa']:.2f} alerts=({st['pains_n']},{st['brenk_n']})",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/{PATIENCE} (best={beam[0][0]:.3f})", flush=True)

        new_state = {
            "last_m_step": m_step, "macro_stall": macro_stall,
            "beam": [list(x) for x in beam],
            "seen": state["seen"],
            "history": history,
            "raw_direct": state["raw_direct"], "raw_final": state["raw_final"],
            "raw_total": state["raw_total"], "gate_rejected": state["gate_rejected"],
            "elapsed_s": round(float(state["elapsed_s"]), 1),
            "bandit_counts": bandit.counts, "bandit_rewards": bandit.rewards, "bandit_total": bandit.total,
        }
        if macro_stall >= PATIENCE or m_step >= MACRO_STEPS:
            finalize_run(label, tname, start_id, smi0, new_state)
        else:
            save_ckpt(label, new_state)

    applied_marker.write_text(f"APPLIED wave_{wave_id:03d} ok={ok_n}/{len(bz_results)}\n")


def prepare_wave(wave_id: int) -> int:
    t0 = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    BZ_CACHE.mkdir(exist_ok=True, parents=True)
    wave_dir = WAVES_DIR / f"wave_{wave_id:03d}"
    yaml_dir = wave_dir / "yamls"
    yaml_dir.mkdir(exist_ok=True, parents=True)
    for old in yaml_dir.glob("*.yaml"):
        old.unlink()

    # Reserve 2 cores per GNINA worker -> n_workers = max(1, LSB_DJOB_NUMPROC // 2)
    ncpu = int(os.environ.get("LSB_DJOB_NUMPROC", "8"))
    n_workers = max(1, ncpu // 2)
    print(f"[PREPARE wave_{wave_id:03d}] CPU cores={ncpu} -> {n_workers} parallel GNINA workers (2 cores each)", flush=True)

    assets_cache = {}
    for _, tname, _, _ in ROSTER:
        if tname not in assets_cache:
            assets_cache[tname] = target_assets(tname)
            (DEST / "gnina_cache" / tname).mkdir(exist_ok=True, parents=True)

    pending_trajs = {}
    yaml_meta: dict[str, dict] = {}
    active_states = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # Step 1: Load existing checkpoints OR initialize unstarted trajectories
        init_dock_jobs = []
        need_init = []
        for label, tname, start_id, raw_smi0 in ROSTER:
            if (DEST / f"run_{label}.json").exists():
                continue
            ckpt_file = DEST / f"ckpt_{label}.json"
            smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(raw_smi0), isomericSmiles=True)
            pdb_str, sdf_str, seq, ref_fp = assets_cache[tname]
            gn_cache = DEST / "gnina_cache" / tname

            if ckpt_file.exists():
                ck = json.loads(ckpt_file.read_text())
                if int(ck["macro_stall"]) >= PATIENCE or int(ck["last_m_step"]) >= MACRO_STEPS:
                    finalize_run(label, tname, start_id, smi0, ck)
                    continue
                active_states.append((label, tname, start_id, smi0, ck))
            else:
                need_init.append((label, tname, start_id, smi0))
                init_dock_jobs.append((smi0, str(gn_cache), pdb_str, sdf_str))

        if need_init:
            gn0_list = list(pool.map(v32._dock_fast, init_dock_jobs))
            cnn0_jobs = [
                (smi0, str(DEST / "gnina_cache" / tname), assets_cache[tname][0], assets_cache[tname][1])
                for (_, tname, _, smi0) in need_init
            ]
            cnn0_list = list(pool.map(_cnn_worker, cnn0_jobs))

            for (label, tname, start_id, smi0), (_, gn0), (_, cnn0) in zip(need_init, gn0_list, cnn0_list):
                pdb_str, sdf_str, seq, ref_fp = assets_cache[tname]
                bz0 = load_cached_boltz(tname, smi0)
                if bz0 is not None:
                    # Start Boltz-2 already cached -> initialize ckpt m=0 immediately & run m=1 in this wave!
                    pen0, sa0 = v32.ertl_penalty(smi0, max_atoms=38)
                    out0 = v32.outer_score_v32(gn0, cnn0, bz0, pen0, "logprod")
                    bandit = fg.AdaptiveOpBandit(allow_charges=False)
                    ck = {
                        "last_m_step": 0, "macro_stall": 0,
                        "beam": [[out0, smi0, gn0, cnn0, bz0]],
                        "seen": [smi0],
                        "history": [make_snap(0, smi0, gn0, cnn0, bz0, out0, "Start", ref_fp)],
                        "raw_direct": 0, "raw_final": 0, "raw_total": 0, "gate_rejected": 0,
                        "elapsed_s": 0.0,
                        "bandit_counts": bandit.counts, "bandit_rewards": bandit.rewards, "bandit_total": bandit.total,
                    }
                    save_ckpt(label, ck)
                    active_states.append((label, tname, start_id, smi0, ck))
                    print(f"  [INIT CACHED {label}] outer={out0:.3f} Vina={gn0['vina']:.2f} SA={sa0:.2f} -> advancing m=1 now", flush=True)
                else:
                    cid0 = bz_case_id(tname, smi0)
                    if cid0 not in yaml_meta:
                        write_boltz_yaml(yaml_dir / f"{cid0}.yaml", seq, smi0)
                        yaml_meta[cid0] = {"target": tname, "smi": smi0}
                    pending_trajs[label] = {
                        "kind": "init", "cid": cid0, "gn0": gn0, "cnn0": cnn0, "cpu_s": 5.0,
                    }
                    print(f"  [INIT QUEUED {label}] start YAML {cid0} queued for GPU wave", flush=True)

        # Step 2: Run 10 inner Vina rounds in lockstep across ALL active trajectories simultaneously!
        # Flattening all K * 4 GNINA dockings per inner round keeps all CPU cores 100% busy.
        runners = []
        for label, tname, start_id, smi0, ck in active_states:
            beam = [tuple(x) for x in ck["beam"]]
            macro_stall = int(ck["macro_stall"])
            m_step = int(ck["last_m_step"]) + 1
            parent_idx = 0 if (len(beam) == 1 or macro_stall == 0) else (macro_stall % len(beam))
            _, in_cur, in_gn, _, _ = beam[parent_idx]
            p_in, _ = v32.ertl_penalty(in_cur, max_atoms=38)
            in_val = (-0.28 * in_gn["vina"]) - (0.85 * p_in)
            bandit = fg.AdaptiveOpBandit(allow_charges=False)
            if "bandit_counts" in ck:
                bandit.counts.update(ck["bandit_counts"])
                bandit.rewards.update(ck["bandit_rewards"])
                bandit.total = int(ck.get("bandit_total", bandit.total))
            runners.append({
                "label": label, "tname": tname, "start_id": start_id, "smi0": smi0,
                "m_step": m_step, "macro_stall": macro_stall, "beam": beam,
                "seen": set(ck["seen"]), "history": ck["history"], "bandit": bandit,
                "raw_direct": int(ck.get("raw_direct", 0)), "raw_final": int(ck.get("raw_final", 0)),
                "raw_total": int(ck.get("raw_total", 0)), "gate_rejected": int(ck.get("gate_rejected", 0)),
                "prior_elapsed": float(ck.get("elapsed_s", 0.0)),
                "label_seed": int(hashlib.md5(label.encode()).hexdigest()[:8], 16) % 100000,
                "in_cur": in_cur, "in_gn": in_gn, "in_val": in_val,
                "in_stall": 0, "top_pool": {},
            })

        if runners:
            print(f"[PREPARE wave_{wave_id:03d}] Running {INNER_ROUNDS} inner Vina rounds across {len(runners)} trajectories...", flush=True)
            for ir in range(INNER_ROUNDS):
                flat_jobs = []
                flat_meta = []
                for ridx, r in enumerate(runners):
                    rng = random.Random(202612233 + r["label_seed"] + 1000 * r["m_step"] + 31 * ir)
                    chosen_ops = r["bandit"].select_batch(r["in_cur"], 4, rng, max_atoms=38)
                    _, parent_brenk = alert_counts(r["in_cur"])
                    used_set = set()
                    props = []
                    for req_op in chosen_ops:
                        cand_found = None
                        for _attempt in range(5):
                            r["raw_total"] += 1
                            cand, used_op, ok = fg.draw_edit_v3(r["in_cur"], req_op, rng, allow_charges=False, max_atoms=38)
                            if ok:
                                r["raw_direct"] += 1
                            if cand:
                                r["raw_final"] += 1
                            if cand and r["in_stall"] >= 2 and rng.random() < 0.55:
                                op2 = rng.choice(r["bandit"].ops)
                                c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                                if c2 and c2 != r["in_cur"]:
                                    cand, used_op = c2, f"{used_op}+{u2}"
                            if not cand or cand in r["seen"] or cand in used_set:
                                continue
                            if not passes_monotonic_gate(cand, parent_brenk):
                                r["gate_rejected"] += 1
                                continue
                            cand_found = (cand, used_op)
                            break
                        if cand_found is not None:
                            props.append(cand_found)
                            used_set.add(cand_found[0])
                    if not props:
                        r["in_stall"] += 1
                        continue
                    pdb_str, sdf_str, _, _ = assets_cache[r["tname"]]
                    gn_cache = DEST / "gnina_cache" / r["tname"]
                    for cand, used_op in props:
                        flat_jobs.append((cand, str(gn_cache), pdb_str, sdf_str))
                        flat_meta.append((ridx, cand, used_op, parent_brenk))

                if not flat_jobs:
                    continue
                dock_outs = list(pool.map(v32._dock_fast, flat_jobs))
                by_runner: dict[int, list] = {}
                for (ridx, cand, used_op, parent_brenk), (_, gn) in zip(flat_meta, dock_outs):
                    by_runner.setdefault(ridx, []).append((cand, used_op, parent_brenk, gn))

                for ridx, items in by_runner.items():
                    r = runners[ridx]
                    best_in, best_c, best_gn = r["in_val"], None, None
                    beam_smis = {b[1] for b in r["beam"]}
                    for cand, used_op, parent_brenk, gn in items:
                        r["seen"].add(cand)
                        base_op = used_op.split("+")[0]
                        if gn.get("status") != "ok":
                            r["bandit"].update(base_op, 0.0)
                            continue
                        p_c, _ = v32.ertl_penalty(cand, max_atoms=38)
                        _, b_c = alert_counts(cand)
                        clean_bonus = 0.20 if (parent_brenk > 0 and b_c == 0) else 0.0
                        sc = (-0.28 * gn["vina"]) - (0.85 * p_c) + clean_bonus
                        r["bandit"].update(base_op, max(0.0, sc - r["in_val"]) * 2.0)
                        if cand not in beam_smis:
                            r["top_pool"][cand] = (sc, gn, used_op)
                        if sc > best_in + 0.005:
                            best_in, best_c, best_gn = sc, cand, gn
                    if best_c is not None:
                        r["in_cur"], r["in_gn"], r["in_val"], r["in_stall"] = best_c, best_gn, best_in, 0
                    else:
                        r["in_stall"] += 1

                if (ir + 1) in (5, INNER_ROUNDS):
                    print(f"  [inner {ir+1:2d}/{INNER_ROUNDS}] docked {len(flat_jobs)} poses ({time.monotonic()-t0:.0f}s)", flush=True)

            # Step 3: Build top-3 diverse shortlist per trajectory & run GNINA CNNscore (--no_gpu) in parallel!
            cnn_jobs = []
            cnn_keys = []
            shortlists_raw = {}
            for r in runners:
                ranked = sorted(r["top_pool"].items(), key=lambda kv: kv[1][0], reverse=True)
                shortlist, short_fps = [], []
                for smi_c, meta_c in ranked:
                    fp_c = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
                    if all(DataStructs.TanimotoSimilarity(fp_c, f) < 0.82 for f in short_fps):
                        shortlist.append((smi_c, meta_c[1], meta_c[2]))
                        short_fps.append(fp_c)
                    if len(shortlist) >= 3:
                        break
                shortlists_raw[r["label"]] = shortlist
                pdb_str, sdf_str, _, _ = assets_cache[r["tname"]]
                gn_cache = DEST / "gnina_cache" / r["tname"]
                for smi_c, _, _ in shortlist:
                    cnn_jobs.append((smi_c, str(gn_cache), pdb_str, sdf_str))
                    cnn_keys.append((r["label"], smi_c))

            cnn_map = {}
            if cnn_jobs:
                print(f"[PREPARE wave_{wave_id:03d}] Running {len(cnn_jobs)} shortlist GNINA CNN rescorings (--no_gpu)...", flush=True)
                for (lbl, smi_c), (_, cnn_res) in zip(cnn_keys, pool.map(_cnn_worker, cnn_jobs)):
                    cnn_map[(lbl, smi_c)] = cnn_res

            # Step 4: Emit ALL uncached candidate YAMLs into ONE directory for a single batched GPU job!
            dt_per_traj = round((time.monotonic() - t0) / max(len(runners), 1), 1)
            for r in runners:
                lbl, tname = r["label"], r["tname"]
                _, _, seq, _ = assets_cache[tname]
                sl_entries = []
                for smi_c, gn_c, op_c in shortlists_raw[lbl]:
                    cid_c = bz_case_id(tname, smi_c)
                    if load_cached_boltz(tname, smi_c) is None and cid_c not in yaml_meta:
                        write_boltz_yaml(yaml_dir / f"{cid_c}.yaml", seq, smi_c)
                        yaml_meta[cid_c] = {"target": tname, "smi": smi_c}
                    sl_entries.append({
                        "smi": smi_c, "gn": gn_c, "cnn": cnn_map.get((lbl, smi_c), {"cnn_score": 0.0, "cnn_affinity": 0.0}),
                        "op": op_c, "cid": cid_c,
                    })
                pending_trajs[lbl] = {
                    "kind": "macro",
                    "m_step": r["m_step"],
                    "shortlist": sl_entries,
                    "pre_state": {
                        "last_m_step": r["m_step"] - 1,
                        "macro_stall": r["macro_stall"],
                        "beam": [list(x) for x in r["beam"]],
                        "seen": sorted(r["seen"]),
                        "history": r["history"],
                        "raw_direct": r["raw_direct"], "raw_final": r["raw_final"],
                        "raw_total": r["raw_total"], "gate_rejected": r["gate_rejected"],
                        "elapsed_s": round(r["prior_elapsed"] + dt_per_traj, 1),
                        "bandit_counts": r["bandit"].counts,
                        "bandit_rewards": r["bandit"].rewards,
                        "bandit_total": r["bandit"].total,
                    },
                }

    pend_out = {
        "wave_id": wave_id,
        "n_active": len(pending_trajs),
        "n_gpu_yamls": len(yaml_meta),
        "yaml_meta": yaml_meta,
        "trajectories": pending_trajs,
        "cpu_elapsed_s": round(time.monotonic() - t0, 1),
    }
    (wave_dir / "pending_wave.json").write_text(json.dumps(pend_out))
    print(
        f"[PREPARE wave_{wave_id:03d} DONE] active={len(pending_trajs)} | "
        f"uncached_gpu_yamls={len(yaml_meta)} -> {yaml_dir} | cpu_time={pend_out['cpu_elapsed_s']}s",
        flush=True,
    )
    return len(yaml_meta)


def main():
    cmd = sys.argv[1]
    wave_id = int(sys.argv[2])
    if cmd == "apply":
        apply_wave(wave_id)
    elif cmd == "prepare":
        prepare_wave(wave_id)
    elif cmd == "step":
        if wave_id > 1:
            apply_wave(wave_id - 1)
        prepare_wave(wave_id)
    else:
        raise SystemExit(f"Unknown command {cmd}; use apply|prepare|step <wave_id>")


if __name__ == "__main__":
    main()
