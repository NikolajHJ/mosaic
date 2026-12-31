"""High-Utilization CPU/GPU-Decoupled Multi-Oracle Active Search & Evaluation Pipeline (v4.19).

Eliminates ALL GPU starvation on DTU HPC by separating every wave of a multi-run campaign
(e.g. K = 4-8 (target, arm, seed) runs -> B = 48-96 molecules per wave!) into strict stages:

  Active Search (per wave W):
    1. `--stage cpu_propose_prep --wave W` (`-q hpc`, 8 CPUs):
       - Runs GP surrogate fitting + MedChem-BRICS proposals in parallel across all K runs.
       - Pre-stages ALL model inputs strictly on CPU:
           * Boltz-2: writes YAMLs + runs deterministic `boltz.main.process_inputs(..., preprocessing_threads=8)`
             so GPU `boltz predict` (without `--override`, `--num_workers 4`) skips 100% of RDKit/MSA prep!
           * Protenix-Base: writes `protenix_inputs.json`.
           * OpenFold3: copies real `colabfold_main.a3m` files + writes `queries.json`.
           * Chai-1: runs `make_all_atom_feature_context(esm_device=cpu)` with per-sequence memoized ESM-2
             and serializes `.ctx.pt` files (requires `--chai-prep` under the `chai1` Python env).
    2. `--stage gpu_boltz2 --wave W` (single-model GPU job, e.g. `gpuv100`):
       - Loads Boltz-2 ONCE for all B = 48-96 complexes, `--num_workers 4`, ZERO PDB/MMFF94 parsing.
    3. `--stage gpu_protenix --wave W` (single-model GPU job, e.g. `gpuv100`):
       - Loads Protenix-Base ONCE for all B = 48-96 complexes, `V4_PX_WORKERS=4`, ZERO gemmi/PAE parsing.
    4. `--stage gpu_openfold3 --wave W` (single-model GPU job, e.g. `gpuv100` / `gpul40s`):
       - Loads OpenFold3 ONCE for all B = 48-96 complexes, `data_module_args.num_workers: 4`, ZERO audit.
    5. `--stage gpu_chai1 --wave W` (single-model GPU job, `gpul40s` / `gpua100`, `chai1` env):
       - Loads all 6 Chai-1 TorchScript modules ONCE, prefetches `.ctx.pt` asynchronously, ZERO CPU prep.
    6. `--stage cpu_parse_update --wave W` (`-q hpc`, 8 CPUs):
       - Parallel 8-worker PAE `pocket_ipSAE`, gemmi normalization, PoseBusters `PB75`, `MMFF94 ΔE`,
         cache population (100% compatible with `oracles_v4` / `oracles_extra_v4` shared_cache!),
         multi-oracle score fusion, and atomic `search_progress_v415.json` updates for every run.

  Batched High-Fidelity Evaluation (across ALL K runs at once -> B = 24-96 complexes per model):
    - `--stage eval_cpu_prep` (`boltz` env) + optional `--stage eval_chai_prep` (`chai1` env)
    - `--stage eval_gpu_boltz2` (both HF seeds 42 & 101 in ONE single-load Boltz-2 batch!),
      `--stage eval_gpu_protenix`, `--stage eval_gpu_openfold3`, `--stage eval_gpu_chai1`
    - `--stage eval_cpu_finalize` (`-q hpc`, 8 CPUs): parses all 4 models, runs rigid + co-folded
      GNINA, computes all 6 pairwise 4-way 3D RMSDs, and writes `phase22_v415_final.json` per run!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# ---------------------------------------------------------------------------
# Deterministic Cache-Key Helpers (100% Identical to oracles_v4 / oracles_extra_v4)
# ---------------------------------------------------------------------------

def bz_cache_id(target: str, smi: str, use_pkt: bool, use_tpl: bool, has_msa: bool, recycles: int, steps: int, seed: int) -> str:
    msa_prefix = "msa_" if has_msa else ""
    tpl_prefix = "tpl_" if use_tpl else ""
    mode_tag = (
        f"{msa_prefix}{tpl_prefix}pkt6_r{recycles}_s{steps}_sd{seed}"
        if use_pkt else
        f"{msa_prefix}{tpl_prefix}blind_r{recycles}_s{steps}_sd{seed}"
    )
    return f"{target}_{'m' if has_msa else ''}{'t' if use_tpl else ''}{'p' if use_pkt else 'b'}_{hashlib.sha256(f'{mode_tag}:{target}:{smi}'.encode()).hexdigest()[:16]}"


def px_cache_ids(target: str, smi: str, model_name: str, cycles: int, steps: int, seed: int, has_msa: bool) -> tuple[str, str]:
    msa_tag = ":msa" if has_msa else ""
    h = hashlib.sha256(f"{model_name}:c{cycles}:s{steps}:sd{seed}{msa_tag}:{target}:{smi}".encode()).hexdigest()[:14]
    px_nm = f"{target}_{h}"
    cid = f"{model_name}{'_msa' if has_msa else ''}_{px_nm}"
    return px_nm, cid


def of3_cache_id(target: str, smi: str, recycles: int, steps: int, seed: int, has_msa: bool) -> str:
    tag = f"of3_ob:r{recycles}:s{steps}:sd{seed}:{'msa' if has_msa else 'nomsa'}:{target}:{smi}"
    return f"{target}_{'m' if has_msa else 's'}_{hashlib.sha256(tag.encode()).hexdigest()[:14]}"


def chai_cache_id(target: str, smi: str, recycles: int, steps: int, seed: int, has_msa: bool) -> str:
    tag = f"chai1:r{recycles}:s{steps}:sd{seed}:{'msa' if has_msa else 'nomsa'}:{target}:{smi}"
    return f"{target}_{'m' if has_msa else 's'}_{hashlib.sha256(tag.encode()).hexdigest()[:14]}"


def _load_campaign(campaign_dir: Path) -> dict:
    spec_p = campaign_dir / "campaign_spec.json"
    if not spec_p.exists():
        raise FileNotFoundError(f"Missing {spec_p}")
    return json.loads(spec_p.read_text())


def _load_run_state(run_entry: dict, arm_specs: dict) -> dict:
    rd = Path(run_entry["run_dir"])
    t = run_entry["target"]
    arm = run_entry["arm"]
    prog_p = rd / "search_progress_v415.json"
    k = f"{t}:{arm}"
    if prog_p.exists():
        existing = json.loads(prog_p.read_text())
        if k in existing:
            st = existing[k]
            st["seen"] = {e["smi"] for e in st.get("evaluated", [])}
            st["seen_blind"] = {e["smi"] for e in st.get("evaluated", []) if not e.get("used_pkt", False)}
            return st
    return {
        "target": t,
        "arm": arm,
        "active_oracles": arm_specs[arm]["oracles"],
        "unseen_judges": arm_specs[arm]["unseen_judges"],
        "need_pkt_w1": False,
        "evaluated": [],
        "seen": set(),
        "seen_blind": set(),
        "pkt_shift_delta": 0.0,
        "wave_stats": [],
    }


def _save_run_state(run_entry: dict, st: dict) -> None:
    rd = Path(run_entry["run_dir"])
    rd.mkdir(parents=True, exist_ok=True)
    prog_p = rd / "search_progress_v415.json"
    data = json.loads(prog_p.read_text()) if prog_p.exists() else {}
    k = f"{run_entry['target']}:{run_entry['arm']}"
    data[k] = {fk: fv for fk, fv in st.items() if fk not in ("seen", "seen_blind")}
    tmp = prog_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(prog_p)


# ---------------------------------------------------------------------------
# CPU Preprocessing Helpers (Boltz-2, Protenix, OpenFold3, Chai-1)
# ---------------------------------------------------------------------------

def _preproc_boltz_on_cpu(
    ydir: Path,
    boltz_out: Path,
    boltz_cache: Path,
    seed: int,
    threads: int = 8,
) -> None:
    """Run Boltz-2 `process_inputs` strictly on CPU with deterministic ETKDG seeding."""
    yamls = sorted(ydir.glob("*.yaml"))
    if not yamls:
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from boltz.main import check_inputs, process_inputs

    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    _orig_embed = AllChem.EmbedMolecule

    def _embed_seeded(mol, *a, **kw):
        if a and hasattr(a[0], "randomSeed"):
            opts = a[0]
            opts.randomSeed = int(seed) + int(bool(getattr(opts, "useRandomCoords", False)))
            return _orig_embed(mol, *a, **kw)
        kw["randomSeed"] = int(seed) + int(bool(kw.get("useRandomCoords", False)))
        return _orig_embed(mol, *a, **kw)

    out_dir = boltz_out / f"boltz_results_{ydir.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with patch.object(AllChem, "Descriptors", Descriptors, create=True), patch.object(
        AllChem, "EmbedMolecule", _embed_seeded
    ):
        data = check_inputs(ydir)
        process_inputs(
            data=data,
            out_dir=out_dir,
            ccd_path=boltz_cache / "ccd.pkl",
            mol_dir=boltz_cache / "mols",
            msa_server_url="",
            msa_pairing_strategy="greedy",
            max_msa_seqs=8192,
            use_msa_server=False,
            boltz2=True,
            preprocessing_threads=max(1, int(threads)),
        )
    n_rec = len(list((out_dir / "processed" / "records").glob("*.json")))
    print(f"  [CPU BOLTZ PREP] Processed {n_rec}/{len(yamls)} YAMLs into {out_dir / 'processed'} in {time.monotonic() - t0:.1f}s", flush=True)
    if n_rec == 0:
        raise RuntimeError(f"Boltz CPU preprocessing produced 0/{len(yamls)} records in {out_dir / 'processed' / 'records'}!")


def _stage_chai_cpu_prep(chai_tasks: list[dict], chai_dir: Path) -> None:
    """Serialize Chai-1 `AllAtomFeatureContext` `.ctx.pt` files on CPU with memoized ESM-2."""
    if not chai_tasks:
        return
    import torch
    import chai_lab.chai1 as chai1
    import chai_lab.data.dataset.embeddings.esm as chai_esm

    ctx_dir = chai_dir / "precomp_ctx"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir = chai_dir / "fastas"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    esm_cache: dict[str, object] = {}
    orig_esm_fn = chai_esm._get_esm_contexts_for_sequences

    def _cached_esm(prot_sequences, device):
        missing = [s for s in prot_sequences if s not in esm_cache]
        if missing:
            t_e = time.monotonic()
            fresh = orig_esm_fn(prot_sequences=set(missing), device=device)
            esm_cache.update(fresh)
            print(f"  [CPU CHAI ESM-2] Computed {len(missing)} seq(s) on CPU in {time.monotonic() - t_e:.1f}s", flush=True)
        return {s: esm_cache[s] for s in prot_sequences}

    chai_esm._get_esm_contexts_for_sequences = _cached_esm

    t_all = time.monotonic()
    n_built = 0
    for idx, t in enumerate(chai_tasks, 1):
        cid = t["cid"]
        ctx_p = ctx_dir / f"{cid}.ctx.pt"
        if ctx_p.exists() and ctx_p.stat().st_size > 1000:
            continue
        t0 = time.monotonic()
        fasta_p = fasta_dir / f"{cid}.fasta"
        fasta_p.write_text(f">protein|name=A\n{t['sequence']}\n>ligand|name=B\n{t['smi']}\n")
        tmp_out = chai_dir / "prep_tmp" / cid
        tmp_out.mkdir(parents=True, exist_ok=True)
        msa_d = Path(t["msa_dir"]) if t.get("msa_dir") else None
        ctx = chai1.make_all_atom_feature_context(
            fasta_file=fasta_p,
            output_dir=tmp_out,
            use_esm_embeddings=True,
            use_msa_server=False,
            msa_directory=msa_d,
            use_templates_server=False,
            esm_device=torch.device("cpu"),
        )
        tmp_pt = ctx_p.with_suffix(".tmp")
        torch.save(ctx, tmp_pt)
        tmp_pt.replace(ctx_p)
        n_built += 1
        if idx <= 3 or idx % 8 == 0 or idx == len(chai_tasks):
            print(f"  [CPU CHAI PREP {idx}/{len(chai_tasks)} {cid}] {time.monotonic() - t0:.1f}s", flush=True)
    print(f"  [CPU CHAI PREP DONE] Built {n_built}/{len(chai_tasks)} contexts in {time.monotonic() - t_all:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: CPU Propose & Prep (Active Search Wave W)
# ---------------------------------------------------------------------------

_G_LIB_V5: tuple[list[str], object] | None = None
_G_LIB_V51: tuple[list[str], object] | None = None
_G_LIB_V52: tuple[list[str], object] | None = None


def _propose_v50_worker(task: tuple) -> tuple:
    import random
    import clean_v5 as c5
    import run_phase22_multioracle_search as p22

    t, arm, wave, evals, seen, run_seed, lib_override = task
    is_v51 = arm.startswith("v51_")
    is_v52 = arm.startswith("v52_")
    is_v53 = arm.startswith("v53_")
    if lib_override is not None:
        lib_smis, lib_fp = lib_override
    elif is_v52 or is_v53:
        lib_smis, lib_fp = _G_LIB_V52
    elif is_v51:
        lib_smis, lib_fp = _G_LIB_V51
    else:
        lib_smis, lib_fp = _G_LIB_V5
    orcs = p22.ARM_SPECS[arm]["oracles"]
    arm_hash = int(hashlib.sha256(f"{arm[:3]}:{t}:{arm}".encode()).hexdigest()[:8], 16) % 99991
    rng = random.Random(900001 * (wave + 1) + 10007 * int(run_seed) + arm_hash)
    if is_v53:
        batch, loo_r2 = c5.propose_wave_v5(
            evals, orcs, lib_smis, lib_fp, seen, wave, int(run_seed), rng,
            n_generations=3, n_brics_per_gen=250, qed_power=0.0,
            max_ro5_viol=0, max_arom_rings=3, min_qed=0.60,
            only_56_rings=True, balanced_5050_brics=True,
            enable_replace_subst=True, interleave_parents=True,
            n_global_lib=3, beta_local_range=(0.25, 2.0), beta_in_gen=1.0,
        )
    elif is_v52:
        batch, loo_r2 = c5.propose_wave_v5(
            evals, orcs, lib_smis, lib_fp, seen, wave, int(run_seed), rng,
            n_generations=1, n_brics_per_gen=500, qed_power=0.0,
            max_ro5_viol=0, max_arom_rings=3, min_qed=0.60,
            only_56_rings=True, simple_uniform_brics=True,
        )
    elif is_v51:
        batch, loo_r2 = c5.propose_wave_v5(
            evals, orcs, lib_smis, lib_fp, seen, wave, int(run_seed), rng,
            n_generations=1, n_brics_per_gen=500, qed_power=0.5,
            max_ro5_viol=0, max_arom_rings=3, only_56_rings=True, simple_uniform_brics=True,
        )
    else:
        batch, loo_r2 = c5.propose_wave_v5(
            evals, orcs, lib_smis, lib_fp, seen, wave, int(run_seed), rng,
        )
    return (t, arm), batch, False, loo_r2


def stage_cpu_propose_prep(args: argparse.Namespace) -> None:
    global _G_LIB_V5, _G_LIB_V51, _G_LIB_V52
    import clean_v5 as c5
    import oracles_extra_v4 as oex
    import oracles_v4 as orc
    import run_phase22_multioracle_search as p22
    import run_phase3_v42 as p3
    import run_phase4_v43 as p4

    camp = _load_campaign(args.campaign_dir)
    wave = int(args.wave)
    shared_cache = Path(camp["shared_cache"])
    msa_dir = Path(camp["msa_dir"])
    chai_msa_root = Path(camp.get("chai_msa_root", str(oex.CHAI_MSA_ROOT)))
    boltz_cache = Path(camp.get("boltz_cache", str(orc.BOLTZ_CACHE)))
    runs_spec = camp["runs"]
    all_targets = sorted({r["target"] for r in runs_spec})

    assets = p4.load_assets(camp["fix_dirs"], all_targets)
    has_v50 = any(r["arm"].startswith("v50_") for r in runs_spec)
    has_v51 = any(r["arm"].startswith("v51_") for r in runs_spec)
    has_v52 = any(r["arm"].startswith(("v52_", "v53_")) for r in runs_spec)
    has_legacy = any(not r["arm"].startswith(("v50_", "v51_", "v52_", "v53_")) for r in runs_spec)
    if has_legacy:
        p22._G_LIB = p3.load_or_build_zinc_features(Path(camp["zinc"]), shared_cache / "zinc10k_feats_v41.npz")
    if has_v50:
        _G_LIB_V5 = c5.load_or_build_clean_library(Path(camp["zinc"]), shared_cache / "zinc10k_clean_v5_fp1024.npz")
    if has_v51:
        _G_LIB_V51 = c5.load_or_build_clean_library(
            Path(camp["zinc"]), shared_cache / "zinc10k_clean_v51_fp1024.npz",
            max_sa=3.5, max_ro5_viol=0, max_arom_rings=3,
        )
    if has_v52:
        _G_LIB_V52 = c5.load_or_build_clean_library(
            Path(camp["zinc"]), shared_cache / "zinc10k_clean_v52_fp1024.npz",
            max_sa=3.5, max_ro5_viol=0, max_arom_rings=3, min_qed=0.60,
        )

    tasks_legacy = []
    keys_legacy = []
    tasks_v50 = []
    keys_v50 = []
    for r in runs_spec:
        st = _load_run_state(r, p22.ARM_SPECS)
        if any(w["wave"] == wave for w in st["wave_stats"]):
            continue
        rk = r["run_id"]
        if r["arm"].startswith(("v50_", "v51_", "v52_", "v53_")):
            keys_v50.append((rk, r))
            tasks_v50.append((r["target"], r["arm"], wave, st["evaluated"], st["seen"], int(r["seed"]), None))
        else:
            keys_legacy.append((rk, r))
            tasks_legacy.append((
                r["target"], r["arm"], wave, bool(st.get("need_pkt_w1", False)),
                st["evaluated"], st["seen"], st["seen_blind"],
                float(st.get("pkt_shift_delta", 0.0)), int(r["seed"]),
            ))

    if not tasks_legacy and not tasks_v50:
        print(f"[WAVE {wave:02d}] All runs already completed wave {wave}.", flush=True)
        return

    # Note: pair by index (supports same (t, arm) across seeds!)
    t_prop = time.monotonic()
    proposals_by_rid: dict[str, dict] = {}
    if tasks_legacy:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_legacy))) as ex:
            results = list(ex.map(p22._propose_v415, tasks_legacy))
        for (rk, r), (_, batch, use_pkt, loo_r2) in zip(keys_legacy, results):
            proposals_by_rid[rk] = {
                "run_id": rk, "run_dir": r["run_dir"], "target": r["target"],
                "arm": r["arm"], "seed": int(r["seed"]),
                "batch": batch, "use_pkt": bool(use_pkt), "loo_r2": loo_r2,
            }
    if tasks_v50:
        if sys.platform == "darwin" or len(tasks_v50) == 1:
            results_v50 = [_propose_v50_worker(tk) for tk in tasks_v50]
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_v50))) as ex:
                results_v50 = list(ex.map(_propose_v50_worker, tasks_v50))
        for (rk, r), (_, batch, use_pkt, loo_r2) in zip(keys_v50, results_v50):
            proposals_by_rid[rk] = {
                "run_id": rk, "run_dir": r["run_dir"], "target": r["target"],
                "arm": r["arm"], "seed": int(r["seed"]),
                "batch": batch, "use_pkt": False, "loo_r2": loo_r2,
            }
    print(f"[WAVE {wave:02d} PROPOSE] Proposed {sum(len(v['batch']) for v in proposals_by_rid.values())} molecules across {len(proposals_by_rid)} runs in {time.monotonic() - t_prop:.1f}s", flush=True)

    # Deduplicate uncached tasks per model
    wave_dir = args.campaign_dir / f"wave_{wave:02d}"
    wave_dir.mkdir(parents=True, exist_ok=True)

    bz_cache = shared_cache / "boltz_msa_search_pae_cache"
    px_cache = shared_cache / "protenix_base_search_msa_cache"
    of3_cache = shared_cache / "openfold3_search_msa_cache"
    chai_cache = shared_cache / "chai1_search_msa_cache"

    bz_recycles = int(camp.get("bz_search_recycles", 1))
    bz_steps = int(camp.get("bz_search_steps", 20))
    bz_seed = int(camp.get("bz_search_seed", 29))
    px_model = camp.get("px_model", "protenix_base_default_v1.0.0")
    px_cycles = int(camp.get("px_search_cycles", 2))
    px_steps = int(camp.get("px_search_steps", 15))
    px_seed = int(camp.get("px_search_seed", 17))
    of3_recycles = int(camp.get("of3_search_recycles", 2))
    of3_steps = int(camp.get("of3_search_steps", 20))
    of3_seed = int(camp.get("of3_search_seed", 17))
    chai_recycles = int(camp.get("chai_search_recycles", 2))
    chai_steps = int(camp.get("chai_search_steps", 40))
    chai_seed = int(camp.get("chai_search_seed", 17))

    bz_todo: dict[str, dict] = {}
    px_todo: dict[str, dict] = {}
    of3_todo: dict[str, dict] = {}
    chai_todo: dict[str, dict] = {}
    hits = {"boltz2": 0, "protenix": 0, "openfold3": 0, "chai1": 0}

    for rk, prop in proposals_by_rid.items():
        t, arm, use_pkt = prop["target"], prop["arm"], prop["use_pkt"]
        orcs = p22.ARM_SPECS[arm]["oracles"]
        msa_p = msa_dir / f"{t}.a3m"
        has_msa = bool(msa_p.exists() and msa_p.stat().st_size > 100)
        ch_msa_d = chai_msa_root / t
        has_ch_msa = bool(ch_msa_d.exists() and any(ch_msa_d.glob("*.aligned.pqt")))

        for smi in prop["batch"]:
            if "boltz2" in orcs:
                cid = bz_cache_id(t, smi, use_pkt, False, has_msa, bz_recycles, bz_steps, bz_seed)
                rp = bz_cache / cid / "result.json"
                if rp.exists() and json.loads(rp.read_text()).get("status") == "ok":
                    hits["boltz2"] += 1
                elif cid not in bz_todo:
                    bz_todo[cid] = {
                        "cid": cid, "target": t, "smi": smi, "use_pkt": use_pkt,
                        "msa_path": str(msa_p.resolve()) if has_msa else None,
                    }
            if "protenix" in orcs:
                px_nm, cid = px_cache_ids(t, smi, px_model, px_cycles, px_steps, px_seed, has_msa)
                rp = px_cache / cid / "result.json"
                if rp.exists() and json.loads(rp.read_text()).get("px_status") == "ok":
                    hits["protenix"] += 1
                elif cid not in px_todo:
                    px_todo[cid] = {
                        "cid": cid, "px_nm": px_nm, "target": t, "smi": smi,
                        "msa_path": str(msa_p.resolve()) if has_msa else None,
                    }
            if "openfold3" in orcs:
                cid = of3_cache_id(t, smi, of3_recycles, of3_steps, of3_seed, has_msa)
                rp = of3_cache / cid / "result.json"
                if rp.exists() and json.loads(rp.read_text()).get("of3_status") == "ok":
                    hits["openfold3"] += 1
                elif cid not in of3_todo:
                    of3_todo[cid] = {
                        "cid": cid, "target": t, "smi": smi,
                        "msa_path": str(msa_p.resolve()) if has_msa else None,
                    }
            if "chai1" in orcs:
                cid = chai_cache_id(t, smi, chai_recycles, chai_steps, chai_seed, has_ch_msa)
                rp = chai_cache / cid / "result.json"
                if rp.exists() and json.loads(rp.read_text()).get("chai_status") == "ok":
                    hits["chai1"] += 1
                elif cid not in chai_todo:
                    chai_todo[cid] = {
                        "cid": cid, "target": t, "smi": smi, "sequence": assets[t]["sequence"],
                        "msa_dir": str(ch_msa_d.resolve()) if has_ch_msa else None,
                    }

    # 1) Pre-stage Boltz-2 YAMLs + CPU `process_inputs`
    bz_dir = wave_dir / "bz"
    if bz_todo:
        ydir = bz_dir / "yamls"
        ydir.mkdir(parents=True, exist_ok=True)
        for old in ydir.glob("*.yaml"):
            old.unlink()
        for cid, item in bz_todo.items():
            a = assets[item["target"]]
            orc.write_boltz_yaml(
                ydir / f"{cid}.yaml",
                a["sequence"],
                item["smi"],
                pocket_positions=a["pocket_positions"] if item["use_pkt"] else None,
                max_dist=6.0,
                force_pocket=False,
                template_pdb=None,
                msa_path=Path(item["msa_path"]) if item["msa_path"] else None,
            )
        _preproc_boltz_on_cpu(ydir, bz_dir / "boltz_out", boltz_cache, seed=bz_seed, threads=args.workers)

    # 2) Pre-stage Protenix inputs JSON
    px_dir = wave_dir / "px"
    if px_todo:
        px_dir.mkdir(parents=True, exist_ok=True)
        px_inputs = []
        any_msa = False
        for item in px_todo.values():
            pchain: dict = {"sequence": assets[item["target"]]["sequence"], "count": 1}
            if item["msa_path"]:
                pchain["unpairedMsaPath"] = item["msa_path"]
                any_msa = True
            px_inputs.append({
                "name": item["px_nm"],
                "sequences": [
                    {"proteinChain": pchain},
                    {"ligand": {"ligand": item["smi"], "count": 1}},
                ],
            })
        (px_dir / "protenix_inputs.json").write_text(json.dumps(px_inputs, indent=2))
        (px_dir / "meta.json").write_text(json.dumps({"any_msa": any_msa}, indent=2))

    # 3) Pre-stage OpenFold3 queries JSON + real copied `.a3m` MSAs
    of3_dir = wave_dir / "of3"
    if of3_todo:
        of3_dir.mkdir(parents=True, exist_ok=True)
        queries = {}
        for cid, item in of3_todo.items():
            t = item["target"]
            has_msa = bool(item["msa_path"])
            prot_chain: dict = {
                "molecule_type": "protein",
                "chain_ids": ["A"],
                "sequence": assets[t]["sequence"],
            }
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
                "chains": [
                    prot_chain,
                    {"molecule_type": "ligand", "chain_ids": ["B"], "smiles": item["smi"]},
                ],
                "use_msas": has_msa,
                "use_paired_msas": False,
                "use_main_msas": has_msa,
            }
        (of3_dir / "queries.json").write_text(json.dumps({"seeds": [of3_seed], "queries": queries}, indent=2))

    wave_manifest = {
        "wave": wave,
        "proposals": proposals_by_rid,
        "bz_cfg": {"recycles": bz_recycles, "steps": bz_steps, "seed": bz_seed, "cache_dir": str(bz_cache), "boltz_cache": str(boltz_cache)},
        "px_cfg": {"model_name": px_model, "cycles": px_cycles, "steps": px_steps, "seed": px_seed, "cache_dir": str(px_cache)},
        "of3_cfg": {"recycles": of3_recycles, "steps": of3_steps, "seed": of3_seed, "cache_dir": str(of3_cache)},
        "chai_cfg": {"recycles": chai_recycles, "steps": chai_steps, "seed": chai_seed, "cache_dir": str(chai_cache)},
        "bz_tasks": list(bz_todo.values()),
        "px_tasks": list(px_todo.values()),
        "of3_tasks": list(of3_todo.values()),
        "chai_tasks": list(chai_todo.values()),
        "cache_hits": hits,
    }
    (wave_dir / "wave_manifest.json").write_text(json.dumps(wave_manifest, indent=2))
    print(
        f"[WAVE {wave:02d} CPU PREP DONE] uncached: BZ={len(bz_todo)} (hit {hits['boltz2']}), "
        f"PX={len(px_todo)} (hit {hits['protenix']}), OF3={len(of3_todo)} (hit {hits['openfold3']}), "
        f"CHAI={len(chai_todo)} (hit {hits['chai1']})",
        flush=True,
    )


def _eval_dir(args: argparse.Namespace) -> Path:
    tag = getattr(args, "checkpoint_tag", "") or ""
    return args.campaign_dir / (f"eval_batch_{tag}" if tag else "eval_batch")


def stage_cpu_chai_prep(args: argparse.Namespace) -> None:
    """Separate CPU stage run under `chai1` Python env to build `.ctx.pt` files for wave W or eval."""
    if args.eval_mode:
        edir = _eval_dir(args)
        man = json.loads((edir / "eval_manifest.json").read_text())
        _stage_chai_cpu_prep(man.get("chai_tasks", []), edir / "chai")
    else:
        wdir = args.campaign_dir / f"wave_{int(args.wave):02d}"
        man = json.loads((wdir / "wave_manifest.json").read_text())
        _stage_chai_cpu_prep(man.get("chai_tasks", []), wdir / "chai")


# ---------------------------------------------------------------------------
# Stage 2: Single-Model Pure GPU Stages (ZERO CPU Prep, ZERO Parsing!)
# ---------------------------------------------------------------------------

def _run_gpu_boltz2_dir(
    bz_dir: Path,
    cfg: dict,
    n_tasks: int,
    *,
    num_workers: int = 4,
    write_pae: bool = True,
) -> None:
    if n_tasks == 0:
        print("[GPU_BOLTZ2] 0 uncached tasks, skipping.", flush=True)
        return
    ydir = bz_dir / "yamls"
    boltz_out = bz_dir / "boltz_out"
    boltz_py = os.environ.get("V4_BOLTZ_PY", sys.executable)
    boltz_cli = SCRIPT_DIR / "boltz_seeded_cli.py"
    use_no_kernels = os.environ.get("V4_NO_KERNELS", "1") == "1"

    env = dict(os.environ)
    env["BOLTZ_CASE_SEED"] = str(cfg["seed"])
    # NO --override: reuses pre-built `processed/` from CPU stage so 0% RDKit/MSA prep runs on GPU!
    cmd = [
        boltz_py, str(boltz_cli), "predict", str(ydir),
        "--cache", str(cfg["boltz_cache"]),
        "--out_dir", str(boltz_out),
        "--accelerator", "gpu", "--model", "boltz2",
        "--recycling_steps", str(cfg["recycles"]),
        "--sampling_steps", str(cfg["steps"]),
        "--diffusion_samples", "1",
        "--sampling_steps_affinity", str(cfg["steps"]),
        "--diffusion_samples_affinity", "1",
        "--affinity_mw_correction",
        "--seed", str(cfg["seed"]),
        "--output_format", "pdb",
        "--num_workers", str(num_workers),
        "--preprocessing-threads", "4",
    ]
    if use_no_kernels:
        cmd.append("--no_kernels")
    if write_pae:
        cmd.append("--write_full_pae")
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    dt = time.monotonic() - t0
    print(f"[GPU_BOLTZ2 DONE] {n_tasks} complexes in {dt:.1f}s ({dt / n_tasks:.1f}s/complex)", flush=True)


def _run_gpu_protenix_dir(px_dir: Path, cfg: dict, n_tasks: int, *, num_workers: int = 4) -> None:
    if n_tasks == 0:
        print("[GPU_PROTENIX] 0 uncached tasks, skipping.", flush=True)
        return
    meta = json.loads((px_dir / "meta.json").read_text())
    px_py = os.environ.get("V4_PX_PY", "/work3/s224177/overnight_20261217/scoring/envs/protenix/bin/python")
    px_root = os.environ.get("PROTENIX_ROOT_DIR", "/work3/s224177/overnight_20261217/scoring/cache/protenix")
    sm = _detect_gpu_sm_simple()
    px_dtype = os.environ.get("V4_PX_DTYPE", "bf16" if sm >= 80 else "fp32")
    readout = SCRIPT_DIR / "protenix_readout_v4.py"
    env = dict(os.environ)
    env.update({
        "PROTENIX_ROOT_DIR": px_root,
        "LAYERNORM_TYPE": "torch",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "V4_PX_WORKERS": str(num_workers),
    })
    cmd = [
        px_py, "-u", str(readout), "pred",
        "-i", str(px_dir / "protenix_inputs.json"),
        "-o", str(px_dir / "px_out"),
        "-n", cfg["model_name"],
        "-s", str(cfg["seed"]), "-c", str(cfg["cycles"]), "-p", str(cfg["steps"]), "-e", "1",
        "--use_msa", "true" if meta.get("any_msa") else "false",
        "--use_template", "false", "--use_default_params", "false",
        "--need_atom_confidence", "true",
        "--triatt_kernel", "torch", "--trimul_kernel", "torch",
        "--enable_fusion", "false", "--dtype", px_dtype,
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    dt = time.monotonic() - t0
    print(f"[GPU_PROTENIX DONE] {n_tasks} complexes in {dt:.1f}s ({dt / n_tasks:.1f}s/complex)", flush=True)


def _detect_gpu_sm_simple() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()[0].strip()
        maj, mn = out.split(".")
        return int(maj) * 10 + int(mn)
    except Exception:
        return 0


def _run_gpu_openfold3_dir(of3_dir: Path, cfg: dict, n_tasks: int, *, num_workers: int = 4) -> None:
    if n_tasks == 0:
        print("[GPU_OPENFOLD3] 0 uncached tasks, skipping.", flush=True)
        return
    extra_root = Path(os.environ.get("V4_EXTRA_ROOT", "/work3/s224177/research_v4_20261222/extra_models"))
    of3_bin = Path(os.environ.get("V4_OF3_BIN", str(extra_root / "envs/openfold3/bin/run_openfold")))
    of3_ckpt = Path(os.environ.get("V4_OF3_CKPT", str(extra_root / "cache/openfold3/of3-ob-2025-06-30-174k.pt")))

    sm = _detect_gpu_sm_simple()
    precision = os.environ.get("V4_OF3_PRECISION", "bf16-mixed" if sm >= 80 else "32-true")
    runner_yml = of3_dir / "runner.yml"
    runner_yml.write_text(
        "\n".join([
            "experiment_settings:",
            "  mode: predict",
            f"  seeds: [{int(cfg['seed'])}]",
            "  use_msa_server: false",
            "  use_templates: false",
            "pl_trainer_args:",
            "  accelerator: gpu",
            f"  precision: {precision}",
            "  devices: 1",
            "data_module_args:",
            f"  num_workers: {int(num_workers)}",
            "  prefetch_factor: 2",
            "output_writer_settings:",
            "  structure_format: cif",
            "  full_confidence_output_format: npz",
            "  full_confidence_output_dtype: float16",
            "  write_full_confidence_scores: true",
            "model_update:",
            "  presets:",
            "    - predict",
            "  custom:",
            "    settings:",
            "      memory:",
            "        eval:",
            "          use_triton_triangle_kernels: false",
            "    architecture:",
            "      shared:",
            f"        num_recycles: {int(cfg['recycles'])}",
            "        diffusion:",
            "          no_full_rollout_samples: 1",
            f"          no_full_rollout_steps: {int(cfg['steps'])}",
            "",
        ])
    )
    of3_out = of3_dir / "of3_out"
    of3_out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OPENFOLD_CACHE"] = str(of3_ckpt.parent)
    cmd = [
        str(of3_bin), "predict",
        "--query_json", str(of3_dir / "queries.json"),
        "--inference_ckpt_path", str(of3_ckpt),
        "--runner_yaml", str(runner_yml),
        "--output_dir", str(of3_out),
        "--use_msa_server", "false",
        "--use_templates", "false",
        "--num_diffusion_samples", "1",
        "--num_model_seeds", "1",
        "--cluster_environment", "local",
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, env=env, check=True)
    dt = time.monotonic() - t0
    print(f"[GPU_OPENFOLD3 sm{sm} {precision} DONE] {n_tasks} complexes in {dt:.1f}s ({dt / n_tasks:.1f}s/complex)", flush=True)


def _run_gpu_chai1_dir(chai_dir: Path, cfg: dict, tasks: list[dict]) -> None:
    if not tasks:
        print("[GPU_CHAI1] 0 uncached tasks, skipping.", flush=True)
        return
    import numpy as np
    import torch
    import chai_lab.chai1 as chai1
    from chai_lab.ranking.rank import get_scores

    orig_load = chai1.load_exported
    mod_cache: dict[tuple[str, str], object] = {}

    def _cached_load(comp_key: str, device: torch.device):
        k = (comp_key, str(device))
        if k not in mod_cache:
            mod_cache[k] = orig_load(comp_key, device)
        return mod_cache[k]

    chai1.load_exported = _cached_load
    assert torch.cuda.is_available(), "gpu_chai1 must run on CUDA GPU"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    device = torch.device("cuda:0")
    low_mem = vram_gb < 30.0
    ctx_dir = chai_dir / "precomp_ctx"
    out_root = chai_dir / "chai_out"
    out_root.mkdir(parents=True, exist_ok=True)
    res_path = chai_dir / "gpu_results.json"
    results: dict[str, dict] = json.loads(res_path.read_text()) if res_path.exists() else {}
    pending = [t for t in tasks if results.get(t["cid"], {}).get("status") != "ok"]
    print(f"[GPU_CHAI1 START] {props.name} sm_{props.major}{props.minor} pending={len(pending)}/{len(tasks)}", flush=True)

    def _load_ctx(cid: str):
        return torch.load(ctx_dir / f"{cid}.ctx.pt", map_location="cpu", weights_only=False)

    t_all = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        next_fut = prefetcher.submit(_load_ctx, pending[0]["cid"]) if pending else None
        for idx, t in enumerate(pending, 1):
            cid = t["cid"]
            ctx = next_fut.result() if next_fut is not None else _load_ctx(cid)
            next_fut = prefetcher.submit(_load_ctx, pending[idx]["cid"]) if idx < len(pending) else None
            cdir = out_root / cid
            pred_dir = cdir / "pred"
            if pred_dir.exists():
                shutil.rmtree(pred_dir)
            pred_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            try:
                cand = chai1.run_folding_on_context(
                    ctx,
                    output_dir=pred_dir,
                    num_trunk_recycles=int(cfg["recycles"]),
                    num_diffn_timesteps=int(cfg["steps"]),
                    num_diffn_samples=1,
                    seed=int(cfg["seed"]),
                    device=device,
                    low_memory=low_mem,
                )
                sc = get_scores(cand.ranking_data[0])
                pae_np = cand.pae[0].detach().cpu().float().numpy()
                pae_p = cdir / "pae.npy"
                np.save(pae_p, pae_np.astype(np.float16))
                cif_p = Path(cand.cif_paths[0]).resolve()
                iptm_val = float(np.asarray(sc["iptm"]).reshape(-1)[0])
                pcp = np.asarray(sc.get("per_chain_pair_iptm"))
                if pcp.ndim >= 2 and pcp.shape[-2] >= 2 and pcp.shape[-1] >= 2:
                    pcp2 = pcp.reshape(-1, pcp.shape[-2], pcp.shape[-1])[0]
                    ab_iptm = float(0.5 * (pcp2[0, 1] + pcp2[1, 0]))
                else:
                    ab_iptm = iptm_val
                dt = round(time.monotonic() - t0, 1)
                results[cid] = {
                    "status": "ok",
                    "cif_path": str(cif_p),
                    "pae_path": str(pae_p.resolve()),
                    "ptm": round(float(np.asarray(sc["ptm"]).reshape(-1)[0]), 4),
                    "iptm": round(ab_iptm, 4),
                    "global_iptm": round(iptm_val, 4),
                    "aggregate_score": round(float(np.asarray(sc["aggregate_score"]).reshape(-1)[0]), 4),
                    "has_clash": bool(np.asarray(sc["has_inter_chain_clashes"]).reshape(-1)[0]),
                    "elapsed_s": dt,
                }
                print(f"  [GPU_CHAI1 {idx}/{len(pending)} {cid}] {dt}s ipTM={ab_iptm:.3f}", flush=True)
            except Exception as e:
                results[cid] = {"status": "failed", "reason": str(e)[:220]}
                print(f"  [GPU_CHAI1 {idx}/{len(pending)} {cid}] FAILED: {e}", flush=True)
            res_path.write_text(json.dumps(results, indent=2))
    dt_all = time.monotonic() - t_all
    print(f"[GPU_CHAI1 DONE] {len(pending)} complexes in {dt_all:.1f}s ({dt_all / max(1, len(pending)):.1f}s/complex)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Parallel CPU Parsing & Cache Population (8 Workers on -q hpc)
# ---------------------------------------------------------------------------

def _parse_one_bz(task: tuple) -> tuple[str, dict]:
    import chem_v4 as cv4
    import oracles_v4 as orc

    item, boltz_out_s, cache_dir_s, seq, pkt_pos, compute_strain = task
    cid = item["cid"]
    smi = item["smi"]
    boltz_out = Path(boltz_out_s)
    cache_dir = Path(cache_dir_s)
    pdirs = list(boltz_out.glob(f"boltz_results_*/predictions/{cid}"))
    res = {"status": "failed"}
    if pdirs:
        pdir = pdirs[0]
        af = list(pdir.glob("affinity_*.json"))
        cf = list(pdir.glob("confidence_*.json"))
        pf = list(pdir.glob("pae_*.npz"))
        pdb = list(pdir.glob("*_model_0.pdb"))
        if af and cf:
            ad = json.loads(af[0].read_text())
            cd = json.loads(cf[0].read_text())
            g_ip, p_ip, sp_ip = (
                orc.compute_ipsae_from_pae(pf[0], len(seq), pkt_pos)
                if pf else (None, None, None)
            )
            geom = cv4.audit_complex_pdb(pdb[0], smi, pkt_pos, compute_strain=compute_strain) if pdb else {}
            res = {
                "status": "ok",
                "iptm": round(float(cd.get("iptm", 0.0)), 4),
                "ptm": round(float(cd.get("ptm", 0.0)), 4),
                "confidence_score": round(float(cd.get("confidence_score", 0.0)), 4),
                "aff_prob": round(float(ad.get("affinity_probability_binary", 0.0)), 4),
                "aff_val": round(float(ad.get("affinity_pred_value", 9.0)), 3),
                "ipsae": g_ip,
                "pocket_ipsae": p_ip,
                "soft_pocket_ipsae": sp_ip,
                **geom,
            }
            res["fold_score"] = orc.compute_boltz_fold_score(res, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50)
    cdir = cache_dir / cid
    cdir.mkdir(exist_ok=True, parents=True)
    if res.get("status") == "ok" and pdirs:
        pdb_list = list(pdirs[0].glob("*_model_0.pdb"))
        if pdb_list:
            dst_pdb = cdir / "model.pdb"
            shutil.copy2(pdb_list[0], dst_pdb)
            res["struct_path"] = str(dst_pdb)
    (cdir / "result.json").write_text(json.dumps(res, indent=2))
    return cid, res


def _parse_one_px(task: tuple) -> tuple[str, dict]:
    import numpy as np
    import oracles_v4 as orc

    item, px_out_s, cache_dir_s, seed, seq, pkt_pos = task
    cid = item["cid"]
    px_nm = item["px_nm"]
    pdir = Path(px_out_s) / px_nm / f"seed_{seed}" / "predictions"
    n_prot = len(seq)
    try:
        full = json.loads((pdir / f"{px_nm}_full_data_sample_0.json").read_text())
        summ = json.loads((pdir / f"{px_nm}_summary_confidence_sample_0.json").read_text())
        sub = np.load(pdir / "pocket_probabilities.npy", allow_pickle=False)
        pae = np.asarray(full["token_pair_pae"], dtype=np.float64)
        frames = np.asarray(full["token_has_frame"])[:n_prot].astype(bool)
        block = pae[:n_prot, n_prot:][frames]
        ipsae_d0_2 = float((1.0 / (1.0 + (block / 2.0) ** 2)).mean(axis=1).max())
        sub_pl = pae[:n_prot, n_prot:]
        sub_lp = pae[n_prot:, :n_prot]
        idxs = [p - 1 for p in pkt_pos if 0 <= p - 1 < n_prot]

        def _px_dir(mat: np.ndarray) -> float:
            best = 0.0
            for row in mat:
                valid = row[row <= 10.0]
                if valid.size == 0:
                    continue
                n0 = float(valid.size)
                d0 = max(1.0, 1.24 * (max(n0 - 15.0, 1.0) ** (1.0 / 3.0)) - 1.8)
                val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
                if val > best:
                    best = val
            return best

        px_p_ipsae = round(max(_px_dir(sub_pl[idxs, :]), _px_dir(sub_lp[:, idxs])), 4) if idxs else 0.0
        loss = -np.log(np.maximum(sub, 1e-8))
        contact_prob = round(float(sub.max(axis=0).mean()), 4)
        pocket_loss = round(float((loss.min(axis=1).mean() + loss.min()) / 2.0), 4)
        cif_src = pdir / f"{px_nm}_sample_0.cif"
        in_pkt_f = orc._compute_px_in_pocket_frac(cif_src, pkt_pos, cut=5.0)
        d = {
            "px_status": "ok",
            "px_iptm": round(float(summ.get("iptm", 0.0)), 4),
            "px_ptm": round(float(summ.get("ptm", 0.0)), 4),
            "px_plddt": round(float(summ.get("plddt", 0.0)), 2) if summ.get("plddt") is not None else None,
            "px_ipsae_d0_2A": round(ipsae_d0_2, 4),
            "px_pocket_ipsae": px_p_ipsae,
            "px_contact_prob": contact_prob,
            "px_pocket_loss": pocket_loss,
            "px_in_pocket_frac": in_pkt_f,
        }
        d["fold_score"] = orc.compute_protenix_fold_score(d)
        cdir = Path(cache_dir_s) / cid
        cdir.mkdir(exist_ok=True, parents=True)
        if cif_src.exists():
            dst_cif = cdir / "model.cif"
            shutil.copy2(cif_src, dst_cif)
            d["struct_path"] = str(dst_cif)
            try:
                import chem_v4 as cv4
                import oracles_extra_v4 as oex
                norm_pdb = oex.normalize_complex_to_ab_pdb(dst_cif, cdir / "normalized.pdb")
                geom = cv4.audit_complex_pdb(norm_pdb, item["smi"], pkt_pos, compute_strain=False)
                d["geom_pb_pass"] = geom.get("geom_pb_pass")
                d["n_pl_vdw_clashes"] = geom.get("n_pl_vdw_clashes")
                d["max_bond_err_A"] = geom.get("max_bond_err_A")
            except Exception:
                pass
        (cdir / "result.json").write_text(json.dumps(d, indent=2))
        return cid, d
    except Exception as e:
        return cid, {"px_status": "failed", "px_reason": str(e)[:160], "fold_score": 0.0}


def _parse_one_of3(task: tuple) -> tuple[str, dict]:
    import numpy as np
    import chem_v4 as cv4
    import oracles_extra_v4 as oex

    item, of3_out_s, cache_dir_s, seq, pkt_pos, compute_strain = task
    cid = item["cid"]
    smi = item["smi"]
    n_prot = len(seq)
    q_out_dir = Path(of3_out_s) / cid
    cif_cands = sorted(q_out_dir.glob("seed_*/*_sample_1_model.cif")) or sorted(q_out_dir.rglob("*_model.cif"))
    try:
        if not cif_cands:
            raise FileNotFoundError(f"Missing OF3 output in {q_out_dir}")
        cif_p = cif_cands[0]
        prefix = str(cif_p)[:-len("_model.cif")]
        agg = json.loads(Path(f"{prefix}_confidences_aggregated.json").read_text())
        full_p = Path(f"{prefix}_confidences.npz")
        g_ip, p_ip, sp_ip, d0_2a, pae_shape = 0.0, 0.0, 0.0, 0.0, None
        if full_p.exists():
            npz = np.load(full_p, allow_pickle=False)
            if "pae" in npz:
                pae_arr = npz["pae"]
                pae_shape = list(pae_arr.shape)
                g_ip, p_ip, sp_ip, d0_2a = oex.compute_ipsae_from_pae_array(pae_arr, n_prot, pkt_pos)
        cdir = Path(cache_dir_s) / cid
        cdir.mkdir(parents=True, exist_ok=True)
        saved_cif = cdir / "model.cif"
        shutil.copy2(cif_p, saved_cif)
        norm_pdb = oex.normalize_complex_to_ab_pdb(saved_cif, cdir / "normalized.pdb")
        geom = cv4.audit_complex_pdb(norm_pdb, smi, pkt_pos, compute_strain=compute_strain)
        cp_iptm = agg.get("chain_pair_iptm", {})
        ab_iptm = next((float(v) for k_p, v in cp_iptm.items() if "A" in k_p and "B" in k_p), None)
        d = {
            "of3_status": "ok",
            "of3_iptm": round(float(ab_iptm if ab_iptm is not None else agg.get("iptm", 0.0)), 4),
            "of3_global_iptm": round(float(agg.get("iptm", 0.0)), 4),
            "of3_ptm": round(float(agg.get("ptm", 0.0)), 4),
            "of3_avg_plddt": round(float(agg.get("avg_plddt", 0.0)), 2),
            "of3_gpde": round(float(agg.get("gpde", 0.0)), 3) if agg.get("gpde") is not None else None,
            "of3_has_clash": bool(agg.get("has_clash", False)),
            "of3_ranking_score": round(float(agg.get("sample_ranking_score", 0.0)), 4),
            "of3_ipsae": g_ip,
            "of3_pocket_ipsae": p_ip,
            "of3_soft_pocket_ipsae": sp_ip,
            "of3_ipsae_d0_2A": d0_2a,
            "of3_pae_shape": pae_shape,
            "struct_path": str(saved_cif),
            **geom,
        }
        d["fold_score"] = oex.compute_openfold3_fold_score(d)
        (cdir / "result.json").write_text(json.dumps(d, indent=2))
        return cid, d
    except Exception as e:
        return cid, {"of3_status": "failed", "of3_reason": str(e)[:180], "fold_score": 0.0}


def _parse_one_chai(task: tuple) -> tuple[str, dict]:
    import numpy as np
    import chem_v4 as cv4
    import oracles_extra_v4 as oex

    item, wres, cache_dir_s, seq, pkt_pos, compute_strain = task
    cid = item["cid"]
    smi = item["smi"]
    if wres.get("status") != "ok":
        return cid, {"chai_status": "failed", "chai_reason": wres.get("reason", "unknown"), "fold_score": 0.0}
    try:
        cif_p = Path(wres["cif_path"])
        pae_p = Path(wres["pae_path"]) if wres.get("pae_path") else None
        g_ip, p_ip, sp_ip, d0_2a, pae_shape = 0.0, 0.0, 0.0, 0.0, None
        if pae_p is not None and pae_p.exists():
            pae_arr = np.load(pae_p, allow_pickle=False)
            pae_shape = list(pae_arr.shape)
            g_ip, p_ip, sp_ip, d0_2a = oex.compute_ipsae_from_pae_array(pae_arr, len(seq), pkt_pos)
        cdir = Path(cache_dir_s) / cid
        cdir.mkdir(parents=True, exist_ok=True)
        saved_cif = cdir / "model.cif"
        shutil.copy2(cif_p, saved_cif)
        norm_pdb = oex.normalize_complex_to_ab_pdb(saved_cif, cdir / "normalized.pdb")
        geom = cv4.audit_complex_pdb(norm_pdb, smi, pkt_pos, compute_strain=compute_strain)
        d = {
            "chai_status": "ok",
            "chai_iptm": round(float(wres.get("iptm", 0.0)), 4),
            "chai_ptm": round(float(wres.get("ptm", 0.0)), 4),
            "chai_aggregate_score": round(float(wres.get("aggregate_score", 0.0)), 4),
            "chai_has_clash": bool(wres.get("has_clash", False)),
            "chai_ipsae": g_ip,
            "chai_pocket_ipsae": p_ip,
            "chai_soft_pocket_ipsae": sp_ip,
            "chai_ipsae_d0_2A": d0_2a,
            "chai_pae_shape": pae_shape,
            "struct_path": str(saved_cif),
            **geom,
        }
        d["fold_score"] = oex.compute_chai1_fold_score(d)
        (cdir / "result.json").write_text(json.dumps(d, indent=2))
        return cid, d
    except Exception as e:
        return cid, {"chai_status": "failed", "chai_reason": str(e)[:180], "fold_score": 0.0}


def stage_cpu_parse_update(args: argparse.Namespace) -> None:
    import chem_v4 as cv4
    import clean_v5 as c5
    import oracles_extra_v4 as oex
    import oracles_v4 as orc
    import run_phase22_multioracle_search as p22
    import run_phase4_v43 as p4

    camp = _load_campaign(args.campaign_dir)
    wave = int(args.wave)
    wdir = args.campaign_dir / f"wave_{wave:02d}"
    man = json.loads((wdir / "wave_manifest.json").read_text())
    msa_dir = Path(camp["msa_dir"])
    chai_msa_root = Path(camp.get("chai_msa_root", str(oex.CHAI_MSA_ROOT)))
    all_targets = sorted({r["target"] for r in camp["runs"]})
    assets = p4.load_assets(camp["fix_dirs"], all_targets)
    need_strain = any(r["arm"].startswith(("v416_", "v417_", "v418_")) for r in camp["runs"])

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        if man["bz_tasks"]:
            bz_jobs = [
                (it, str(wdir / "bz" / "boltz_out"), man["bz_cfg"]["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], need_strain)
                for it in man["bz_tasks"]
            ]
            res_bz = list(ex.map(_parse_one_bz, bz_jobs))
            ok_bz = sum(1 for _, d in res_bz if d.get("status") == "ok")
            print(f"  [CPU PARSE BZ] {ok_bz}/{len(res_bz)} ok", flush=True)

        if man["px_tasks"]:
            px_jobs = [
                (it, str(wdir / "px" / "px_out"), man["px_cfg"]["cache_dir"], man["px_cfg"]["seed"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"])
                for it in man["px_tasks"]
            ]
            res_px = list(ex.map(_parse_one_px, px_jobs))
            ok_px = sum(1 for _, d in res_px if d.get("px_status") == "ok")
            print(f"  [CPU PARSE PX] {ok_px}/{len(res_px)} ok", flush=True)

        if man["of3_tasks"]:
            of3_jobs = [
                (it, str(wdir / "of3" / "of3_out"), man["of3_cfg"]["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], need_strain)
                for it in man["of3_tasks"]
            ]
            res_of3 = list(ex.map(_parse_one_of3, of3_jobs))
            ok_of3 = sum(1 for _, d in res_of3 if d.get("of3_status") == "ok")
            print(f"  [CPU PARSE OF3] {ok_of3}/{len(res_of3)} ok", flush=True)

        if man["chai_tasks"]:
            ch_gpu = json.loads((wdir / "chai" / "gpu_results.json").read_text()) if (wdir / "chai" / "gpu_results.json").exists() else {}
            ch_jobs = [
                (it, ch_gpu.get(it["cid"], {}), man["chai_cfg"]["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], need_strain)
                for it in man["chai_tasks"]
            ]
            res_ch = list(ex.map(_parse_one_chai, ch_jobs))
            ok_ch = sum(1 for _, d in res_ch if d.get("chai_status") == "ok")
            print(f"  [CPU PARSE CHAI] {ok_ch}/{len(res_ch)} ok", flush=True)

    # Read cached results & update every run's search_progress_v415.json
    bz_cache = Path(man["bz_cfg"]["cache_dir"])
    px_cache = Path(man["px_cfg"]["cache_dir"])
    of3_cache = Path(man["of3_cfg"]["cache_dir"])
    chai_cache = Path(man["chai_cfg"]["cache_dir"])
    bz_c, px_c, of3_c, ch_c = man["bz_cfg"], man["px_cfg"], man["of3_cfg"], man["chai_cfg"]

    def _read_json(p: Path) -> dict:
        return json.loads(p.read_text()) if p.exists() else {}

    for r in camp["runs"]:
        rk = r["run_id"]
        prop = man["proposals"].get(rk)
        if not prop:
            continue
        st = _load_run_state(r, p22.ARM_SPECS)
        if any(w["wave"] == wave for w in st["wave_stats"]):
            continue
        t, arm, use_pkt = prop["target"], prop["arm"], bool(prop["use_pkt"])
        orcs = p22.ARM_SPECS[arm]["oracles"]
        msa_p = msa_dir / f"{t}.a3m"
        has_msa = bool(msa_p.exists() and msa_p.stat().st_size > 100)
        ch_msa_d = chai_msa_root / t
        has_ch_msa = bool(ch_msa_d.exists() and any(ch_msa_d.glob("*.aligned.pqt")))

        pkt_by_smi = {e["smi"]: e for e in st["evaluated"] if e.get("used_pkt", False)}
        deltas = []
        is_v50 = arm.startswith(("v50_", "v51_", "v52_", "v53_"))
        is_v51 = arm.startswith("v51_")
        is_v52 = arm.startswith("v52_")
        is_v53 = arm.startswith("v53_")
        eps_v5 = 0.01 if (is_v52 or is_v53) else c5.EPS_SMOOTH
        lin_gate_v5 = is_v53
        for smi in prop["batch"]:
            os_map: dict[str, float] = {}
            bz, pxd, of3d, chd = {}, {}, {}, {}
            if "boltz2" in orcs:
                cid = bz_cache_id(t, smi, use_pkt, False, has_msa, bz_c["recycles"], bz_c["steps"], bz_c["seed"])
                bz = _read_json(bz_cache / cid / "result.json")
                if is_v50:
                    os_map["boltz2"] = c5.score_oracle_dict_v5("boltz2", bz, eps=eps_v5, linear_struct_gate=lin_gate_v5)
                else:
                    if bz.get("status") == "ok":
                        bz["fold_score"] = orc.compute_boltz_fold_score(bz, struct_gate=True, strict_ipsae_gate=True, ipsae_ramp=0.50)
                    os_map["boltz2"] = float(bz.get("fold_score", 0.0))
            strict_3 = arm.startswith("v418_")
            if "protenix" in orcs:
                _, cid = px_cache_ids(t, smi, px_c["model_name"], px_c["cycles"], px_c["steps"], px_c["seed"], has_msa)
                px_rp = px_cache / cid / "result.json"
                pxd = _read_json(px_rp)
                if is_v50:
                    if pxd.get("px_status") == "ok" and "geom_pb_pass" not in pxd and pxd.get("struct_path"):
                        sp_p = Path(pxd["struct_path"])
                        if sp_p.exists():
                            try:
                                norm_pdb = oex.normalize_complex_to_ab_pdb(sp_p, sp_p.parent / "normalized.pdb")
                                geom = cv4.audit_complex_pdb(norm_pdb, smi, assets[t]["pocket_positions"], compute_strain=False)
                                pxd["geom_pb_pass"] = geom.get("geom_pb_pass")
                                px_rp.write_text(json.dumps(pxd, indent=2))
                            except Exception:
                                pass
                    os_map["protenix"] = c5.score_oracle_dict_v5("protenix", pxd, eps=eps_v5, linear_struct_gate=lin_gate_v5)
                else:
                    os_map["protenix"] = orc.compute_protenix_fold_score(pxd, strict_ipsae_gate=strict_3)
            if "openfold3" in orcs:
                cid = of3_cache_id(t, smi, of3_c["recycles"], of3_c["steps"], of3_c["seed"], has_msa)
                of3d = _read_json(of3_cache / cid / "result.json")
                if is_v50:
                    os_map["openfold3"] = c5.score_oracle_dict_v5("openfold3", of3d, eps=eps_v5, linear_struct_gate=lin_gate_v5)
                else:
                    if of3d.get("of3_status") == "ok":
                        of3d["fold_score"] = oex.compute_openfold3_fold_score(of3d, strict_ipsae_gate=strict_3)
                    os_map["openfold3"] = float(of3d.get("fold_score", 0.0))
            if "chai1" in orcs:
                cid = chai_cache_id(t, smi, ch_c["recycles"], ch_c["steps"], ch_c["seed"], has_ch_msa)
                chd = _read_json(chai_cache / cid / "result.json")
                if is_v50:
                    os_map["chai1"] = c5.score_oracle_dict_v5("chai1", chd, eps=eps_v5, linear_struct_gate=lin_gate_v5)
                else:
                    if chd.get("chai_status") == "ok":
                        chd["fold_score"] = oex.compute_chai1_fold_score(chd)
                    os_map["chai1"] = float(chd.get("fold_score", 0.0))

            mean_strain = None
            if arm.startswith(("v416_", "v417_", "v418_")):
                strains = []
                for od in (bz, of3d, chd):
                    if not od:
                        continue
                    st_v = od.get("mmff_strain_kcal")
                    if st_v is None and od.get("struct_path"):
                        sp_p = Path(od["struct_path"])
                        pdb_p = sp_p if sp_p.suffix.lower() == ".pdb" else (sp_p.parent / "normalized.pdb")
                        if pdb_p.exists():
                            try:
                                st_v = cv4.audit_complex_pdb(pdb_p, smi, assets[t]["pocket_positions"], compute_strain=True).get("mmff_strain_kcal")
                            except Exception:
                                st_v = None
                    if st_v is not None:
                        strains.append(float(st_v))
                if strains:
                    mean_strain = round(statistics.mean(strains), 2)

            if is_v50:
                fs = c5.fuse_consensus_v5(
                    os_map, orcs, eps=eps_v5,
                    anchor_oracle=("boltz2" if is_v52 else None),
                )
                prof = cv4.medchem_profile(smi)
                if is_v51:
                    mc = round(max(0.05, float(prof.get("qed", 0.0))) ** 0.5, 5)
                    tot = round(fs * mc, 5)
                else:
                    mc = 1.0
                    tot = fs
            else:
                fs = p22.fuse_multioracle_score(arm, os_map, clash_both=False, mean_strain_kcal=mean_strain)
                tot, mc, prof = orc.compute_total_objective(fs, smi)
            entry = {
                "wave": wave, "used_pkt": use_pkt, "smi": smi,
                "oracle_scores": os_map,
                "bz_fold_score": os_map.get("boltz2"),
                "pxt_fold_score": os_map.get("protenix"),
                "of3_fold_score": os_map.get("openfold3"),
                "chai_fold_score": os_map.get("chai1"),
                "search_strain_kcal": mean_strain,
                "fold_score": fs, "m_chem": mc, "total_score": tot,
                "pocket_ipsae": bz.get("pocket_ipsae"),
                "aff_prob": bz.get("aff_prob"),
                "in_pocket_atom_frac": bz.get("in_pocket_atom_frac"),
                "px_in_pkt": pxd.get("px_in_pocket_frac"),
                "of3_pkt_ipsae": of3d.get("of3_pocket_ipsae"),
                "of3_in_pkt": of3d.get("in_pocket_atom_frac"),
                "chai_pkt_ipsae": chd.get("chai_pocket_ipsae"),
                "chai_in_pkt": chd.get("in_pocket_atom_frac"),
                "qed": prof.get("qed", 0.0), "ertl_sa": prof.get("ertl_sa", 10.0),
            }
            st["evaluated"].append(entry)
            st["seen"].add(smi)
            if not use_pkt:
                st["seen_blind"].add(smi)
                if smi in pkt_by_smi:
                    deltas.append(float(pkt_by_smi[smi]["fold_score"]) - fs)

        if wave == 0 and "boltz2" in orcs and not is_v50:
            w0_hits = sum(
                1 for e in st["evaluated"]
                if e["wave"] == 0 and (e.get("in_pocket_atom_frac") or 0.0) >= 0.50 and (e.get("pocket_ipsae") or 0.0) >= 0.10
            )
            st["need_pkt_w1"] = (w0_hits < 3)
            print(f"  [ADAPTIVE ENTRY {rk}] w0_blind_hits={w0_hits}/12 -> need_pkt_w1={st['need_pkt_w1']}", flush=True)
        if deltas and wave == 2 and st.get("need_pkt_w1", False) and not is_v50:
            st["pkt_shift_delta"] = round(max(0.0, statistics.mean(deltas)), 4)

        blind_only = [e for e in st["evaluated"] if not e.get("used_pkt", False)]
        pool = blind_only if blind_only else st["evaluated"]
        best = max(pool, key=lambda e: e["total_score"])
        top3 = statistics.mean(e["total_score"] for e in sorted(pool, key=lambda e: e["total_score"], reverse=True)[:3])
        st["wave_stats"].append({
            "wave": wave, "used_pkt": use_pkt, "n_eval": len(st["evaluated"]),
            "best_total": round(best["total_score"], 4), "top3_mean": round(top3, 4),
            "gp_loo_r2": prop["loo_r2"],
        })
        _save_run_state(r, st)
        print(
            f"  [{rk:28s} w{wave:02d}] N={len(st['evaluated']):3d} top3={top3:.3f} best={best['total_score']:.3f} "
            f"orcs={ {k: round(v, 3) for k, v in best['oracle_scores'].items()} } LOO={prop['loo_r2']}",
            flush=True,
        )
    print(f"[WAVE {wave:02d} CPU PARSE+UPDATE DONE in {time.monotonic() - t0:.1f}s]", flush=True)

    # Optionally prep next wave immediately inside the SAME CPU job!
    if args.prep_next_wave and (wave + 1) < int(camp.get("n_waves", 9)):
        args_next = argparse.Namespace(**vars(args))
        args_next.wave = wave + 1
        stage_cpu_propose_prep(args_next)


# ---------------------------------------------------------------------------
# Batched High-Fidelity Evaluation Across ALL Campaign Runs (Zero 4-Mol GPU Jobs!)
# ---------------------------------------------------------------------------

def stage_eval_cpu_prep(args: argparse.Namespace) -> None:
    import oracles_extra_v4 as oex
    import oracles_v4 as orc
    import run_phase22_multioracle_search as p22
    import run_phase4_v43 as p4

    camp = _load_campaign(args.campaign_dir)
    shared_cache = Path(camp["shared_cache"])
    msa_dir = Path(camp["msa_dir"])
    chai_msa_root = Path(camp.get("chai_msa_root", str(oex.CHAI_MSA_ROOT)))
    boltz_cache = Path(camp.get("boltz_cache", str(orc.BOLTZ_CACHE)))
    ck_tag = getattr(args, "checkpoint_tag", "") or ""
    max_wave = getattr(args, "max_wave", None)
    eval_runs = list(camp["runs"])
    for er in camp.get("extra_eval_runs", []):
        if er.get("checkpoint_tag", "") == ck_tag:
            eval_runs.append(er)
    all_targets = sorted({r["target"] for r in eval_runs})
    assets = p4.load_assets(camp["fix_dirs"], all_targets)

    ho_bz = shared_cache / "heldout_blind_hf_cache_v410"
    ho_px = shared_cache / "heldout_protenix_base_msa_v47_cache"
    ho_of3 = shared_cache / "openfold3_msa_cache"
    ho_ch = shared_cache / "chai1_msa_cache"

    eval_dir = _eval_dir(args)
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_top_k = int(camp.get("eval_top_k", 3))
    bz_eval_seeds = [int(s) for s in camp.get("bz_eval_seeds", [42, 101])]

    bz_todo_by_seed: dict[int, dict[str, dict]] = {sd: {} for sd in bz_eval_seeds}
    px_todo: dict[str, dict] = {}
    of3_todo: dict[str, dict] = {}
    chai_todo: dict[str, dict] = {}
    per_run_items = []

    for r in eval_runs:
        rd = Path(r["run_dir"])
        r_mw = r.get("max_wave", max_wave)
        r_tag = r.get("out_checkpoint_tag", ck_tag)
        its = p22.build_eval_items(rd, assets, [r["target"]], [r["arm"]], max_wave=r_mw, top_k=eval_top_k)
        per_run_items.append({
            "run_id": r["run_id"], "run_dir": r["run_dir"], "target": r["target"], "arm": r["arm"],
            "max_wave": r_mw, "out_checkpoint_tag": r_tag, "items": its,
        })
        for it in its:
            t, smi = it["target"], it["smi"]
            msa_p = msa_dir / f"{t}.a3m"
            has_msa = bool(msa_p.exists() and msa_p.stat().st_size > 100)
            ch_msa_d = chai_msa_root / t
            has_ch_msa = bool(ch_msa_d.exists() and any(ch_msa_d.glob("*.aligned.pqt")))

            for sd in bz_eval_seeds:
                cid = bz_cache_id(t, smi, False, False, has_msa, 3, 50, sd)
                rp = ho_bz / cid / "result.json"
                ok_cached = False
                if rp.exists():
                    d = json.loads(rp.read_text())
                    sp = d.get("struct_path") or str(ho_bz / cid / "model.pdb")
                    ok_cached = (d.get("status") == "ok" and Path(sp).exists())
                if not ok_cached and cid not in bz_todo_by_seed[sd]:
                    bz_todo_by_seed[sd][cid] = {
                        "cid": cid, "target": t, "smi": smi, "use_pkt": False,
                        "msa_path": str(msa_p.resolve()) if has_msa else None,
                    }

            px_nm, cid = px_cache_ids(t, smi, "protenix_base_default_v1.0.0", 4, 25, 17, has_msa)
            rp = ho_px / cid / "result.json"
            ok_cached = False
            if rp.exists():
                d = json.loads(rp.read_text())
                sp = d.get("struct_path") or str(ho_px / cid / "model.cif")
                ok_cached = (d.get("px_status") == "ok" and Path(sp).exists())
            if not ok_cached and cid not in px_todo:
                px_todo[cid] = {"cid": cid, "px_nm": px_nm, "target": t, "smi": smi, "msa_path": str(msa_p.resolve()) if has_msa else None}

            cid = of3_cache_id(t, smi, 3, 50, 42, has_msa)
            rp = ho_of3 / cid / "result.json"
            if not (rp.exists() and json.loads(rp.read_text()).get("of3_status") == "ok") and cid not in of3_todo:
                of3_todo[cid] = {"cid": cid, "target": t, "smi": smi, "msa_path": str(msa_p.resolve()) if has_msa else None}

            cid = chai_cache_id(t, smi, 3, 100, 42, has_ch_msa)
            rp = ho_ch / cid / "result.json"
            if not (rp.exists() and json.loads(rp.read_text()).get("chai_status") == "ok") and cid not in chai_todo:
                chai_todo[cid] = {
                    "cid": cid, "target": t, "smi": smi, "sequence": assets[t]["sequence"],
                    "msa_dir": str(ch_msa_d.resolve()) if has_ch_msa else None,
                }

    # Pre-stage Boltz-2 HF seeds on CPU
    for sd in bz_eval_seeds:
        todo = bz_todo_by_seed[sd]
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
            _preproc_boltz_on_cpu(ydir, bz_dir / "boltz_out", boltz_cache, seed=sd, threads=args.workers)

    # Pre-stage Protenix HF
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

    # Pre-stage OpenFold3 HF
    if of3_todo:
        of3_dir = eval_dir / "of3"
        of3_dir.mkdir(parents=True, exist_ok=True)
        queries = {}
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

    eval_man: dict = {
        "per_run": per_run_items,
        "eval_top_k": eval_top_k,
        "bz_eval_seeds": bz_eval_seeds,
        "px_cfg": {"model_name": "protenix_base_default_v1.0.0", "cycles": 4, "steps": 25, "seed": 17, "cache_dir": str(ho_px)},
        "of3_cfg": {"recycles": 3, "steps": 50, "seed": 42, "cache_dir": str(ho_of3)},
        "chai_cfg": {"recycles": 3, "steps": 100, "seed": 42, "cache_dir": str(ho_ch)},
        "px_tasks": list(px_todo.values()),
        "of3_tasks": list(of3_todo.values()),
        "chai_tasks": list(chai_todo.values()),
    }
    for sd in bz_eval_seeds:
        eval_man[f"bz_cfg_{sd}"] = {"recycles": 3, "steps": 50, "seed": sd, "cache_dir": str(ho_bz), "boltz_cache": str(boltz_cache)}
        eval_man[f"bz_tasks_{sd}"] = list(bz_todo_by_seed[sd].values())
    (eval_dir / "eval_manifest.json").write_text(json.dumps(eval_man, indent=2))
    bz_summary = ", ".join(f"BZ{sd}={len(eval_man[f'bz_tasks_{sd}'])}" for sd in bz_eval_seeds)
    print(
        f"[EVAL CPU PREP DONE] top_k={eval_top_k}, {bz_summary}, "
        f"PX={len(px_todo)}, OF3={len(of3_todo)}, CHAI={len(chai_todo)}",
        flush=True,
    )


def stage_eval_cpu_finalize(args: argparse.Namespace) -> None:
    import oracles_extra_v4 as oex
    import run_phase22_multioracle_search as p22
    import run_phase4_v43 as p4

    camp = _load_campaign(args.campaign_dir)
    eval_dir = _eval_dir(args)
    man = json.loads((eval_dir / "eval_manifest.json").read_text())
    msa_dir = Path(camp["msa_dir"])
    chai_msa_root = Path(camp.get("chai_msa_root", str(oex.CHAI_MSA_ROOT)))
    all_targets = sorted({e["target"] for e in man["per_run"]})
    assets = p4.load_assets(camp["fix_dirs"], all_targets)

    eval_top_k = int(man.get("eval_top_k", camp.get("eval_top_k", 3)))
    bz_eval_seeds = [int(s) for s in man.get("bz_eval_seeds", camp.get("bz_eval_seeds", [42, 101]))]

    # Parse all newly folded HF complexes in parallel on CPU
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sd in bz_eval_seeds:
            tlist = man.get(f"bz_tasks_{sd}", [])
            if tlist:
                cfg = man[f"bz_cfg_{sd}"]
                jobs = [(it, str(eval_dir / f"bz_s{sd}" / "boltz_out"), cfg["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in tlist]
                res = list(ex.map(_parse_one_bz, jobs))
                print(f"  [EVAL PARSE BZ s{sd}] {sum(1 for _, d in res if d.get('status') == 'ok')}/{len(res)} ok", flush=True)
        if man.get("px_tasks"):
            jobs = [(it, str(eval_dir / "px" / "px_out"), man["px_cfg"]["cache_dir"], 17, assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"]) for it in man["px_tasks"]]
            res = list(ex.map(_parse_one_px, jobs))
            print(f"  [EVAL PARSE PX] {sum(1 for _, d in res if d.get('px_status') == 'ok')}/{len(res)} ok", flush=True)
        if man.get("of3_tasks"):
            jobs = [(it, str(eval_dir / "of3" / "of3_out"), man["of3_cfg"]["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in man["of3_tasks"]]
            res = list(ex.map(_parse_one_of3, jobs))
            print(f"  [EVAL PARSE OF3] {sum(1 for _, d in res if d.get('of3_status') == 'ok')}/{len(res)} ok", flush=True)
        if man.get("chai_tasks") and (eval_dir / "chai" / "gpu_results.json").exists():
            ch_gpu = json.loads((eval_dir / "chai" / "gpu_results.json").read_text())
            jobs = [(it, ch_gpu.get(it["cid"], {}), man["chai_cfg"]["cache_dir"], assets[it["target"]]["sequence"], assets[it["target"]]["pocket_positions"], True) for it in man["chai_tasks"]]
            res = list(ex.map(_parse_one_chai, jobs))
            print(f"  [EVAL PARSE CHAI] {sum(1 for _, d in res if d.get('chai_status') == 'ok')}/{len(res)} ok", flush=True)

    # Write per-run eval_{px,of3,chai1}_msa.json from shared caches, then call p22.run_eval_cpu_and_finalize!
    ho_px = Path(man["px_cfg"]["cache_dir"])
    ho_of3 = Path(man["of3_cfg"]["cache_dir"])
    ho_ch = Path(man["chai_cfg"]["cache_dir"])

    for entry in man["per_run"]:
        rd = Path(entry["run_dir"])
        r_tag = entry.get("out_checkpoint_tag", getattr(args, "checkpoint_tag", "") or "")
        r_mw = entry.get("max_wave", getattr(args, "max_wave", None))
        sfx = f"_{r_tag}" if r_tag else ""
        px_out, of3_out, ch_out = {}, {}, {}
        for it in entry["items"]:
            k, t, smi = it["key"], it["target"], it["smi"]
            has_msa = bool((msa_dir / f"{t}.a3m").exists() and (msa_dir / f"{t}.a3m").stat().st_size > 100)
            has_ch_msa = bool((chai_msa_root / t).exists() and any((chai_msa_root / t).glob("*.aligned.pqt")))
            _, px_cid = px_cache_ids(t, smi, "protenix_base_default_v1.0.0", 4, 25, 17, has_msa)
            if (ho_px / px_cid / "result.json").exists():
                px_out[k] = json.loads((ho_px / px_cid / "result.json").read_text())
            of3_cid = of3_cache_id(t, smi, 3, 50, 42, has_msa)
            if (ho_of3 / of3_cid / "result.json").exists():
                of3_out[k] = json.loads((ho_of3 / of3_cid / "result.json").read_text())
            ch_cid = chai_cache_id(t, smi, 3, 100, 42, has_ch_msa)
            if (ho_ch / ch_cid / "result.json").exists():
                ch_out[k] = json.loads((ho_ch / ch_cid / "result.json").read_text())
        if px_out:
            (rd / f"eval_px_msa{sfx}.json").write_text(json.dumps(px_out, indent=2))
        if of3_out:
            (rd / f"eval_of3_msa{sfx}.json").write_text(json.dumps(of3_out, indent=2))
        if ch_out:
            (rd / f"eval_chai1_msa{sfx}.json").write_text(json.dumps(ch_out, indent=2))

        fin_args = argparse.Namespace(
            run_dir=rd,
            shared_cache=Path(camp["shared_cache"]),
            zinc=Path(camp["zinc"]),
            fix_dirs=camp["fix_dirs"],
            msa_dir=msa_dir,
            workers=args.workers,
        )
        p22.run_eval_cpu_and_finalize(
            fin_args, [entry["target"]], [entry["arm"]],
            checkpoint_tag=r_tag, max_wave=r_mw,
            top_k=eval_top_k, bz_seeds=tuple(bz_eval_seeds),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=[
            "cpu_propose_prep", "cpu_chai_prep",
            "gpu_boltz2", "gpu_protenix", "gpu_openfold3", "gpu_chai1",
            "cpu_parse_update",
            "eval_cpu_prep", "eval_chai_prep",
            "eval_gpu_boltz2", "eval_gpu_protenix", "eval_gpu_openfold3", "eval_gpu_chai1",
            "eval_cpu_finalize",
        ],
        required=True,
    )
    ap.add_argument("--campaign-dir", type=Path, required=True)
    ap.add_argument("--wave", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dl-workers", type=int, default=4)
    ap.add_argument("--prep-next-wave", action="store_true")
    ap.add_argument("--checkpoint-tag", type=str, default="")
    ap.add_argument("--max-wave", type=int, default=None)
    args = ap.parse_args()
    args.eval_mode = args.stage.startswith("eval_")

    if args.stage == "cpu_propose_prep":
        stage_cpu_propose_prep(args)
    elif args.stage in ("cpu_chai_prep", "eval_chai_prep"):
        stage_cpu_chai_prep(args)
    elif args.stage == "gpu_boltz2":
        wdir = args.campaign_dir / f"wave_{args.wave:02d}"
        man = json.loads((wdir / "wave_manifest.json").read_text())
        _run_gpu_boltz2_dir(wdir / "bz", man["bz_cfg"], len(man["bz_tasks"]), num_workers=args.dl_workers)
    elif args.stage == "gpu_protenix":
        wdir = args.campaign_dir / f"wave_{args.wave:02d}"
        man = json.loads((wdir / "wave_manifest.json").read_text())
        _run_gpu_protenix_dir(wdir / "px", man["px_cfg"], len(man["px_tasks"]), num_workers=args.dl_workers)
    elif args.stage == "gpu_openfold3":
        wdir = args.campaign_dir / f"wave_{args.wave:02d}"
        man = json.loads((wdir / "wave_manifest.json").read_text())
        _run_gpu_openfold3_dir(wdir / "of3", man["of3_cfg"], len(man["of3_tasks"]), num_workers=args.dl_workers)
    elif args.stage == "gpu_chai1":
        wdir = args.campaign_dir / f"wave_{args.wave:02d}"
        man = json.loads((wdir / "wave_manifest.json").read_text())
        _run_gpu_chai1_dir(wdir / "chai", man["chai_cfg"], man["chai_tasks"])
    elif args.stage == "cpu_parse_update":
        stage_cpu_parse_update(args)
    elif args.stage == "eval_cpu_prep":
        stage_eval_cpu_prep(args)
    elif args.stage == "eval_gpu_boltz2":
        edir = _eval_dir(args)
        man = json.loads((edir / "eval_manifest.json").read_text())
        for sd in man.get("bz_eval_seeds", [42, 101]):
            _run_gpu_boltz2_dir(edir / f"bz_s{sd}", man[f"bz_cfg_{sd}"], len(man[f"bz_tasks_{sd}"]), num_workers=args.dl_workers)
    elif args.stage == "eval_gpu_protenix":
        edir = _eval_dir(args)
        man = json.loads((edir / "eval_manifest.json").read_text())
        _run_gpu_protenix_dir(edir / "px", man["px_cfg"], len(man["px_tasks"]), num_workers=args.dl_workers)
    elif args.stage == "eval_gpu_openfold3":
        edir = _eval_dir(args)
        man = json.loads((edir / "eval_manifest.json").read_text())
        _run_gpu_openfold3_dir(edir / "of3", man["of3_cfg"], len(man["of3_tasks"]), num_workers=args.dl_workers)
    elif args.stage == "eval_gpu_chai1":
        edir = _eval_dir(args)
        man = json.loads((edir / "eval_manifest.json").read_text())
        _run_gpu_chai1_dir(edir / "chai", man["chai_cfg"], man["chai_tasks"])
    elif args.stage == "eval_cpu_finalize":
        stage_eval_cpu_finalize(args)


if __name__ == "__main__":
    main()
