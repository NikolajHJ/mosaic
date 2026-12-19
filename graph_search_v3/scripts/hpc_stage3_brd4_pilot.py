"""Stage 3 Pilot 1 (DTU HPC A100): Long-Horizon Convergence, Path-Independence, Ensemble Loss & Charge Ablation on BRD4 (3MXF).

Answers 5 core research questions cleanly on a focused pilot (3 independent starts x 5 arms = 15 runs,
up to 150 rounds x 4 evals/round with early stop after 25 stalled rounds):
  Starts (strictly zero-leakage):
    - blank_c25:    CCCCCCCCCCCCCCCCCCCCCCCCC
    - benzene:      c1ccccc1
    - rand_viable:  Oc1nc2ccccc2cc1N1CCOCC1  (target-blind random viable scaffold)
  Arms:
    1. pxbase_neutral:       Protenix Base v1.0.0 pocket_loss + chem_pen
    2. lin_pxbase_vina:      Linear sum (pocket_loss + 0.18 * vina + chem_pen)
    3. log_ens_neutral:      Log-product / geometric ensemble of (Protenix Base contact, Vina, GNINA CNNaffinity) - neutral
    4. log_ens_charged:      Same log-product ensemble with realistic formal charges enabled (toggle_charge + nitro/carboxylate)
    5. vina_cnn_neutral:     Ablation without Protenix (Vina + GNINA CNNaffinity log-product, neutral)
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

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"

import numpy as np
import torch
from ml_collections import ConfigDict
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures" / "brd4"
DEST = Path("/work3/s224177/research_v3_20261218/stage3_brd4_pilot")
GNINA = SCORING / "dock_binary.sh"
PX_CKPT_DIR = SCORING / "cache" / "protenix" / "checkpoint"

import hard_native
from configs.configs_base import configs as base_cfg
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from full_grammar_graph_v3 import (
    AdaptiveOpBandit,
    chem_profile,
    draw_edit_v3,
    drug_likeness_penalty,
)
from native_forward import contact_matrix, scores
from protenix.config.config import parse_configs
from protenix.model.protenix import Protenix
from protenix.utils.seed import seed_everything

pkt = json.loads((FIX / "pocket.json").read_text())
SEQ = pkt["protein_sequence"]
hard_native.SEQUENCES[hashlib.sha256(SEQ.encode()).hexdigest()] = "brd4"

STARTS = [
    {"id": "blank_c25", "smiles": "C" * 25},
    {"id": "benzene", "smiles": "c1ccccc1"},
    {"id": "rand_viable", "smiles": "Oc1nc2ccccc2cc1N1CCOCC1"},
]


def load_protenix_base(device: str = "cuda"):
    model_name = "protenix_base_default_v1.0.0"
    config = parse_configs(
        {**base_cfg, "data": data_configs, **inference_configs, "model_name": model_name},
        fill_required_with_null=True,
    )
    config.update(ConfigDict(model_configs[model_name]))
    config.seeds = [17]
    config.model.N_cycle = 4
    config.sample_diffusion.N_sample = 1
    config.sample_diffusion.N_step = 25
    config.dtype = "bf16"
    config.use_msa = False
    config.use_template = False
    config.use_rna_msa = False
    config.use_seeds_in_json = False
    config.triangle_attention = "torch"
    config.triangle_multiplicative = "torch"
    config.enable_diffusion_shared_vars_cache = True
    config.enable_efficient_fusion = False
    config.enable_tf32 = False
    config.need_atom_confidence = True
    config.sample_diffusion.guidance.enable = False
    model = Protenix(config)
    ckpt = torch.load(PX_CKPT_DIR / f"{model_name}.pt", map_location="cpu", weights_only=False)
    params = {k.removeprefix("module."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(params, strict=False)
    model.eval()
    return model.to(device=device, dtype=torch.bfloat16)


def _dock_one(args):
    smi, cache_dir_str, fix_dir_str, gnina_str = args
    cache_dir = Path(cache_dir_str)
    fix_dir = Path(fix_dir_str)
    h = hashlib.sha256(smi.encode()).hexdigest()[:20]
    folder = cache_dir / h
    rpath = folder / "gnina_disc.json"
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
            gnina_str,
            "-r", str(fix_dir / "protein.pdb"),
            "-l", str(in_sdf),
            "--autobox_ligand", str(fix_dir / "reference.sdf"),
            "--autobox_add", "4",
            "--cnn_scoring", "rescore",
            "--scoring", "vina",
            "--no_gpu",
            "--seed", "6121703",
            "--cpu", "2",
            "--exhaustiveness", "4",
            "--num_modes", "1",
            "-o", str(out_sdf),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
        pose = Chem.SDMolSupplier(str(out_sdf))[0]
        if pose is None:
            raise ValueError("no_pose")
        res = {
            "status": "ok",
            "vina": float(pose.GetProp("minimizedAffinity")),
            "cnn_score": float(pose.GetProp("CNNscore")),
            "cnn_affinity": float(pose.GetProp("CNNaffinity")),
        }
    except Exception as e:
        res = {"status": "failed", "reason": str(e)}
    rpath.write_text(json.dumps(res))
    return smi, res


class ProtenixBaseCache:
    def __init__(self, model, cache_dir: Path):
        self.model = model
        self.cache_dir = cache_dir
        self.tmp = cache_dir / "tmp"
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.tmp.mkdir(exist_ok=True, parents=True)
        self.device = next(model.parameters()).device
        self.pocket = torch.tensor([r["sequence_position"] - 1 for r in pkt["residues"]], device=self.device)
        self.mem = {}

    def score(self, smi: str) -> dict:
        if smi in self.mem:
            return self.mem[smi]
        h = hashlib.sha256(smi.encode()).hexdigest()[:20]
        cpath = self.cache_dir / f"pxb_{h}.json"
        if cpath.exists():
            res = json.loads(cpath.read_text())
            self.mem[smi] = res
            return res
        try:
            with torch.no_grad():
                x, _, _, _, _, chunk = hard_native.ordered_features(self.model, smi, SEQ, self.tmp)
                seed_everything(17, deterministic=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, z = self.model.get_pairformer_output(x, 4, inplace_safe=False, chunk_size=chunk, mc_dropout=False)
                    mat = contact_matrix(self.model, z.float(), len(SEQ), self.pocket)
                contact, pocket_loss = scores(mat).cpu().tolist()
            res = {"status": "ok", "contact": float(contact), "pocket_loss": float(pocket_loss)}
        except Exception as e:
            res = {"status": "failed", "reason": str(e)}
        cpath.write_text(json.dumps(res))
        self.mem[smi] = res
        return res


def compute_objective(arm: str, px: dict | None, gn: dict | None, pen: float) -> float:
    """Lower is better across all arms."""
    if arm == "pxbase_neutral":
        return px["pocket_loss"] + pen
    if arm == "lin_pxbase_vina":
        return px["pocket_loss"] + 0.18 * gn["vina"] + pen
    if arm in ("log_ens_neutral", "log_ens_charged"):
        # Log-product (negative weighted sum of logs of positive sub-scores):
        # Prevents cheating by maximizing one metric while another collapses!
        # Sub-scores mapped smoothly to positive (0.05..inf):
        #   s_px   = max(0.02, px_contact)            (typical 0.10..0.80)
        #   s_vina = max(0.10, -gn_vina - 4.0)        (typical 1.0..8.5)
        #   s_cnn  = max(0.10, gn_cnn_affinity - 3.0) (typical 1.0..5.5)
        s_px = max(0.02, px["contact"])
        s_vina = max(0.10, -gn["vina"] - 4.0)
        s_cnn = max(0.10, gn["cnn_affinity"] - 3.0)
        # Minimize negative log-geometric mean + chemistry penalty
        return -(0.40 * math.log(s_px) + 0.35 * math.log(s_vina) + 0.25 * math.log(s_cnn)) + 0.6 * pen
    if arm == "vina_cnn_neutral":
        s_vina = max(0.10, -gn["vina"] - 4.0)
        s_cnn = max(0.10, gn["cnn_affinity"] - 3.0)
        return -(0.55 * math.log(s_vina) + 0.45 * math.log(s_cnn)) + 0.6 * pen
    raise ValueError(arm)


def run_arm(arm: str, allow_charges: bool, px_cache: ProtenixBaseCache, gnina_cache: Path, pool: ProcessPoolExecutor, max_rounds: int = 150, evals_per_round: int = 4, patience: int = 25):
    need_px = arm != "vina_cnn_neutral"
    need_gn = arm != "pxbase_neutral"
    print(f"\n=== STAGE 3 BRD4 ARM: {arm} (charges={allow_charges}, max_rounds={max_rounds}, patience={patience}) ===", flush=True)
    ref_mol = Chem.SDMolSupplier(str(FIX / "reference.sdf"))[0]
    jq1_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    def eval_batch(smis: list[str]) -> dict:
        gn_map = {}
        if need_gn:
            jobs = [(s, str(gnina_cache), str(FIX), str(GNINA)) for s in smis]
            if len(jobs) > 1:
                for s, res in pool.map(_dock_one, jobs):
                    gn_map[s] = res
            else:
                s, res = _dock_one(jobs[0])
                gn_map[s] = res
        out = {}
        for s in smis:
            try:
                pen = drug_likeness_penalty(s, max_atoms=38)
                px = px_cache.score(s) if need_px else None
                if need_px and px.get("status") != "ok":
                    continue
                gn = gn_map[s] if need_gn else None
                if need_gn and gn.get("status") != "ok":
                    continue
                obj = compute_objective(arm, px, gn, pen)
                out[s] = (obj, {
                    "px_cont": None if not px else round(px["contact"], 4),
                    "px_loss": None if not px else round(px["pocket_loss"], 4),
                    "vina": None if not gn else round(gn["vina"], 3),
                    "cnn_aff": None if not gn else round(gn["cnn_affinity"], 3),
                    "pen": round(pen, 4),
                })
            except Exception:
                continue
        return out

    runs = []
    raw_direct, raw_final, raw_total = 0, 0, 0
    arm_seed = abs(hash(arm)) % 1000000

    for idx, row in enumerate(STARTS):
        smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(row["smiles"]), isomericSmiles=True)
        ev0 = eval_batch([smi0])
        if smi0 not in ev0:
            print(f"  [{arm}] {row['id']} INIT FAILED", flush=True)
            continue
        cur = smi0
        cur_obj, cur_info = ev0[smi0]
        obj0 = cur_obj
        seen = {smi0}
        bandit = AdaptiveOpBandit(allow_charges=allow_charges)
        stall = 0
        acc_cnt = 0
        history = []

        def snap(step_i, acc, op_lbl, smi, obj_v, info):
            cp = chem_profile(smi)
            m = Chem.MolFromSmiles(smi)
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            jq1_sim = round(float(DataStructs.TanimotoSimilarity(jq1_fp, fp)), 4)
            return {
                "step": step_i, "acc": acc, "op": op_lbl, "smi": smi,
                "obj": round(obj_v, 4), **info, "jq1_sim": jq1_sim,
                "atoms": cp["atoms"], "rings": cp["rings"], "arom": cp["aromatic_rings"],
                "qed": cp["qed"], "sa": cp["sa_proxy"], "logp": cp["logp"], "net_chg": cp["net_charge"],
            }

        history.append(snap(0, True, "Start", smi0, cur_obj, cur_info))

        for rnd in range(max_rounds):
            if stall >= patience:
                break
            rng = random.Random(20261219 + arm_seed + 10000 * idx + 41 * rnd)
            chosen_ops = bandit.select_batch(cur, evals_per_round, rng, max_atoms=38)
            props = []
            used_set = set()
            for req_op in chosen_ops:
                raw_total += 1
                cand, used_op, ok = draw_edit_v3(cur, req_op, rng, allow_charges=allow_charges, max_atoms=38)
                if ok:
                    raw_direct += 1
                if cand:
                    raw_final += 1
                if cand and stall >= 4 and rng.random() < 0.5:
                    op2 = rng.choice(bandit.ops)
                    c2, u2, _ = draw_edit_v3(cand, op2, rng, allow_charges=allow_charges, max_atoms=38)
                    if c2 and c2 != cur:
                        cand, used_op = c2, f"{used_op}+{u2}"
                if cand and cand not in seen and cand not in used_set:
                    props.append((cand, used_op))
                    used_set.add(cand)

            if not props:
                stall += 1
                continue

            ev = eval_batch([p[0] for p in props])
            best_c, best_obj, best_info, best_op = None, cur_obj, None, None
            for cand, used_op in props:
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if cand not in ev:
                    bandit.update(base_op, 0.0)
                    continue
                val, info = ev[cand]
                gain = max(0.0, cur_obj - val)
                bandit.update(base_op, gain * 3.0)
                if val < best_obj - 0.001:
                    best_obj, best_c, best_info, best_op = val, cand, info, used_op

            if best_c is not None:
                cur, cur_obj, cur_info = best_c, best_obj, best_info
                acc_cnt += 1
                stall = 0
                history.append(snap(rnd + 1, True, best_op, cur, cur_obj, cur_info))
            else:
                stall += 1

        final_s = history[-1]
        runs.append({
            "id": row["id"], "start": smi0, "end": cur,
            "rounds_run": rnd + 1, "accepted": acc_cnt,
            "start_obj": round(obj0, 4), "end_obj": round(cur_obj, 4),
            "final": final_s, "history": history,
        })
        print(
            f"  [{arm}] {row['id']:11s} rnds={rnd+1:3d} acc={acc_cnt:2d} obj {obj0:.2f}->{cur_obj:.2f} "
            f"pxC={final_s['px_cont']} vina={final_s['vina']} cnn={final_s['cnn_aff']} "
            f"jq1_sim={final_s['jq1_sim']:.3f} QED={final_s['qed']:.2f} SA={final_s['sa']:.2f} chg={final_s['net_chg']}",
            flush=True,
        )

    return {
        "arm": arm, "allow_charges": allow_charges,
        "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
        "runs": runs,
    }


def main():
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    DEST.mkdir(exist_ok=True, parents=True)

    model = load_protenix_base("cuda")
    px_cache = ProtenixBaseCache(model, DEST / "px_base_cache")
    gnina_cache = DEST / "gnina_disc_cache"
    gnina_cache.mkdir(exist_ok=True)

    arms_cfg = [
        ("pxbase_neutral", False),
        ("lin_pxbase_vina", False),
        ("log_ens_neutral", False),
        ("log_ens_charged", True),
        ("vina_cnn_neutral", False),
    ]
    all_res = {}
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for arm_name, chg in arms_cfg:
            res = run_arm(arm_name, chg, px_cache, gnina_cache, pool, max_rounds=150, evals_per_round=4, patience=25)
            all_res[arm_name] = res
            (DEST / f"arm_{arm_name}.json").write_text(json.dumps(res, indent=2))

    all_res["elapsed_s"] = round(time.monotonic() - t0, 1)
    (DEST / "stage3_brd4_all.json").write_text(json.dumps(all_res, indent=2))
    print(f"STAGE 3 BRD4 PILOT OPT COMPLETE ({all_res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
