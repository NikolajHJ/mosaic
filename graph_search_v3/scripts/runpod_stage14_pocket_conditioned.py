"""Stage 14 (RunPod Batched Ablation): Pocket-Conditioned Boltz-2 Optimization vs. Blind Boltz-2 Optimization.

Directly tests Oscar's hypothesis:
  - During OPTIMIZATION: pass Boltz-2's native `constraints: - pocket:` (using exact 1-indexed pocket
    residue positions from `pocket.json`, matching the exact same binding site already given to GNINA)
    so BOTH GNINA and Boltz-2 target the exact same binding pocket on large multi-pocket proteins
    (`5L2M` 493 aa, `2V3D` 497 aa, `4ZZN` 338 aa) as well as our small single-pocket control (`BRD4` 127 aa).
  - During STRICT HELD-OUT EVALUATION: STRIP the pocket constraint completely! Evaluate every final
    winner using UNCONSTRAINED BLIND `Boltz-2 (seed=42, 3 rec / 50 steps)` + UNCONSTRAINED BLIND unseen
    `Protenix Base v1.0.0` + 2-seed held-out `GNINA` + exact Stage 8 3D Clash + `PAINS+Brenk` + `PktJacc`
    vs. the real crystal complex, proving whether pocket-conditioned search produces ligands that
    spontaneously bind the intended pocket when folded blind!

Roster (10 zero-leakage trajectories, m=16, patience=6):
  - Pocket-Conditioned Two-Tier v3.3 (`GNINA + Pocket-Boltz-2`, 8 runs):
      5L2M (benz, c25), 2V3D (benz, c25), 4ZZN (benz, c25), BRD4 (benz, c25)
  - Pocket-Conditioned Boltz-2 Only (`zero Vina/CNN`, 2 runs):
      4ZZN (benz), 5L2M (benz) -> tests whether pocket conditioning fixes blind Boltz-only's PktJacc=0.00!
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import full_grammar_graph_v3_patched as fg
import runpod_stage11_suite as s11
import runpod_stage12_cross_oracle as s12

WORK14 = Path(os.environ.get("STAGE14_WORK", "/workspace/stage14"))
FIX = Path(os.environ.get("STAGE11_FIX", "/workspace/fixtures"))
MAX_MACRO = int(os.environ.get("STAGE14_MAX_MACRO", "16"))
PATIENCE = int(os.environ.get("STAGE14_PATIENCE", "6"))
INNER_ROUNDS = int(os.environ.get("STAGE14_INNER_ROUNDS", "8"))

ROSTER_14 = [
    ("s14_pkt_5l2m_benz",       "pkt_v33",    "5l2m", "benzene"),
    ("s14_pkt_5l2m_c25",        "pkt_v33",    "5l2m", "blank_c25"),
    ("s14_pkt_2v3d_benz",       "pkt_v33",    "2v3d", "benzene"),
    ("s14_pkt_2v3d_c25",        "pkt_v33",    "2v3d", "blank_c25"),
    ("s14_pkt_4zzn_benz",       "pkt_v33",    "4zzn", "benzene"),
    ("s14_pkt_4zzn_c25",        "pkt_v33",    "4zzn", "blank_c25"),
    ("s14_pkt_brd4_benz",       "pkt_v33",    "brd4", "benzene"),
    ("s14_pkt_brd4_c25",        "pkt_v33",    "brd4", "blank_c25"),
    ("s14_pkt_bzonly_4zzn_benz","pkt_bzonly", "4zzn", "benzene"),
    ("s14_pkt_bzonly_5l2m_benz","pkt_bzonly", "5l2m", "benzene"),
]


def write_pocket_boltz_yaml(path: Path, seq: str, smi: str, pocket_positions: list[int], max_dist: float = 6.0) -> None:
    contacts_str = ", ".join(f"[A, {p}]" for p in pocket_positions)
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
        "constraints:\n"
        "  - pocket:\n"
        "      binder: B\n"
        f"      contacts: [{contacts_str}]\n"
        f"      max_distance: {max_dist}\n"
        "      force: false\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )


def pkt_bz_cid(tname: str, smi: str) -> str:
    return f"{tname}_pkt_{hashlib.sha256(f'pkt6:{tname}:{smi}'.encode()).hexdigest()[:16]}"


def main():
    t_all = time.monotonic()
    WORK14.mkdir(exist_ok=True, parents=True)
    bz_cache = WORK14 / "boltz_pkt_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    n_workers = int(os.environ.get("STAGE11_WORKERS", "8"))
    gn_cpus = int(os.environ.get("STAGE11_GNINA_CPU", "4"))
    chunk_sz = int(os.environ.get("STAGE11_DOCK_CHUNK", "6"))
    print(f"=== STAGE 14 POCKET-CONDITIONED BOLTZ-2 SUITE === workers={n_workers} gn_cpus={gn_cpus} chunk={chunk_sz} max_m={MAX_MACRO}", flush=True)

    # Load target assets including exact 1-indexed pocket residue positions
    assets = {}
    for _, _, t, _ in ROSTER_14:
        if t not in assets:
            td = FIX / t
            pjson = json.loads((td / "pocket.json").read_text())
            seq = pjson["protein_sequence"]
            ppos = sorted({int(r["sequence_position"]) for r in pjson["residues"]})
            rm = Chem.SDMolSupplier(str(td / "reference.sdf"))[0]
            rfp = AllChem.GetMorganFingerprintAsBitVect(rm, 2, nBits=2048)
            assets[t] = (str(td / "protein.pdb"), str(td / "reference.sdf"), seq, rfp, ppos)
            (WORK14 / "gnina_cache" / t).mkdir(exist_ok=True, parents=True)
            print(f"  [TARGET {t:4s}] seq_len={len(seq)} pocket_residues={len(ppos)}", flush=True)

    def score_pocket_boltz_wave(pairs: list[tuple[str, str]], tag: str) -> dict[tuple[str, str], dict]:
        out, todo = {}, {}
        wdir = WORK14 / "waves" / tag
        ydir = wdir / "yamls"
        ydir.mkdir(exist_ok=True, parents=True)
        for old in ydir.glob("*.yaml"):
            old.unlink()
        for t, smi in pairs:
            cid = pkt_bz_cid(t, smi)
            rp = bz_cache / cid / "boltz_pkt.json"
            if rp.exists():
                d = json.loads(rp.read_text())
                if d.get("status") == "ok":
                    out[(t, smi)] = d
                    continue
            if cid not in todo:
                write_pocket_boltz_yaml(ydir / f"{cid}.yaml", assets[t][2], smi, assets[t][4])
                todo[cid] = (t, smi)
        if todo:
            dt = s11.run_boltz_batch(ydir, wdir / "boltz_out", recycles=1, steps=20, seed=29, write_pae=False)
            print(f"  [GPU PKT-BOLTZ {tag}] {len(todo)} pocket-conditioned complexes in {dt}s ({dt/len(todo):.1f}s/complex)", flush=True)
            for cid, (t, smi) in todo.items():
                pdirs = list((wdir / "boltz_out").glob(f"boltz_results_*/predictions/{cid}"))
                res = {"status": "failed"}
                if pdirs:
                    af, cf = list(pdirs[0].glob("affinity_*.json")), list(pdirs[0].glob("confidence_*.json"))
                    if af and cf:
                        ad, cd = json.loads(af[0].read_text()), json.loads(cf[0].read_text())
                        res = {
                            "status": "ok",
                            "iptm": float(cd["iptm"]), "ptm": float(cd["ptm"]),
                            "confidence_score": float(cd["confidence_score"]),
                            "aff_prob": float(ad["affinity_probability_binary"]),
                            "aff_val": float(ad["affinity_pred_value"]),
                        }
                (bz_cache / cid).mkdir(exist_ok=True, parents=True)
                (bz_cache / cid / "boltz_pkt.json").write_text(json.dumps(res, indent=2))
                out[(t, smi)] = res
        return out

    # Initialize all 10 trajectories
    trajs = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        init_by_prot: dict[str, list[str]] = {}
        init_bz = []
        for lbl, arm, t, sid in ROSTER_14:
            smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(s11.STARTS[sid]), isomericSmiles=True)
            init_bz.append((t, smi0))
            if arm == "pkt_v33":
                init_by_prot.setdefault(t, []).append(smi0)

        gn_init, cnn_init = {}, {}
        for t, smis in init_by_prot.items():
            uniq = list(dict.fromkeys(smis))
            pdb_s, sdf_s, _, _, _ = assets[t]
            gnc = str(WORK14 / "gnina_cache" / t)
            gn_init[t] = s11._dock_batch_protein((t, uniq, gnc, pdb_s, sdf_s, gn_cpus))
            cnn_init[t] = s11._cnn_batch_protein(t, uniq, gnc, pdb_s, sdf_s)
        bz_init = score_pocket_boltz_wave(list(set(init_bz)), "wave_000_init")

        for lbl, arm, t, sid in ROSTER_14:
            smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(s11.STARTS[sid]), isomericSmiles=True)
            gn0 = gn_init.get(t, {}).get(smi0, {"status": "ok", "vina": 0.0})
            cnn0 = cnn_init.get(t, {}).get(smi0, {"status": "ok", "cnn_score": 0.0, "cnn_affinity": 0.0})
            bz0 = bz_init[(t, smi0)]
            pen0, sa0 = s11.ertl_penalty(smi0)
            ov0 = s11.outer_score_boltz_only(bz0, pen0) if arm == "pkt_bzonly" else s11.outer_score_v33(gn0, cnn0, bz0, pen0)
            trajs[lbl] = {
                "label": lbl, "arm": arm, "target": t, "start_id": sid, "smi0": smi0,
                "beam": [(ov0, smi0, gn0, cnn0, bz0)], "seen": {smi0},
                "history": [{"macro": 0, "op": "Start", "smi": smi0, "outer": round(ov0, 4),
                             "vina": round(gn0.get("vina", 0.0), 3), "cnn": cnn0.get("cnn_score", 0.0),
                             "iptm": round(bz0["iptm"], 4), "aff_prob": round(bz0["aff_prob"], 4), "sa": sa0}],
                "bandit": fg.AdaptiveOpBandit(allow_charges=False), "m_step": 0, "stall": 0,
            }
            print(f"  [INIT {lbl:24s}] outer={ov0:.3f} Vina={gn0.get('vina',0):.2f} pkt_ipTM={bz0['iptm']:.3f} pkt_AffP={bz0['aff_prob']:.3f}", flush=True)

        # Lockstep pocket-conditioned optimization waves
        for wave in range(1, MAX_MACRO + 1):
            active = [tr for tr in trajs.values() if tr["stall"] < PATIENCE and tr["m_step"] < MAX_MACRO]
            if not active:
                break
            tw = time.monotonic()
            print(f"\n=== STAGE 14 WAVE {wave:02d}/{MAX_MACRO} | active={len(active)} ===", flush=True)

            vina_runners = []
            bzonly_sl = {}
            for tr in active:
                tr["m_step"] += 1
                lseed = int(hashlib.md5(tr["label"].encode()).hexdigest()[:8], 16) % 100000
                pidx = 0 if (len(tr["beam"]) == 1 or tr["stall"] == 0) else (tr["stall"] % len(tr["beam"]))
                _, in_cur, in_gn, _, _ = tr["beam"][pidx]
                if tr["arm"] == "pkt_bzonly":
                    rng = random.Random(202612264 + lseed + 1000 * tr["m_step"])
                    chosen_ops = tr["bandit"].select_batch(in_cur, 4, rng, max_atoms=38)
                    _, pb = s11.alert_counts(in_cur)
                    sl, used = [], set()
                    for req_op in chosen_ops:
                        for _ in range(8):
                            cand, uop, _ = fg.draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                            if cand and tr["stall"] >= 2 and rng.random() < 0.55:
                                op2 = rng.choice(tr["bandit"].ops)
                                c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                                if c2 and c2 != in_cur:
                                    cand, uop = c2, f"{uop}+{u2}"
                            if not cand or cand in tr["seen"] or cand in used:
                                continue
                            if not s11.passes_monotonic_gate(cand, pb):
                                continue
                            tr["seen"].add(cand); used.add(cand)
                            sl.append((cand, {"status": "ok", "vina": 0.0}, uop))
                            break
                    bzonly_sl[tr["label"]] = sl
                else:
                    p_in, _ = s11.ertl_penalty(in_cur)
                    vina_runners.append({
                        "tr": tr, "lseed": lseed, "in_cur": in_cur, "in_gn": in_gn,
                        "in_val": (-0.28 * in_gn["vina"]) - (0.85 * p_in),
                        "in_stall": 0, "top_pool": {},
                    })

            if vina_runners:
                for ir in range(INNER_ROUNDS):
                    by_prot: dict[str, list[str]] = {}
                    flat_meta = []
                    for ridx, r in enumerate(vina_runners):
                        tr = r["tr"]
                        rng = random.Random(202612264 + r["lseed"] + 1000 * tr["m_step"] + 31 * ir)
                        chosen_ops = tr["bandit"].select_batch(r["in_cur"], 4, rng, max_atoms=38)
                        _, pb = s11.alert_counts(r["in_cur"])
                        used, props = set(), []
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
                                props.append((cand, uop)); used.add(cand)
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
                        pdb_s, sdf_s, _, _, _ = assets[t_j]
                        gnc = str(WORK14 / "gnina_cache" / t_j)
                        for ci in range(0, len(uniq), chunk_sz):
                            batch_tasks.append((t_j, uniq[ci:ci + chunk_sz], gnc, pdb_s, sdf_s, gn_cpus))
                    dock_lookup = {}
                    for targ, bmap in zip(batch_tasks, pool.map(s11._dock_batch_protein, batch_tasks)):
                        for smi_k, gn_v in bmap.items():
                            dock_lookup[(targ[0], smi_k)] = gn_v
                    by_r: dict[int, list] = {}
                    for ridx, cand, uop, pb in flat_meta:
                        by_r.setdefault(ridx, []).append((cand, uop, pb, dock_lookup.get((vina_runners[ridx]["tr"]["target"], cand), {"status": "failed"})))
                    for ridx, items_r in by_r.items():
                        r = vina_runners[ridx]
                        tr = r["tr"]
                        best_in, best_c, best_gn = r["in_val"], None, None
                        bm_smis = {b[1] for b in tr["beam"]}
                        for cand, uop, pb, gn in items_r:
                            tr["seen"].add(cand)
                            bop = uop.split("+")[0]
                            if gn.get("status") != "ok":
                                tr["bandit"].update(bop, 0.0); continue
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

            shortlists = dict(bzonly_sl)
            cnn_by_prot: dict[str, list[str]] = {}
            bz_pairs = []
            for r in vina_runners:
                tr = r["tr"]
                ranked = sorted(r["top_pool"].items(), key=lambda kv: kv[1][0], reverse=True)
                sl, fps = [], []
                for smi_c, meta_c in ranked:
                    fpc = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi_c), 2, nBits=2048)
                    if all(DataStructs.TanimotoSimilarity(fpc, f) < 0.82 for f in fps):
                        sl.append((smi_c, meta_c[1], meta_c[2])); fps.append(fpc)
                    if len(sl) >= 3:
                        break
                shortlists[tr["label"]] = sl
                for smi_c, _, _ in sl:
                    cnn_by_prot.setdefault(tr["target"], []).append(smi_c)
                    bz_pairs.append((tr["target"], smi_c))
            for lbl, sl in bzonly_sl.items():
                t = trajs[lbl]["target"]
                for smi_c, _, _ in sl:
                    bz_pairs.append((t, smi_c))

            cnn_map = {}
            for t_c, smis in cnn_by_prot.items():
                pdb_s, sdf_s, _, _, _ = assets[t_c]
                gnc = str(WORK14 / "gnina_cache" / t_c)
                cmap = s11._cnn_batch_protein(t_c, list(dict.fromkeys(smis)), gnc, pdb_s, sdf_s)
                for smi_k, cv in cmap.items():
                    cnn_map[(t_c, smi_k)] = cv
            bz_map = score_pocket_boltz_wave(list(set(bz_pairs)), f"wave_{wave:03d}")

            for tr in active:
                lbl, arm, t = tr["label"], tr["arm"], tr["target"]
                prev_best = tr["beam"][0][0]
                improved, best_ent = False, None
                for smi_c, gn_c, op_c in shortlists.get(lbl, []):
                    pc, _ = s11.ertl_penalty(smi_c)
                    cnn_c = cnn_map.get((t, smi_c), {"cnn_score": 0.0, "cnn_affinity": 0.0})
                    bz_c = bz_map.get((t, smi_c), {"status": "failed"})
                    if bz_c.get("status") != "ok":
                        continue
                    ov = s11.outer_score_boltz_only(bz_c, pc) if arm == "pkt_bzonly" else s11.outer_score_v33(gn_c, cnn_c, bz_c, pc)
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
                    _, sa = s11.ertl_penalty(sw)
                    tr["history"].append({
                        "macro": tr["m_step"], "op": ow, "smi": sw, "outer": round(ov, 4),
                        "vina": round(gw.get("vina", 0.0), 3), "cnn": cw.get("cnn_score", 0.0),
                        "pkt_iptm": round(bw["iptm"], 4), "pkt_affp": round(bw["aff_prob"], 4),
                        "pkt_affv": round(bw["aff_val"], 3), "sa": sa,
                    })
                    print(
                        f"  [{lbl:24s} m{tr['m_step']:2d}] ACCEPT outer={ov:.3f} Vina={gw.get('vina',0):.2f} "
                        f"CNN={cw.get('cnn_score',0):.3f} pktTM={bw['iptm']:.3f} pktAffP={bw['aff_prob']:.3f} SA={sa:.2f}",
                        flush=True,
                    )
                else:
                    tr["stall"] += 1
            print(f"  [STAGE 14 WAVE {wave:02d} DONE in {time.monotonic()-tw:.0f}s]", flush=True)

    # Save all 10 trajectory JSONs
    runs_14 = []
    for lbl, arm, t, sid in ROSTER_14:
        tr = trajs[lbl]
        res = {
            "label": lbl, "arm": arm, "target": t, "start_id": sid,
            "start": tr["smi0"], "end": tr["beam"][0][1],
            "m_step": tr["m_step"], "best_outer": round(tr["beam"][0][0], 4),
            "history": tr["history"],
        }
        (WORK14 / f"run_{lbl}.json").write_text(json.dumps(res, indent=2))
        runs_14.append(res)

    # --- STRICT UNCONSTRAINED BLIND 3-ORACLE HELD-OUT EVALUATION (ZERO POCKET CONSTRAINTS!) ---
    print("\n=== STAGE 14 HELD-OUT: UNCONSTRAINED BLIND Boltz-2 s42 + BLIND Protenix Base v1.0.0 + 2-Seed GNINA + 3D Clash ===", flush=True)
    ho_dir = WORK14 / "heldout_blind"
    ho_ydir = ho_dir / "yamls"
    ho_ydir.mkdir(exist_ok=True, parents=True)
    for old in ho_ydir.glob("*.yaml"):
        old.unlink()

    ref_cids, ho_meta = {}, {}
    px_items, gn_items = [], []
    for t in ("brd4", "4zzn", "2v3d", "5l2m"):
        rm = Chem.SDMolSupplier(assets[t][1])[0]
        rsmi = Chem.MolToSmiles(Chem.RemoveHs(rm), isomericSmiles=True)
        rcid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{rsmi}'.encode()).hexdigest()[:20]}"
        ref_cids[t] = rcid
        s11.write_boltz_yaml(ho_ydir / f"{rcid}.yaml", assets[t][2], rsmi)  # STRICTLY UNCONSTRAINED BLIND!
        ho_meta[rcid] = (t, rsmi)
        px_items.append((f"{t}_crystal", t, rsmi))

    for r in runs_14:
        t, smi = r["target"], r["end"]
        cid = f"{t}_{hashlib.sha256(f'heldout42:{t}:{smi}'.encode()).hexdigest()[:20]}"
        r["cid"] = cid
        r["px_name"] = f"{t}_{r['label']}"
        if cid not in ho_meta:
            s11.write_boltz_yaml(ho_ydir / f"{cid}.yaml", assets[t][2], smi)  # STRICTLY UNCONSTRAINED BLIND!
            ho_meta[cid] = (t, smi)
        px_items.append((r["px_name"], t, smi))
        gn_items.append((r["label"], t, smi))

    dt_bz = s11.run_boltz_batch(ho_ydir, ho_dir / "boltz_out", recycles=3, steps=50, seed=42, write_pae=True)
    print(f"  [S14 BLIND BOLTZ-2 s42] {len(ho_meta)} complexes (NO pocket constraint!) in {dt_bz}s", flush=True)
    px_map = s12.run_protenix_batch(px_items, "protenix_base_default_v1.0.0", ho_dir / "pxbase", cycles=4, steps=25, seed=17)
    gn_map = s12.dock_2seed_fast_gpu_cnn(gn_items)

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
    ref_contacts = {t: set(bz_ho.get(ref_cids[t], {}).get("contacts", [])) for t in ("brd4", "4zzn", "2v3d", "5l2m")}

    rows_14 = []
    for r in runs_14:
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
            "blind_ipsae_s42": bz.get("ipsae_s42"), "blind_iptm_s42": bz.get("iptm_s42"),
            "blind_aff_prob_s42": bz.get("aff_prob_s42"), "blind_aff_val_s42": bz.get("aff_val_s42"),
            "blind_pkt_jaccard_vs_crystal": jacc, "top_hbonds": bz.get("hbonds", [])[:5],
            "max_bond_err_A": bz.get("max_bond_err_A"), "geom_clash_pass": bz.get("geom_clash_pass"),
        }
        rows_14.append(row)
        print(
            f"  [S14 BLIND-EVAL] {row['label']:24s} ({t:4s},m{row['m_step']:2d}) | "
            f"blind_ipSAE={row.get('blind_ipsae_s42')} blind_AffP={row.get('blind_aff_prob_s42')} PktJ={jacc} | "
            f"px_ipTM={row.get('px_iptm')} px_Cont={row.get('px_contact_prob')} | "
            f"Vina2s={row.get('vina_2s_mean')} CNN2s={row.get('cnn_score_2s')} | QED={row['qed']} SA={row['ertl_sa']} 3D={row['geom_clash_pass']} PB={row['pains_brenk_ok']}",
            flush=True,
        )

    out_path = WORK14 / "stage14_pocket_conditioned_3oracle_results.json"
    out_path.write_text(json.dumps({
        "crystals": {t: {**bz_ho.get(ref_cids[t], {}), **px_map.get(f"{t}_crystal", {})} for t in ("brd4", "4zzn", "2v3d", "5l2m")},
        "results": rows_14,
    }, indent=2))
    with tarfile.open(WORK14 / "stage14_all_runs.tar.gz", "w:gz") as tf:
        for p in sorted(WORK14.glob("run_*.json")):
            tf.add(p, arcname=p.name)
        tf.add(out_path, arcname=out_path.name)
    (WORK14 / "STAGE14_DONE.txt").write_text(f"STAGE 14 DONE in {time.monotonic()-t_all:.1f}s\n")
    print(f"\n=== STAGE 14 COMPLETE in {time.monotonic()-t_all:.0f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
