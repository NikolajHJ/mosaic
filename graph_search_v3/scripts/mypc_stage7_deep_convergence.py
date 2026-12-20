"""Stage 7 (MYPC RTX 4080): Deep Unbounded-Steps Convergence Study (30 Macro-Steps, Patience 8).

Directly tests Oscar's question: when Pure Ergodic Graph Search (v3.2 log-product) is NOT
cut off early at 8-12 steps (given 30 macro-steps and patience=8 across completely distinct
zero-leakage starting points: blank_c25, benzene, rand_viable_01), how much further do
binding scores, 3D pocket convergence, and (+)-JQ1 / crystal similarity improve?

Zero neural VAE dependencies — 100% Pure Ergodic Graph Search (v3.2 log-product).
"""
from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

WORK = Path("/opt/bachelor-latent-study-20261217/research-v3-20261218")
STUDY = Path("/opt/bachelor-latent-study-20261217")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import mypc_stage5_gru_vs_graph as s5  # type: ignore
from full_grammar_graph_v3 import AdaptiveOpBandit, draw_edit_v3  # type: ignore

for tname in ("4zzn", "2v3d", "5l2m"):
    s5.TARGETS[tname] = {
        "pdb": str(STUDY / "dbmol7-fixtures" / tname / "protein.pdb"),
        "sdf": str(STUDY / "dbmol7-fixtures" / tname / "reference.sdf"),
        "pocket_json": str(STUDY / "dbmol7-fixtures" / tname / "pocket.json"),
    }

DEST = WORK / "stage7_deep_convergence"
s5.DEST = DEST

JOBS = [
    ("deep30_brd4_c25",   "brd4", "blank_c25",      "C" * 25),
    ("deep30_brd4_benz",  "brd4", "benzene",        "c1ccccc1"),
    ("deep30_brd4_rand1", "brd4", "rand_viable_01", "O=C1NN(c2ccc3ccsc3c2)CCO1"),
    ("deep30_2p15_c25",   "2p15", "blank_c25",      "C" * 25),
    ("deep30_4zzn_benz",  "4zzn", "benzene",        "c1ccccc1"),
]


def run_deep_ergodic(label: str, tname: str, start_id: str, smi0: str, pool: ProcessPoolExecutor, macro_steps: int = 30, patience: int = 8) -> dict:
    out_file = DEST / f"run_{label}.json"
    if out_file.exists():
        print(f"  [SKIP DONE] {label}", flush=True)
        return json.loads(out_file.read_text())

    cfg = s5.TARGETS[tname]
    pdb_str, sdf_str = cfg["pdb"], cfg["sdf"]
    seq = s5.get_seq(tname)
    ref_mol = Chem.SDMolSupplier(sdf_str)[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    gn_cache = DEST / "gnina_cache" / tname
    gn_cache.mkdir(exist_ok=True, parents=True)
    bz_cache = DEST / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(smi0), isomericSmiles=True)
    _, gn0 = s5._dock_fast((smi0, str(gn_cache), pdb_str, sdf_str))
    cnn0 = s5.rescore_cnn_outer(smi0, gn_cache, pdb_str, sdf_str)
    bz0 = s5.score_boltz2_outer(tname, seq, smi0, bz_cache)
    pen0, sa0 = s5.ertl_penalty(smi0, max_atoms=38)
    out0 = s5.outer_logprod(gn0, cnn0, bz0, pen0)

    beam = [(out0, smi0, gn0, cnn0, bz0)]
    seen = {smi0}
    bandit = AdaptiveOpBandit(allow_charges=False)
    raw_valid, raw_total = 0, 0
    macro_stall = 0

    def snap(macro_i, smi, gn, cnn, bz, out_v, op_lbl):
        m = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        _, sa = s5.ertl_penalty(smi, max_atoms=38)
        return {
            "macro": macro_i, "smiles": smi, "op": op_lbl, "outer": round(out_v, 4),
            "vina": gn.get("vina", 0.0), "cnn_score": cnn.get("cnn_score", 0.0),
            "cnn_aff": cnn.get("cnn_aff", 0.0), "iptm": bz.get("iptm", 0.0),
            "aff_prob": bz.get("aff_prob", 0.0), "aff_val": bz.get("aff_val", 9.0),
            "ertl_sa": sa, "qed": round(float(s5.QED.qed(m)), 3),
            "morgan_ref": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp)), 4),
        }

    history = [snap(0, smi0, gn0, cnn0, bz0, out0, "start")]
    print(f"\n=== [{label}] deep ergodic (target={tname}, start={start_id}, steps={macro_steps}, patience={patience}) START outer={out0:.3f} vina={gn0.get('vina',0):.2f} SA={sa0:.2f} ===", flush=True)

    t_run = time.monotonic()
    for m_step in range(1, macro_steps + 1):
        if macro_stall >= patience:
            break
        parent_idx = 0 if (len(beam) == 1 or macro_stall == 0) else (macro_stall % len(beam))
        _, in_cur, in_gn, _, _ = beam[parent_idx]
        p_in, _ = s5.ertl_penalty(in_cur, max_atoms=38)
        in_val = (-0.28 * in_gn["vina"]) - (0.85 * p_in)
        top_pool = {}
        in_stall = 0

        for ir in range(10):
            seed_i = 202612701 + abs(hash(label)) % 100000 + 1000 * m_step + 37 * ir
            rng = random.Random(seed_i)
            props, used_set = [], set()
            for req_op in bandit.select_batch(in_cur, 4, rng, max_atoms=38):
                raw_total += 1
                cand, used_op, _ = draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                if cand:
                    raw_valid += 1
                if cand and (in_stall >= 2 or macro_stall >= 3) and rng.random() < 0.60:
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
            jobs = [(p[0], str(gn_cache), pdb_str, sdf_str) for p in props]
            best_in, best_c, best_gn = in_val, None, None
            for (cand, used_op), (_, gn) in zip(props, pool.map(s5._dock_fast, jobs)):
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if gn.get("status") != "ok":
                    bandit.update(base_op, 0.0)
                    continue
                p_c, _ = s5.ertl_penalty(cand, max_atoms=38)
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

        prev_best = beam[0][0]
        improved, best_entry = False, None
        for smi_c, gn_c, op_c in shortlist:
            cnn_c = s5.rescore_cnn_outer(smi_c, gn_cache, pdb_str, sdf_str)
            bz_c = s5.score_boltz2_outer(tname, seq, smi_c, bz_cache)
            if bz_c.get("status") != "ok":
                continue
            p_c, _ = s5.ertl_penalty(smi_c, max_atoms=38)
            ov = s5.outer_logprod(gn_c, cnn_c, bz_c, p_c)
            bandit.update(op_c.split("+")[0], max(0.0, ov - prev_best) * 4.0)
            beam.append((ov, smi_c, gn_c, cnn_c, bz_c))
            if ov > prev_best + 0.01 and (best_entry is None or ov > best_entry[0]):
                improved = True
                best_entry = (ov, smi_c, gn_c, cnn_c, bz_c, op_c)

        beam.sort(key=lambda x: x[0], reverse=True)
        new_beam, beam_fps = [], []
        for entry in beam:
            fp_e = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(entry[1]), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_e, bf) < 0.70 for bf in beam_fps):
                new_beam.append(entry)
                beam_fps.append(fp_e)
            if len(new_beam) >= 3:  # Top-3 diverse archive for deeper 30-step search
                break
        beam = new_beam

        if improved and best_entry is not None:
            macro_stall = 0
            ov, smi_w, gn_w, cnn_w, bz_w, op_w = best_entry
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
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/{patience} (best={beam[0][0]:.3f})", flush=True)

    res = {
        "label": label, "version": "v3.2_deep30", "arm": "ergodic_graph",
        "target": tname, "start_id": start_id, "start": smi0, "end": beam[0][1],
        "raw_valid": raw_valid, "raw_total": raw_total,
        "elapsed_s": round(time.monotonic() - t_run, 1),
        "final": history[-1], "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2))
    return res


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    all_res = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job in JOBS:
            all_res.append(run_deep_ergodic(*job, pool, macro_steps=30, patience=8))
    (DEST / "stage7_deep_all.json").write_text(json.dumps(all_res, indent=2))
    (DEST / "done.txt").write_text("STAGE7_DEEP_DONE\n")
    print("=== STAGE7_DEEP_DONE ===", flush=True)


if __name__ == "__main__":
    main()
