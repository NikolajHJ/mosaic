"""Stage 9B (Pure Ergodic Graph v3.3): All-DBMol Deep-30 Convergence + Patched Grammar + PAINS/Brenk Gate.

Combines ONLY our three zero-bloat, evidence-backed upgrades (zero extra neural models,
zero extra tuned hyperparameters):
  1. Patched grammar (full_grammar_graph_v3_patched.py): fixes the Stage 9A-exposed
     '[*]=*=[*]' SMARTS bug that silently blocked O=S(=O) sulfonamides/sulfones, and
     blocks unphysical hypervalent [#16;X3,X4;H1,H2] artifacts.
  2. Zero-parameter monotonic RDKit PAINS + Brenk proposal gate (directly motivated by
     Stage 8's clean-vs-dirty ipSAE gap and Stage 7's sole failure deep30_2p15_c25).
  3. Deep-30 horizon (max_macro=30, patience=8, top-3 diverse beam Tanimoto < 0.70),
     extending Stage 7 Deep-30 across all remaining DBMol LIT-PCBA targets so all 8
     benchmark targets have Deep-30 coverage + inline strict Stage 4 held-out audit.

Usage:
  python hpc_stage9b_v33_deep30_dbmol.py A   # 2p15, 2iok, 3a2i (zero-leakage blank_c25)
  python hpc_stage9b_v33_deep30_dbmol.py B   # 2v3d, 3zme, 5l2m (zero-leakage blank_c25)
"""
from __future__ import annotations

import hashlib
import json
import random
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
import hpc_stage4_crossexam as s4
import hpc_stage8_geom_pains_audit as s8

DEST = WORK / "stage9b_v33_deep30"
SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"

_PAINS_P = FilterCatalog.FilterCatalogParams()
_PAINS_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_P)

_BRENK_P = FilterCatalog.FilterCatalogParams()
_BRENK_P.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CAT = FilterCatalog.FilterCatalog(_BRENK_P)

BATCHES = {
    "A": [
        ("v33_deep30_2p15_c25", "2p15", "blank_c25", "C" * 25),
        ("v33_deep30_2iok_c25", "2iok", "blank_c25", "C" * 25),
        ("v33_deep30_3a2i_c25", "3a2i", "blank_c25", "C" * 25),
    ],
    "B": [
        ("v33_deep30_2v3d_c25", "2v3d", "blank_c25", "C" * 25),
        ("v33_deep30_3zme_c25", "3zme", "blank_c25", "C" * 25),
        ("v33_deep30_5l2m_c25", "5l2m", "blank_c25", "C" * 25),
    ],
}


def alert_counts(smi: str) -> tuple[int, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 99, 99
    return len(PAINS_CAT.GetMatches(m)), len(BRENK_CAT.GetMatches(m))


def passes_monotonic_gate(cand_smi: str, parent_brenk: int) -> bool:
    p_n, b_n = alert_counts(cand_smi)
    return (p_n == 0) and (b_n <= parent_brenk)


def run_v33_deep30(
    label: str,
    tname: str,
    start_id: str,
    smi0: str,
    pool: ProcessPoolExecutor,
    macro_steps: int = 30,
    patience: int = 8,
    inner_rounds: int = 10,
) -> dict:
    out_file = DEST / f"run_{label}.json"
    if out_file.exists():
        print(f"  [SKIP DONE] {label}", flush=True)
        return json.loads(out_file.read_text())

    tdir = FIX / tname
    pdb_str, sdf_str = str(tdir / "protein.pdb"), str(tdir / "reference.sdf")
    seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
    ref_mol = Chem.SDMolSupplier(sdf_str)[0]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    gn_cache = DEST / "gnina_cache" / tname
    gn_cache.mkdir(exist_ok=True, parents=True)
    bz_cache = DEST / "boltz_cache"
    bz_cache.mkdir(exist_ok=True, parents=True)

    smi0 = Chem.MolToSmiles(Chem.MolFromSmiles(smi0), isomericSmiles=True)
    _, gn0 = v32._dock_fast((smi0, str(gn_cache), pdb_str, sdf_str))
    cnn0 = v32.rescore_cnn_outer(smi0, gn_cache, pdb_str, sdf_str)
    bz0 = v32.score_boltz2_outer(tname, seq, smi0, bz_cache)
    pen0, sa0 = v32.ertl_penalty(smi0, max_atoms=38)
    out0 = v32.outer_score_v32(gn0, cnn0, bz0, pen0, "logprod")

    # Top-3 diverse beam (Tanimoto < 0.70) matching Stage 7 Deep-30
    ckpt_file = DEST / f"ckpt_{label}.json"
    beam = [(out0, smi0, gn0, cnn0, bz0)]
    seen = {smi0}
    bandit = fg.AdaptiveOpBandit(allow_charges=False)
    raw_direct, raw_final, raw_total, gate_rejected = 0, 0, 0, 0
    macro_stall = 0
    start_m_step = 1
    prior_elapsed = 0.0

    def snap(macro_i, smi, gn, cnn, bz, out_v, op_lbl):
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

    history = [snap(0, smi0, gn0, cnn0, bz0, out0, "Start")]
    if ckpt_file.exists():
        try:
            ck = json.loads(ckpt_file.read_text())
            beam = [tuple(x) for x in ck["beam"]]
            seen = set(ck["seen"])
            history = ck["history"]
            macro_stall = int(ck["macro_stall"])
            start_m_step = int(ck["last_m_step"]) + 1
            raw_direct = int(ck.get("raw_direct", 0))
            raw_final = int(ck.get("raw_final", 0))
            raw_total = int(ck.get("raw_total", 0))
            gate_rejected = int(ck.get("gate_rejected", 0))
            prior_elapsed = float(ck.get("elapsed_s", 0.0))
            if "bandit_counts" in ck:
                bandit.counts.update(ck["bandit_counts"])
                bandit.rewards.update(ck["bandit_rewards"])
                bandit.total = int(ck.get("bandit_total", bandit.total))
            print(f"\n=== [{label}] RESUMED from ckpt at m={start_m_step} (stall={macro_stall}/{patience}, best={beam[0][0]:.3f}) ===", flush=True)
        except Exception as e:
            print(f"  [WARN ckpt load failed for {label}: {e}; starting fresh]", flush=True)
    else:
        print(
            f"\n=== [{label}] ({tname}, v3.3 deep-30 patched + PAINS/Brenk) START "
            f"outer={out0:.3f} vina={gn0['vina']:.2f} SA={sa0:.2f} alerts={alert_counts(smi0)} ===",
            flush=True,
        )

    label_seed = int(hashlib.md5(label.encode()).hexdigest()[:8], 16) % 100000
    t_run = time.monotonic()
    for m_step in range(start_m_step, macro_steps + 1):
        if macro_stall >= patience:
            break
        parent_idx = 0 if (len(beam) == 1 or macro_stall == 0) else (macro_stall % len(beam))
        _, in_cur, in_gn, _, _ = beam[parent_idx]
        p_in, _ = v32.ertl_penalty(in_cur, max_atoms=38)
        in_val = (-0.28 * in_gn["vina"]) - (0.85 * p_in)
        top_pool = {}
        in_stall = 0

        for ir in range(inner_rounds):
            rng = random.Random(202612233 + label_seed + 1000 * m_step + 31 * ir)
            chosen_ops = bandit.select_batch(in_cur, 4, rng, max_atoms=38)
            _, parent_brenk = alert_counts(in_cur)
            props, used_set = [], set()
            for req_op in chosen_ops:
                cand_found = None
                for _attempt in range(5):
                    raw_total += 1
                    cand, used_op, ok = fg.draw_edit_v3(in_cur, req_op, rng, allow_charges=False, max_atoms=38)
                    if ok:
                        raw_direct += 1
                    if cand:
                        raw_final += 1
                    if cand and in_stall >= 2 and rng.random() < 0.55:
                        op2 = rng.choice(bandit.ops)
                        c2, u2, _ = fg.draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=38)
                        if c2 and c2 != in_cur:
                            cand, used_op = c2, f"{used_op}+{u2}"
                    if not cand or cand in seen or cand in used_set:
                        continue
                    if not passes_monotonic_gate(cand, parent_brenk):
                        gate_rejected += 1
                        continue
                    cand_found = (cand, used_op)
                    break
                if cand_found is not None:
                    props.append(cand_found)
                    used_set.add(cand_found[0])

            if not props:
                in_stall += 1
                continue
            jobs = [(p[0], str(gn_cache), pdb_str, sdf_str) for p in props]
            best_in, best_c, best_gn = in_val, None, None
            for (cand, used_op), (_, gn) in zip(props, pool.map(v32._dock_fast, jobs)):
                seen.add(cand)
                base_op = used_op.split("+")[0]
                if gn.get("status") != "ok":
                    bandit.update(base_op, 0.0)
                    continue
                p_c, _ = v32.ertl_penalty(cand, max_atoms=38)
                _, b_c = alert_counts(cand)
                clean_bonus = 0.20 if (parent_brenk > 0 and b_c == 0) else 0.0
                sc = (-0.28 * gn["vina"]) - (0.85 * p_c) + clean_bonus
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
            cnn_c = v32.rescore_cnn_outer(smi_c, gn_cache, pdb_str, sdf_str)
            bz_c = v32.score_boltz2_outer(tname, seq, smi_c, bz_cache)
            if bz_c.get("status") != "ok":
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
        for entry in beam:
            fp_e = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(entry[1]), 2, nBits=2048)
            if all(DataStructs.TanimotoSimilarity(fp_e, bf) < 0.70 for bf in beam_fps):
                new_beam.append(entry)
                beam_fps.append(fp_e)
            if len(new_beam) >= 3:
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
                f"QED={st['qed']:.2f} SA={st['ertl_sa']:.2f} alerts=({st['pains_n']},{st['brenk_n']}) ({time.monotonic()-t_run:.0f}s)",
                flush=True,
            )
        else:
            macro_stall += 1
            print(f"  [{label} m{m_step:2d}] stall {macro_stall}/{patience} (best={beam[0][0]:.3f})", flush=True)

        # Save atomic per-macro-step checkpoint so 4h walltime continuations resume in 0.1s
        ck_tmp = DEST / f"ckpt_{label}.tmp.json"
        ck_tmp.write_text(json.dumps({
            "last_m_step": m_step, "macro_stall": macro_stall,
            "beam": [list(x) for x in beam], "seen": sorted(seen), "history": history,
            "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
            "gate_rejected": gate_rejected, "elapsed_s": round(prior_elapsed + time.monotonic() - t_run, 1),
            "bandit_counts": bandit.counts, "bandit_rewards": bandit.rewards, "bandit_total": bandit.total,
        }))
        ck_tmp.replace(ckpt_file)

    res = {
        "label": label, "version": "v3.3-deep30", "target": tname, "start_id": start_id,
        "mode": "logprod", "allow_charges": False, "start": smi0, "end": beam[0][1],
        "raw_direct": raw_direct, "raw_final": raw_final, "raw_total": raw_total,
        "gate_rejected": gate_rejected,
        "elapsed_s": round(prior_elapsed + time.monotonic() - t_run, 1),
        "final": history[-1], "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2))
    if ckpt_file.exists():
        ckpt_file.unlink()
    return res


def run_inline_heldout(batch_key: str, runs: list[dict]) -> list[dict]:
    bz_cache = WORK / "stage4_heldout" / "boltz_s42_cache"
    gn_cache = WORK / "stage4_heldout" / "gnina_2s_cache"
    ref_contacts = {}
    for t in sorted({r["target"] for r in runs}):
        tdir = FIX / t
        seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        rbz = s4.heldout_boltz2(t, seq, ref_smi, bz_cache)
        ref_contacts[t] = set(rbz.get("contacts", []))

    heldout = []
    for r in runs:
        t = r["target"]
        smi = r["end"]
        tdir = FIX / t
        seq = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        bz = s4.heldout_boltz2(t, seq, smi, bz_cache)
        gn = s4.heldout_gnina_2seed(t, smi, gn_cache, str(tdir / "protein.pdb"), str(tdir / "reference.sdf"))
        cs = s4.chem_and_sim(smi, ref_mol)
        pb = s8.pains_brenk_detail(smi)
        pdb = s8.find_pdb_for(t, smi)
        geom = s8.check_boltz2_pdb_geometry_clash(pdb, smi)
        cset = set(bz.get("contacts", []))
        rset = ref_contacts[t]
        jacc = round(len(cset & rset) / max(len(cset | rset), 1), 4) if rset else 0.0
        row = {
            "label": r["label"], "method": "v33_deep30_clean", "target": t,
            "start_id": r["start_id"], "smi": smi,
            **cs, **gn,
            "ipsae_s42": bz.get("ipsae_s42"), "iptm_s42": bz.get("iptm_s42"),
            "conf_s42": bz.get("conf_s42"), "aff_prob_s42": bz.get("aff_prob_s42"),
            "aff_val_s42": bz.get("aff_val_s42"),
            "pocket_jaccard_vs_crystal": jacc, "n_hbonds": len(bz.get("hbonds", [])),
            **pb, **geom,
        }
        heldout.append(row)
        print(
            f"  [HELDOUT {r['label']}] ipSAE={row['ipsae_s42']} ipTM={row['iptm_s42']} "
            f"AffP={row['aff_prob_s42']} Vina={row['vina_2s_mean']} CNN={row['cnn_score_2s']} "
            f"PktJacc={jacc} QED={row['qed']} SA={row['ertl_sa']} "
            f"P+B={row['pains_brenk_ok']} 3DPass={row['geom_clash_pass']}",
            flush=True,
        )
    (DEST / f"stage9b_batch{batch_key}_heldout.json").write_text(json.dumps(heldout, indent=2))
    return heldout


def main():
    batch_key = sys.argv[1].upper() if len(sys.argv) > 1 else "A"
    assert batch_key in BATCHES, f"Unknown batch {batch_key}"
    DEST.mkdir(exist_ok=True, parents=True)
    runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job in BATCHES[batch_key]:
            runs.append(run_v33_deep30(*job, pool))
    print(f"\n=== RUNNING INLINE STRICT STAGE 4 HELD-OUT + 3D CLASH AUDIT (BATCH {batch_key}) ===", flush=True)
    run_inline_heldout(batch_key, runs)
    (DEST / f"done_{batch_key}.txt").write_text(f"STAGE9B_BATCH_{batch_key}_DONE\n")
    print(f"=== STAGE9B_BATCH_{batch_key}_DONE ===", flush=True)


if __name__ == "__main__":
    main()
