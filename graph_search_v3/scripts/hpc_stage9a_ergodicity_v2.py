"""Stage 9A-v2 (CPU Verification): Side-by-Side Functional-Group Audit (v3 vs v3_patched) & Patched Crystal Reachability.

Fixes the multi-SMARTS delimiter in Stage 9A (using '||' instead of ',' so SMARTS with internal
atom-query commas such as '[NX3;H2,H1]' parse cleanly), audits all 20 canonical medicinal-chemistry
functional groups + unphysical hypervalent [SH] artifact rate before vs after the v3_patched fix
(unblocking O=S(=O) sulfonamides/sulfones and banning [#16;X3,X4;H1,H2]), and verifies 8-crystal
reachability under v3_patched.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
DEST = WORK / "stage9a_ergodicity_stress"
sys.path.insert(0, str(WORK))

import full_grammar_graph_v3 as fg_orig
import full_grammar_graph_v3_patched as fg_patch

TARGETS = ["brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"]

# Use '||' to separate alternative SMARTS patterns (never ',', which appears inside RDKit atom queries!)
FG_SMARTS = {
    "aromatic_6ring": "a1aaaaa1",
    "aromatic_5heterocycle": "[a;!c]1aaaa1",
    "fused_bicyclic": "[R2]~[R2]",
    "aliphatic_ring_5_6": "[C;R1]1[C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1]1||[C;R1]1[C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1]1",
    "ring_7_membered": "[r7]",
    "amide": "[CX3](=O)[NX3]",
    "ester": "[CX3](=O)[OX2][#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ketone": "[#6][CX3](=O)[#6]",
    "alcohol_phenol": "[OX2H]",
    "ether": "[OD2]([#6])[#6]",
    "amine_aliphatic": "[#7;X3;!$([#7][#6]=O);!$([#7][#16]=O);!a;H2,H1,H0]([#6])",
    "aniline_aryl_nh": "[#7;X3;H2,H1][c]",
    "sulfonamide": "[#16;X4](=O)(=O)[#7;X3]",
    "sulfone": "[#16;X4](=O)(=O)([#6])[#6]",
    "urea": "[#7;X3][CX3](=O)[#7;X3]",
    "nitrile": "[CX2]#[NX1]",
    "trifluoromethyl": "[CX4](F)(F)F",
    "aryl_halogen": "[c][F,Cl,Br]",
    "pyridine_pyrimidine": "n1ccccc1||n1cnccc1||n1ccncc1",
    "thiophene_thiazole_pyrrole": "s1cccc1||s1cncc1||[nH]1cccc1",
}

HYPERVALENT_SH = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")


def audit_fg_walks(mod, tag: str, n_walks: int = 500, walk_len: int = 18) -> dict:
    compiled = {}
    for name, expr in FG_SMARTS.items():
        pats = [Chem.MolFromSmarts(s) for s in expr.split("||")]
        assert all(p is not None for p in pats), f"Invalid SMARTS for {name}: {expr}"
        compiled[name] = pats

    out = {}
    for start_name, smi0 in [("blank_c25", "C" * 25), ("benzene", "c1ccccc1")]:
        rng = random.Random(20261220 if start_name == "blank_c25" else 20261221)
        bandit = mod.AdaptiveOpBandit(allow_charges=False)
        hits = {k: 0 for k in FG_SMARTS}
        valid_steps, total_steps, sh_artifacts = 0, 0, 0
        unique_mols = set()
        for _ in range(n_walks):
            cur = smi0
            seen_fg = set()
            for _ in range(walk_len):
                total_steps += 1
                op = rng.choice(bandit.ops)
                cand, _, _ = mod.draw_edit_v3(cur, op, rng, allow_charges=False, max_atoms=38)
                if cand:
                    valid_steps += 1
                    cur = cand
                    unique_mols.add(cur)
                    m = Chem.MolFromSmiles(cur)
                    if m is not None:
                        if m.HasSubstructMatch(HYPERVALENT_SH):
                            sh_artifacts += 1
                        for fname, pats in compiled.items():
                            if fname not in seen_fg and any(m.HasSubstructMatch(p) for p in pats):
                                seen_fg.add(fname)
            for fname in seen_fg:
                hits[fname] += 1
        out[start_name] = {
            "grammar": tag,
            "n_walks": n_walks,
            "walk_len": walk_len,
            "valid_step_pct": round(100.0 * valid_steps / max(total_steps, 1), 2),
            "unique_mols": len(unique_mols),
            "hypervalent_sh_steps": sh_artifacts,
            "fg_reached_count": sum(1 for v in hits.values() if v > 0),
            "fg_total": len(hits),
            "fg_hit_pct": {k: round(100.0 * v / n_walks, 1) for k, v in hits.items()},
        }
    return out


def sim_objective(mol, ref_fp_bit, ref_fp_cnt, ref_r1, ref_atoms, ref_rings, ref_arom):
    fp_bit = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fp_cnt = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048)
    fp_r1 = AllChem.GetHashedMorganFingerprint(mol, 1, nBits=1024)
    tan_bit = float(DataStructs.TanimotoSimilarity(ref_fp_bit, fp_bit))
    tan_cnt = float(DataStructs.TanimotoSimilarity(ref_fp_cnt, fp_cnt))
    tan_r1 = float(DataStructs.TanimotoSimilarity(ref_r1, fp_r1))
    sz_pen = (
        0.008 * abs(mol.GetNumHeavyAtoms() - ref_atoms)
        + 0.02 * abs(rdMolDescriptors.CalcNumRings(mol) - ref_rings)
        + 0.02 * abs(rdMolDescriptors.CalcNumAromaticRings(mol) - ref_arom)
    )
    return 0.45 * tan_bit + 0.35 * tan_cnt + 0.20 * tan_r1 - sz_pen, tan_bit


def run_reach_patched(args):
    label, start_smi, goal_smi, max_steps, seed = args
    t0 = time.monotonic()
    ref_mol = Chem.MolFromSmiles(goal_smi)
    ref_can = Chem.MolToSmiles(ref_mol, isomericSmiles=False)
    ref_fp_bit = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
    ref_fp_cnt = AllChem.GetHashedMorganFingerprint(ref_mol, 2, nBits=2048)
    ref_r1 = AllChem.GetHashedMorganFingerprint(ref_mol, 1, nBits=1024)
    ref_atoms = ref_mol.GetNumHeavyAtoms()
    ref_rings = rdMolDescriptors.CalcNumRings(ref_mol)
    ref_arom = rdMolDescriptors.CalcNumAromaticRings(ref_mol)
    max_at = max(40, ref_atoms + 6)

    rng = random.Random(seed)
    start_mol = Chem.MolFromSmiles(start_smi)
    start_can = Chem.MolToSmiles(start_mol, isomericSmiles=False)
    sc0, tan0 = sim_objective(start_mol, ref_fp_bit, ref_fp_cnt, ref_r1, ref_atoms, ref_rings, ref_arom)

    beam = [(sc0, tan0, start_can)]
    best = (sc0, tan0, start_can)
    bandit = fg_patch.AdaptiveOpBandit(allow_charges=False)
    seen = {start_can}
    exact_step = None

    for step in range(1, max_steps + 1):
        candidates = []
        for idx, (psc, ptan, psmi) in enumerate(beam):
            chosen_ops = bandit.select_batch(psmi, 8 if idx == 0 else 4, rng, max_atoms=max_at)
            for req_op in chosen_ops:
                cand, used_op, _ = fg_patch.draw_edit_v3(psmi, req_op, rng, allow_charges=False, max_atoms=max_at)
                if not cand:
                    continue
                if rng.random() < 0.35:
                    op2 = rng.choice(bandit.ops)
                    c2, _, _ = fg_patch.draw_edit_v3(cand, op2, rng, allow_charges=False, max_atoms=max_at)
                    if c2:
                        cand = c2
                m = Chem.MolFromSmiles(cand)
                if m is None:
                    continue
                ccan = Chem.MolToSmiles(m, isomericSmiles=False)
                if ccan in seen:
                    continue
                seen.add(ccan)
                sc, tan = sim_objective(m, ref_fp_bit, ref_fp_cnt, ref_r1, ref_atoms, ref_rings, ref_arom)
                bandit.update(used_op, max(0.0, sc - psc) * 5.0)
                candidates.append((sc, tan, ccan))
                if tan > best[1] or (tan == best[1] and sc > best[0]):
                    best = (sc, tan, ccan)
                if ccan == ref_can and exact_step is None:
                    exact_step = step
        if exact_step is not None:
            break
        pool_all = beam + candidates
        pool_all.sort(key=lambda x: (x[0], x[1]), reverse=True)
        new_beam, bfps = [], []
        for item in pool_all:
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(item[2]), 2, nBits=2048)
            if not bfps or all(DataStructs.TanimotoSimilarity(fp, f) < 0.92 for f in bfps):
                new_beam.append(item)
                bfps.append(fp)
            if len(new_beam) >= 4:
                break
        beam = new_beam

    bmol = Chem.MolFromSmiles(best[2])
    return {
        "label": label,
        "best_tan": round(best[1], 4),
        "exact_match": exact_step is not None,
        "has_sh_artifact": bool(bmol.HasSubstructMatch(HYPERVALENT_SH)) if bmol else False,
        "best_smi": best[2],
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()

    print("=== SIDE-BY-SIDE 21-FG RANDOM WALK AUDIT: v3 (original) vs v3_patched ===", flush=True)
    fg_orig_res = audit_fg_walks(fg_orig, "v3_orig", n_walks=500, walk_len=18)
    fg_patch_res = audit_fg_walks(fg_patch, "v3_patched", n_walks=500, walk_len=18)

    for start_name in ["blank_c25", "benzene"]:
        a = fg_orig_res[start_name]
        b = fg_patch_res[start_name]
        print(
            f"\n[{start_name}] v3_orig: {a['fg_reached_count']}/{a['fg_total']} FGs, [SH] artifacts={a['hypervalent_sh_steps']} "
            f"---> v3_patched: {b['fg_reached_count']}/{b['fg_total']} FGs, [SH] artifacts={b['hypervalent_sh_steps']}",
            flush=True,
        )
        for fg in sorted(FG_SMARTS.keys()):
            va, vb = a["fg_hit_pct"][fg], b["fg_hit_pct"][fg]
            marker = "  <-- FIXED!" if va == 0.0 and vb > 0.0 else ""
            print(f"  {fg:28s}: {va:5.1f}% -> {vb:5.1f}%{marker}", flush=True)

    crystals = {}
    for t in TARGETS:
        m = Chem.SDMolSupplier(str(FIX / t / "reference.sdf"))[0]
        crystals[t] = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False)

    tasks = []
    for i, t in enumerate(TARGETS):
        tasks.append((f"c25_to_{t}", "C" * 25, crystals[t], 450, 5000 + i))
        tasks.append((f"benz_to_{t}", "c1ccccc1", crystals[t], 450, 6000 + i))

    with ProcessPoolExecutor(max_workers=8) as pool:
        p1_patched = list(pool.map(run_reach_patched, tasks))

    print("\n=== v3_patched 8-CRYSTAL REACHABILITY (ZERO [SH] ARTIFACTS CHECK) ===", flush=True)
    for r in p1_patched:
        print(f"  {r['label']:16s}: bestTan={r['best_tan']:.4f} exact={r['exact_match']} sh_art={r['has_sh_artifact']} | {r['best_smi'][:55]}", flush=True)

    out = {
        "fg_orig": fg_orig_res,
        "fg_patched": fg_patch_res,
        "crystals_patched": p1_patched,
        "mean_best_tan_patched": round(statistics.mean(r["best_tan"] for r in p1_patched), 4),
        "any_sh_artifact_patched": any(r["has_sh_artifact"] for r in p1_patched),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_file = DEST / "stage9a_v2_patched_verification.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
