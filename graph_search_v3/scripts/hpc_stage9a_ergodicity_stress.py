"""Stage 9A (CPU Stress Test): Empirical Ergodicity, Functional-Group Coverage & Crystal Reachability.

Directly answers two foundational thesis-defense questions on CPU (zero GPU required):
  1. Move-Set Reachability vs. Oracle Error Decomposition:
     Starting from strictly zero-leakage blank_c25 (C25) and benzene (c1ccccc1), optimize
     pure 2D structural similarity (Morgan count + bit Tanimoto + heavy-atom/ring match)
     toward all 8 real PDB crystal ligands ((+)-JQ1 + all 7 DBMol LIT-PCBA cognates)
     using ONLY full_grammar_graph_v3.py moves (zero target fragments, zero leakage).
     - High similarity proves the move set is NOT the bottleneck when docking/Boltz-2
       finds chemically distinct scaffolds with high 3D pocket-contact overlap.
     - Any difficult crystal motif exposes a concrete move-set limitation honestly.
  2. Bidirectional Molecule-to-Molecule Reachability (A -> B and B -> A):
     Tests 12 directed pairs between maximally diverse crystal chemotypes (thienodiazepine
     (+)-JQ1, secosteroid 3A2I, polar iminosugar 2V3D, diaryl kinase inhibitor 4ZZN,
     aryl-imidazole 3ZME, steroid 2P15) to verify the search never gets trapped in a basin.
  3. Unbiased Random-Walk Functional-Group Coverage (1,000 walks x 15 edits from C25 & benzene):
     Empirically audits SMARTS reachability across 20 canonical medicinal-chemistry
     functional groups and ring systems.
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

from full_grammar_graph_v3 import AdaptiveOpBandit, draw_edit_v3

TARGETS = ["brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"]

FG_SMARTS = {
    "aromatic_6ring": "a1aaaaa1",
    "aromatic_5heterocycle": "[a;!c]1aaaa1",
    "fused_bicyclic": "[R2]~[R2]",
    "aliphatic_ring_5_6": "[C;R1]1[C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1]1,[C;R1]1[C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1][C,N,O,S;R1]1",
    "ring_7_membered": "[r7]",
    "amide": "[CX3](=O)[NX3]",
    "ester": "[CX3](=O)[OX2][#6]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ketone": "[#6][CX3](=O)[#6]",
    "alcohol_phenol": "[OX2H]",
    "ether": "[OD2]([#6])[#6]",
    "amine_aliphatic": "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!a]",
    "aniline_aryl_nh": "[NX3;H2,H1][c]",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "urea": "[NX3][CX3](=O)[NX3]",
    "nitrile": "[CX2]#[NX1]",
    "trifluoromethyl": "[CX4](F)(F)F",
    "aryl_halogen": "[c][F,Cl,Br]",
    "pyridine_pyrimidine": "n1ccccc1,n1cnccc1,n1ccncc1",
    "thiophene_thiazole_pyrrole": "s1cccc1,s1cncc1,[nH]1cccc1",
}


def sim_objective(mol: Chem.Mol, ref_fp_bit, ref_fp_cnt, ref_r1, ref_atoms: int, ref_rings: int, ref_arom: int) -> tuple[float, float]:
    fp_bit = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fp_cnt = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048)
    fp_r1 = AllChem.GetHashedMorganFingerprint(mol, 1, nBits=1024)
    tan_bit = float(DataStructs.TanimotoSimilarity(ref_fp_bit, fp_bit))
    tan_cnt = float(DataStructs.TanimotoSimilarity(ref_fp_cnt, fp_cnt))
    tan_r1 = float(DataStructs.TanimotoSimilarity(ref_r1, fp_r1))
    n_at = mol.GetNumHeavyAtoms()
    n_rg = rdMolDescriptors.CalcNumRings(mol)
    n_ar = rdMolDescriptors.CalcNumAromaticRings(mol)
    sz_pen = 0.008 * abs(n_at - ref_atoms) + 0.02 * abs(n_rg - ref_rings) + 0.02 * abs(n_ar - ref_arom)
    score = 0.45 * tan_bit + 0.35 * tan_cnt + 0.20 * tan_r1 - sz_pen
    return score, tan_bit


def run_reachability_task(args):
    label, start_smi, goal_smi, max_steps, seed, allow_charges = args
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

    # Beam of top-4 diverse states using ONLY full_grammar_graph_v3 operators
    beam = [(sc0, tan0, start_can)]
    best = (sc0, tan0, start_can)
    bandit = AdaptiveOpBandit(allow_charges=allow_charges)
    seen = {start_can}
    exact_step = None
    tan50_step = None
    tan75_step = None

    for step in range(1, max_steps + 1):
        candidates = []
        for idx, (psc, ptan, psmi) in enumerate(beam):
            k_ops = 8 if idx == 0 else 4
            chosen_ops = bandit.select_batch(psmi, k_ops, rng, max_atoms=max_at)
            for req_op in chosen_ops:
                cand, used_op, _ = draw_edit_v3(psmi, req_op, rng, allow_charges=allow_charges, max_atoms=max_at)
                if not cand:
                    continue
                # Occasional 2-step move to escape local valleys (pure composition of v3 moves)
                if rng.random() < 0.35:
                    op2 = rng.choice(bandit.ops)
                    c2, _, _ = draw_edit_v3(cand, op2, rng, allow_charges=allow_charges, max_atoms=max_at)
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
                if tan50_step is None and tan >= 0.50:
                    tan50_step = step
                if tan75_step is None and tan >= 0.75:
                    tan75_step = step
                if ccan == ref_can and exact_step is None:
                    exact_step = step

        if exact_step is not None:
            break
        pool_all = beam + candidates
        pool_all.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # Keep top-4 with mild diversity (avoid duplicates)
        new_beam, bfps = [], []
        for item in pool_all:
            if len(new_beam) == 0:
                new_beam.append(item)
                bfps.append(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(item[2]), 2, nBits=2048))
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(item[2]), 2, nBits=2048)
                if all(DataStructs.TanimotoSimilarity(fp, f) < 0.92 for f in bfps):
                    new_beam.append(item)
                    bfps.append(fp)
            if len(new_beam) >= 4:
                break
        beam = new_beam

    bmol = Chem.MolFromSmiles(best[2])
    return {
        "label": label,
        "start": start_can,
        "goal": ref_can,
        "start_tan": round(tan0, 4),
        "best_tan": round(best[1], 4),
        "best_score": round(best[0], 4),
        "best_smi": best[2],
        "exact_match": exact_step is not None,
        "exact_step": exact_step,
        "tan50_step": tan50_step,
        "tan75_step": tan75_step,
        "goal_atoms": ref_atoms,
        "best_atoms": bmol.GetNumHeavyAtoms() if bmol else 0,
        "goal_rings": ref_rings,
        "best_rings": rdMolDescriptors.CalcNumRings(bmol) if bmol else 0,
        "goal_arom": ref_arom,
        "best_arom": rdMolDescriptors.CalcNumAromaticRings(bmol) if bmol else 0,
        "unique_evals": len(seen),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def run_random_walk_fg_audit(n_walks: int = 500, walk_len: int = 18) -> dict:
    """Unbiased random walks from C25 and benzene checking SMARTS reachability of 20 functional groups."""
    compiled = {}
    for name, smarts_list in FG_SMARTS.items():
        compiled[name] = [Chem.MolFromSmarts(s) for s in smarts_list.split(",")]

    results = {}
    for start_name, smi0 in [("blank_c25", "C" * 25), ("benzene", "c1ccccc1")]:
        rng = random.Random(20261220 if start_name == "blank_c25" else 20261221)
        bandit = AdaptiveOpBandit(allow_charges=False)
        hits = {k: 0 for k in FG_SMARTS}
        valid_steps, total_steps = 0, 0
        unique_mols = set()
        for w in range(n_walks):
            cur = smi0
            seen_fg_in_walk = set()
            for _ in range(walk_len):
                total_steps += 1
                op = rng.choice(bandit.ops)
                cand, _, _ = draw_edit_v3(cur, op, rng, allow_charges=False, max_atoms=38)
                if cand:
                    valid_steps += 1
                    cur = cand
                    unique_mols.add(cur)
                    m = Chem.MolFromSmiles(cur)
                    if m is not None:
                        for fname, pats in compiled.items():
                            if fname not in seen_fg_in_walk and any(p is not None and m.HasSubstructMatch(p) for p in pats):
                                seen_fg_in_walk.add(fname)
            for fname in seen_fg_in_walk:
                hits[fname] += 1
        results[start_name] = {
            "n_walks": n_walks,
            "walk_len": walk_len,
            "valid_step_pct": round(100.0 * valid_steps / max(total_steps, 1), 2),
            "unique_mols": len(unique_mols),
            "fg_hit_pct": {k: round(100.0 * v / n_walks, 1) for k, v in hits.items()},
            "fg_reached_count": sum(1 for v in hits.values() if v > 0),
            "fg_total": len(hits),
        }
    return results


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    t_all = time.monotonic()

    # Load all 8 crystal ligands
    crystals = {}
    for t in TARGETS:
        m = Chem.SDMolSupplier(str(FIX / t / "reference.sdf"))[0]
        crystals[t] = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False)

    # Part 1: 8 crystals x 2 starts (C25, benzene) = 16 reachability tasks
    tasks_p1 = []
    for i, t in enumerate(TARGETS):
        tasks_p1.append((f"c25_to_{t}", "C" * 25, crystals[t], 450, 1000 + i, False))
        tasks_p1.append((f"benz_to_{t}", "c1ccccc1", crystals[t], 450, 2000 + i, False))

    # Part 2: 12 bidirectional crystal-to-crystal reachability tasks across 6 diverse chemotypes
    pairs = [
        ("brd4", "3a2i"), ("3a2i", "brd4"),
        ("brd4", "2v3d"), ("2v3d", "brd4"),
        ("brd4", "4zzn"), ("4zzn", "brd4"),
        ("2v3d", "2p15"), ("2p15", "2v3d"),
        ("3zme", "3a2i"), ("3a2i", "3zme"),
        ("4zzn", "2p15"), ("2p15", "4zzn"),
    ]
    tasks_p2 = []
    for j, (a, b) in enumerate(pairs):
        tasks_p2.append((f"bi_{a}_to_{b}", crystals[a], crystals[b], 450, 3000 + j, False))

    print(f"Running {len(tasks_p1)} crystal reachability + {len(tasks_p2)} bidirectional tasks on 8 CPUs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        res_p1 = list(pool.map(run_reachability_task, tasks_p1))
        res_p2 = list(pool.map(run_reachability_task, tasks_p2))

    print("\n=== PART 1: ZERO-LEAKAGE CRYSTAL REACHABILITY (MOVE-SET ONLY) ===", flush=True)
    for r in res_p1:
        print(
            f"  {r['label']:16s} | startTan={r['start_tan']:.3f} -> bestTan={r['best_tan']:.4f} "
            f"| exact={r['exact_match']} (s50={r['tan50_step']}, s75={r['tan75_step']}) "
            f"| atoms={r['best_atoms']}/{r['goal_atoms']} rings={r['best_rings']}/{r['goal_rings']} "
            f"arom={r['best_arom']}/{r['goal_arom']} ({r['elapsed_s']}s)",
            flush=True,
        )

    print("\n=== PART 2: BIDIRECTIONAL PAIRWISE REACHABILITY (A <-> B) ===", flush=True)
    for r in res_p2:
        print(
            f"  {r['label']:18s} | startTan={r['start_tan']:.3f} -> bestTan={r['best_tan']:.4f} "
            f"| exact={r['exact_match']} (s50={r['tan50_step']}, s75={r['tan75_step']}) ({r['elapsed_s']}s)",
            flush=True,
        )

    print("\n=== PART 3: UNBIASED RANDOM-WALK FUNCTIONAL-GROUP COVERAGE (500 walks x 18 edits) ===", flush=True)
    fg_audit = run_random_walk_fg_audit(n_walks=500, walk_len=18)
    for sname, stat in fg_audit.items():
        print(f"  [{sname}] valid={stat['valid_step_pct']}% unique={stat['unique_mols']} FG_reached={stat['fg_reached_count']}/{stat['fg_total']}", flush=True)
        for fg, pct in sorted(stat["fg_hit_pct"].items(), key=lambda kv: -kv[1]):
            print(f"    {fg:28s}: {pct:5.1f}%", flush=True)

    summary = {
        "p1_mean_best_tan": round(statistics.mean(r["best_tan"] for r in res_p1), 4),
        "p1_min_best_tan": round(min(r["best_tan"] for r in res_p1), 4),
        "p1_max_best_tan": round(max(r["best_tan"] for r in res_p1), 4),
        "p1_n_ge_050": sum(1 for r in res_p1 if r["best_tan"] >= 0.50),
        "p1_n_ge_075": sum(1 for r in res_p1 if r["best_tan"] >= 0.75),
        "p2_mean_best_tan": round(statistics.mean(r["best_tan"] for r in res_p2), 4),
        "p2_min_best_tan": round(min(r["best_tan"] for r in res_p2), 4),
        "p2_n_ge_050": sum(1 for r in res_p2 if r["best_tan"] >= 0.50),
        "fg_reached_c25": f"{fg_audit['blank_c25']['fg_reached_count']}/{fg_audit['blank_c25']['fg_total']}",
        "fg_reached_benz": f"{fg_audit['benzene']['fg_reached_count']}/{fg_audit['benzene']['fg_total']}",
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    out = {"summary": summary, "part1_crystals": res_p1, "part2_bidirectional": res_p2, "part3_fg_coverage": fg_audit}
    out_file = DEST / "stage9a_ergodicity_results.json"
    out_file.write_text(json.dumps(out, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    print(f"Saved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
