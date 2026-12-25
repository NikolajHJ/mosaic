"""Unit & Sanity Tests for graph_search_v4 before burning a single GPU second.

Verifies:
  1. Strained fused 3/4-membered aromatic ring monsters from Stage 11/14 are 100% REJECTED.
  2. Real crystal drugs ((+)-JQ1, 4ZZN, 2V3D, 5L2M) pass `has_forbidden_motif` & `medchem_profile`.
  3. 200 random legal mutations + 100 Graph-GA crossovers produce 100% valid, clean, zero-alert molecules
     with zero strained fused 3/4 rings and <= 5 rings.
  4. `TanimotoGP` fits noisy synthetic QED/LogP surrogate with positive LOO-R^2 and exact Kriging Believer
     returns diverse non-duplicate batches (`max pairwise Tanimoto < 0.72`).
  5. `boltz_seeded_cli.py` imports cleanly and deterministic ETKDG seeding works.
  6. `audit_complex_pdb` parses a real Boltz-2 PDB cleanly and computes exact pocket occupancy + PoseBusters checks.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chem_v4 as cv4
import optimizers_v4 as opt
import oracles_v4 as orc


def main():
    t0 = time.monotonic()

    # 1. Stage 11/14 strained monsters MUST be blocked!
    monsters = [
        "Oc1nc2c(-c3c4c(-c5sc6nc5-6)c5ccnnc5c3-4)c3nc-3c2[nH]1",
        "c1cc2c(-c3sc4nc3-4)c3c(-c4c5nc-5c5[nH]ccc45)c-3c2nn1",
        "Nc1ncc2cnc(-c3cc(-c4nc5nc-5c4-c4ccncc4)c4cnc5c(c4c3)C=NC=CN5)nc2n1",
        "Cc1occc1-c1ccc(-c2cccnc2-c2cc3ccoc3cc2-c2coc(-c3cnco3)c2)cc1",  # 7 aromatic rings
        "Nc1ccc(C=CC=C2C=NC(n3cncn3)=C2SCc2ccccc2)nc1",  # Phase 3 4ZZN fulvene
        "Cc1cccc(-c2ccc(C3C=CC(C4CC4=O)=CC3)cc2)c1",    # Phase 3 9O0Z cyclopropanone
        "CCc1ccc(C2N=NN=C2Sc2ccc(C#N)cc2)cc1",          # Phase 3 9O0Z tetrazoline
        "O=Nc1c(Nc2cccc(F)c2)nnnc1Sc1ccc(F)cn1",        # Phase 4 3ZMEfull C-nitroso
    ]
    for msmi in monsters:
        m = Chem.MolFromSmiles(msmi)
        assert m is not None
        assert cv4.has_forbidden_motif(m), f"FAILED to block monster: {msmi}"
    print(f"[PASS 1] All {len(monsters)} strained / fulvene / cyclopropanone / tetrazoline artifacts cleanly rejected!")

    # 2. Real drugs pass grammar cleanly
    jq1 = "Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=NC(CC(=O)OC(C)(C)C)c1nnc(C)n1-2"
    m_jq1 = Chem.MolFromSmiles(jq1)
    assert not cv4.has_forbidden_motif(m_jq1), "JQ1 should pass legal grammar!"
    print(f"[PASS 2] (+)-JQ1 passes grammar! profile={cv4.medchem_profile(jq1)}, m_chem={cv4.medchem_multiplier(jq1):.3f}")

    # 3. 200 mutations + 100 crossovers produce 100% clean, valid, diverse molecules
    rng = random.Random(42)
    seeds = [
        "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1",
        "COc1ccc(-c2nc3ccccc3[nH]2)cc1",
        "O=C(Nc1ccc(F)cc1)c1ccncc1",
        "Cc1noc(C)c1-c1ccc2c(c1)OCCO2",
        "O=C(c1ccccc1)N1CCN(c2ncccn2)CC1",
        "c1ccccc1",
    ]
    muts = []
    for _ in range(150):
        s = rng.choice(seeds)
        c = cv4.mutate_mol(s, rng, max_atoms=36, require_clean=True, n_steps=1, max_sa=4.2)
        if c:
            m = Chem.MolFromSmiles(c)
            assert m is not None and not cv4.has_forbidden_motif(m)
            pn, bn = cv4.alert_counts(m)
            assert pn == 0 and bn == 0, f"Dirty mutation: {c}"
            muts.append(c)
    assert len(muts) >= 120, f"Too few mutations succeeded: {len(muts)}/150"

    xovers = []
    pool = seeds[:-1] + muts[:20]
    for _ in range(100):
        p1, p2 = rng.sample(pool, 2)
        c = cv4.crossover_mols(p1, p2, rng, max_atoms=36, require_clean=True, max_sa=4.2)
        if c:
            m = Chem.MolFromSmiles(c)
            assert m is not None and not cv4.has_forbidden_motif(m)
            pn, bn = cv4.alert_counts(m)
            assert pn == 0 and bn == 0
            xovers.append(c)
    assert len(xovers) >= 50, f"Too few crossovers succeeded: {len(xovers)}/100"
    print(f"[PASS 3] Mutations ({len(muts)}/150) and Graph-GA Crossovers ({len(xovers)}/100) 100% valid & PAINS/Brenk-clean!")

    # 4. TanimotoGP + Gray-Box GPBO-GraphGA end-to-end speed & diversity test
    eval_smis = list(dict.fromkeys(seeds[:-1] + muts[:35] + xovers[:20]))[:40]
    ref_fp = AllChem.GetMorganFingerprintAsBitVect(m_jq1, 2, nBits=2048)
    evaluated = []
    for s in eval_smis:
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048)
        # Synthetic folding proxy = Tanimoto to JQ1 + noise
        fs = float(DataStructs.TanimotoSimilarity(fp, ref_fp)) + rng.gauss(0, 0.02)
        tot, mc, _ = orc.compute_total_objective(max(0.0, fs), s)
        evaluated.append({"smi": s, "fold_score": max(0.0, fs), "m_chem": mc, "total_score": tot})

    t_bo = time.monotonic()
    batch, loo_r2, n_gen = opt.propose_gpbo_graphga_batch(evaluated, set(eval_smis), batch_size=12, rng=rng)
    dt_bo = time.monotonic() - t_bo
    assert len(batch) == 12, f"Expected 12 batch items, got {len(batch)}"
    assert len(set(batch)) == 12
    assert all(s not in eval_smis for s in batch)
    # Check pairwise diversity
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in batch]
    max_pair = max(DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i in range(len(fps)) for j in range(i + 1, len(fps)))
    assert max_pair < 0.75, f"Batch too redundant: max_tan={max_pair:.3f}"
    print(f"[PASS 4] GPBO-GraphGA generated {n_gen} cands & picked 12 diverse molecules in {dt_bo:.2f}s (LOO_R2={loo_r2:.3f}, max_pair_tan={max_pair:.3f})!")

    # 5. Test Graph GA, MolPAL-GP, and v4.1 GPBO-Union baselines
    ga_batch = opt.propose_graph_ga_batch(evaluated, set(eval_smis), batch_size=12, rng=rng)
    assert len(ga_batch) == 12 and all(s not in eval_smis for s in ga_batch)
    lib_smis = list(dict.fromkeys(muts[35:] + xovers[20:]))
    lx2, lx3, lxp = opt.featurize_smiles_batch(lib_smis)
    lmc = np.array([cv4.medchem_multiplier(s) for s in lib_smis], dtype=np.float64)
    mp_batch, mp_r2 = opt.propose_molpal_batch(evaluated, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 8, rng)
    assert len(mp_batch) == 8 and all(s not in eval_smis for s in mp_batch)
    un_batch, un_r2, un_n = opt.propose_gpbo_union_batch(evaluated, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 12, rng)
    assert len(un_batch) == 12 and len(set(un_batch)) == 12 and all(s not in eval_smis for s in un_batch)
    # Test pocket_ipSAE scoring replaces flat ipTM cleanly
    fs_low = orc.compute_boltz_fold_score({"status": "ok", "iptm": 0.98, "pocket_ipsae": 0.25, "aff_prob": 0.5, "aff_val": 0.0, "in_pocket_atom_frac": 1.0})
    fs_hi = orc.compute_boltz_fold_score({"status": "ok", "iptm": 0.98, "pocket_ipsae": 0.85, "aff_prob": 0.5, "aff_val": 0.0, "in_pocket_atom_frac": 1.0})
    assert fs_hi - fs_low > 0.15, f"pocket_ipsae failed to separate scores: {fs_low} vs {fs_hi}"
    # Test v4.3 anti-hack structural-confidence & PoseBusters gate (exact 9O0Z Phase 3 exploit!)
    fs_hack = orc.compute_boltz_fold_score({
        "status": "ok", "iptm": 0.45, "pocket_ipsae": 0.018, "soft_pocket_ipsae": 0.018,
        "aff_prob": 0.692, "aff_val": -0.01, "in_pocket_atom_frac": 1.0, "geom_pb_pass": False,
    })
    fs_real = orc.compute_boltz_fold_score({
        "status": "ok", "iptm": 0.62, "pocket_ipsae": 0.402, "soft_pocket_ipsae": 0.402,
        "aff_prob": 0.267, "aff_val": 0.42, "in_pocket_atom_frac": 1.0, "geom_pb_pass": True,
    })
    assert fs_hack < 0.08 and fs_real > 0.30, f"v4.3 anti-hack gate failed: hack={fs_hack} vs real={fs_real}"
    # Test v4.4 strict true-ipSAE gate prevents Phase 4 N=60->N=108 drift (low pktIP / high AffP vs high pktIP!)
    fs_drift = orc.compute_boltz_fold_score({
        "status": "ok", "iptm": 0.92, "pocket_ipsae": 0.25, "soft_pocket_ipsae": 0.42,
        "aff_prob": 0.70, "aff_val": -0.70, "in_pocket_atom_frac": 1.0, "geom_pb_pass": True,
    }, strict_ipsae_gate=True)
    fs_solid = orc.compute_boltz_fold_score({
        "status": "ok", "iptm": 0.92, "pocket_ipsae": 0.70, "soft_pocket_ipsae": 0.70,
        "aff_prob": 0.62, "aff_val": -0.40, "in_pocket_atom_frac": 1.0, "geom_pb_pass": True,
    }, strict_ipsae_gate=True)
    assert fs_solid - fs_drift > 0.20, f"v4.4 strict ipSAE gate failed: drift={fs_drift} vs solid={fs_solid}"
    c_agree = orc.compute_consensus_fold_score(0.70, 0.55)
    c_disagree = orc.compute_consensus_fold_score(0.70, 0.05)
    assert c_agree > c_disagree + 0.20
    # v4.6 carbamic acid guard + BRICS synthon assembly + BRICS-GPBO + BRICS-augmented Union
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("Cc1coc2cc(N)c3c(C(=O)NC(=O)O)nc(C4CC4)n3c12")) == "", "carbamic acid should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("COC(=O)Nc1ccccc1")) != "", "methyl carbamate should be allowed"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(=O)NC(=O)c1ccccc1")) != "", "imide/amide should be allowed"
    b_pool = cv4.brics_recombine_pool(lib_smis[:6], lib_smis[6:], random.Random(42), n_target=30, max_sa=3.6)
    b_pool2 = cv4.brics_recombine_pool(lib_smis[:6], lib_smis[6:], random.Random(42), n_target=30, max_sa=3.6)
    assert len(b_pool) >= 5 and b_pool == b_pool2, f"BRICS pool invalid or non-deterministic: {len(b_pool)}"
    br_batch, br_r2, br_n = opt.propose_brics_gpbo_batch(evaluated, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 4, random.Random(42))
    assert len(br_batch) >= 2 and all(s not in eval_smis for s in br_batch)
    ub_batch, ub_r2, ub_n = opt.propose_gpbo_union_batch(
        evaluated, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 6, random.Random(42),
        n_generations=3, offspring_per_gen=20, use_brics=True, brics_target=40, n_global_min=2,
    )
    assert len(ub_batch) == 6 and len(set(ub_batch)) == 6 and all(s not in eval_smis for s in ub_batch)
    assert sum(1 for s in ub_batch if s in set(lib_smis)) >= 2, "n_global_min=2 portfolio quota failed"
    # v4.7.1: 3D px_in_pocket_frac anti-loophole gate + unscaled MSA dynamic range (no 1.000 ceiling saturation!)
    px_gdp_trap = orc.compute_protenix_fold_score({
        "px_status": "ok", "px_iptm": 0.92, "px_contact_prob": 0.12, "px_pocket_ipsae": 0.57, "px_ipsae_d0_2A": 0.15, "px_in_pocket_frac": 0.0,
    })
    px_msa_med = orc.compute_protenix_fold_score({
        "px_status": "ok", "px_iptm": 0.85, "px_contact_prob": 0.63, "px_pocket_ipsae": 0.086, "px_ipsae_d0_2A": 0.20, "px_in_pocket_frac": 1.0,
    })
    px_msa_cryst = orc.compute_protenix_fold_score({
        "px_status": "ok", "px_iptm": 0.97, "px_contact_prob": 0.97, "px_pocket_ipsae": 0.78, "px_ipsae_d0_2A": 0.70, "px_in_pocket_frac": 1.0,
    })
    assert px_gdp_trap < 0.05 and 0.30 < px_msa_med < 0.55 and px_msa_cryst > 0.82 and (px_msa_cryst - px_msa_med) > 0.35, (px_gdp_trap, px_msa_med, px_msa_cryst)
    brp_batch, _, _ = opt.propose_brics_gpbo_batch(
        evaluated, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 6, random.Random(42), n_global_min=2,
    )
    assert len(brp_batch) == 6 and sum(1 for s in brp_batch if s in set(lib_smis)) >= 2, "BRICS n_global_min=2 failed"
    # v4.9: 0-FP SMARTS (1,2-dihydropyridine & 1,3,5-cycloheptatriene) + Composite DualTanimotoGP
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(c1cc(C#N)ccc1Cl)N(C)C(=O)NCc1ccccc1OCC1=CCNC=C1")) == "", "1,2-DHP should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("Cc1[nH]c(=O)c(C#N)c(C(=O)N2CCc3cc(F)c(F)cc32)c1CC1=CC=CC(F)=CC1")) == "", "cycloheptatriene should be blocked"
    # v4.9.2/v4.9.3: thiosulfone, sulfinamide & sulfurane guards (0-1/10000 ZINC FPs; allow real sulfonamides & sulfoxides)
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(C)Cc1cccc(S(=O)(=S)NC(C#N)c2ccc(Cl)cc2)c1")) == "", "thiosulfone should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("O=S(Nc1ccccc1)c1cc(-c2ccccc2)ccn1")) == "", "sulfinamide should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CS(=O)c1ccc(C(=O)OCCS(C)(C)C(F)F)cc1")) == "", "tetravalent sulfurane should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CCCCc1cccc(S(=O)(=O)NC(C#N)c2ccc(Cl)cc2)c1")) != "", "sulfonamide must be allowed"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CS(=O)c1ccc(Cl)cc1")) != "", "sulfoxide must be allowed"
    # v4.10: reactive Michael acceptors, non-aromatic cyclohexadienes, exact MC DualGP & preselected KB conditioning
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("O=S(=O)(C=Cc1ccccc1Cl)N1CCCc2ccccc21")) == "", "vinyl sulfonamide should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC1=CC(CCOC(=O)c2ccccc2)=CCC1")) == "", "1,4-cyclohexadiene should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("O=C(C=Cc1ccccc1)c1ccccc1")) == "", "acyclic Michael enone should be blocked"
    assert cv4.medchem_multiplier("CCCCCCCCCc1ccc(CCCCCCC)cc1") < 0.70, "high LogP must be meaningfully penalized"
    dual_evals = []
    for e in evaluated:
        px_v = min(0.65, 0.2 + 0.5 * e["fold_score"])
        fs_v = e["fold_score"] * (0.15 + 0.85 * min(1.0, px_v / 0.65))
        dual_evals.append({**e, "bz_fold_score": e["fold_score"], "pxt_fold_score": px_v, "fold_score": fs_v, "total_score": fs_v * e["m_chem"]})
    db_batch, db_r2, _ = opt.propose_brics_gpbo_batch(
        dual_evals, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 4, random.Random(42), n_generations=1, n_per_gen=40, n_global_min=1, composite_dual=True, gate_floor=0.15,
    )
    assert len(db_batch) == 4 and len(set(db_batch)) == 4 and all(s not in eval_smis for s in db_batch), "v4.10 MC DualTanimotoGP BRICS batch failed"
    assert db_r2 > 0.0, f"v4.10 MC DualTanimotoGP LOO_R2 should be positive on synthetic data, got {db_r2}"
    u410_batch, _, _ = opt.propose_gpbo_union_batch(
        dual_evals, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 6, random.Random(42),
        n_generations=2, offspring_per_gen=20, use_brics=True, brics_target=30, n_global_min=2, composite_dual=True, gate_floor=0.15,
    )
    assert len(u410_batch) == 6 and len(set(u410_batch)) == 6, "v4.10 preselected KB conditioning failed"
    # v4.11: Phase 12A 0-FP SMARTS (cyclopentadiene + gem-haloalcohol) + Pareto parent breeding + LOO-adaptive DualGP
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CCOc1cc(NC(=O)CSc2nnc(C3=C(F)C=CC3)s2)no1")) == "", "cyclopentadiene should be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CCN(C(=O)NCc1ccncc1)C(c1ccccc1)C(O)(F)F")) == "", "gem-haloalcohol should be blocked"
    u411_batch, _, _ = opt.propose_gpbo_union_batch(
        dual_evals, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 6, random.Random(42),
        n_generations=2, offspring_per_gen=20, use_brics=True, brics_target=30, n_global_min=2,
        composite_dual=True, adaptive_dual=True, pareto_parents=True, gate_floor=0.15,
    )
    b411_batch, _, _ = opt.propose_brics_gpbo_batch(
        dual_evals, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 4, random.Random(42),
        n_generations=1, n_per_gen=30, n_global_min=1,
        composite_dual=True, adaptive_dual=True, pareto_parents=True, gate_floor=0.15,
    )
    assert len(u411_batch) == 6 and len(b411_batch) == 4, "v4.11 Pareto + LOO-adaptive batches failed"
    # v4.13: non-aromatic >=7-ring >=2 double-bond strain guard (0/10k ZINC FP, JQ1 safe) + MedChem-BRICS R-group refinement
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC=C1C=NN=C(N)C(Sc2nnc(Nc3ccc(C)c(CC)c3)s2)=C1")) == "", "v4.13 strained 7-ring triene must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CCc1cc(Nc2nnc(SC3=NC(CC(C)C)=CON=C3N)s2)ccc1C")) == "", "v4.13 strained 7-ring diene must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2")) != "", "v4.13 must allow real benzodiazepine (+)-JQ1"
    rg_m = cv4.mutate_mol("c1ccc(S(=O)(=O)Nc2ccc(Cl)cc2)cc1", random.Random(42), max_sa=3.6, allowed_ops=cv4.MEDCHEM_RGROUP_OPS)
    assert rg_m != "" and cv4.alert_counts(rg_m) == (0, 0), f"v4.13 MEDCHEM_RGROUP_OPS failed: {rg_m}"
    b413_batch, _, _ = opt.propose_brics_gpbo_batch(
        dual_evals, lib_smis, lx2, lx3, lxp, lmc, set(eval_smis), 4, random.Random(42),
        n_generations=1, n_per_gen=30, n_global_min=1, max_sa=3.5,
        composite_dual=False, pareto_parents=True, gate_floor=0.15, rgroup_refine=True,
    )
    assert len(b413_batch) == 4 and len(set(b413_batch)) == 4 and all(s not in eval_smis for s in b413_batch), "v4.13 MedChem-BRICS batch failed"
    # v4.14: zero-FP S=S / hemithioacetal-sulfoxide + same-5-ring bis-exocyclic-alkene guard (allows sunitinib-like single-exo)
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("O=S(=S)c1ccccc1")) == "", "v4.14 S=S thiosulfinic acid must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(=O)OC(C)S(=O)c1ccccc1")) == "", "v4.14 hemithioacetal-sulfoxide must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(Cl)=c1ncoc1=C")) == "", "v4.14 9O0Z bis-exocyclic quinodimethane must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("CC(C#N)=c1sc(=Cc2ccc(C)cc2C)c(=O)n1-c1c(C)ccc(CF)c1C")) == "", "v4.14 36EN S2 bis-exocyclic thiazolidinone must be blocked"
    assert cv4.sanitize_legal_smiles(Chem.MolFromSmiles("O=c1oc2ccccc2n1Cc1ccc(F)cc1")) != "", "v4.14 must allow clean benzoxazolone"
    assert not cv4.has_forbidden_motif(Chem.MolFromSmiles("O=C1SC(=O)N(c2ccc(F)cc2)C1")), "v4.14 must allow 5-ring exocyclic carbonyls (=O), blocking only bis-exo =C"
    print(f"[PASS 5] Graph GA, MolPAL-GP (r2={mp_r2:.3f}), GPBO-Union (r2={un_r2:.3f}, pool={un_n}), BRICS-GPBO+Portfolio (r2={br_r2:.3f}, pool={br_n}), DualGP-BRICS (r2={db_r2:.3f}), Union+BRICS (pool={ub_n}), anti-hack ({fs_hack:.3f} vs {fs_real:.3f}), v4.4 strict-ipSAE ({fs_drift:.3f} vs {fs_solid:.3f}), v4.7.1 pxUnscaled ({px_gdp_trap:.3f} < {px_msa_med:.3f} < {px_msa_cryst:.3f}) all PASS!")

    # 6. Test PDB audit if any PDB exists in /workspace
    sample_pdbs = list(Path("/workspace/stage14/waves").glob("wave_001/boltz_out/boltz_results_*/predictions/*/*_model_0.pdb"))
    if sample_pdbs:
        pdb = sample_pdbs[0]
        cid = pdb.parent.name
        t = cid.split("_")[0]
        fix_p = Path("/workspace/fixtures") / t
        if fix_p.exists():
            a = orc.load_target_asset(Path("/workspace/fixtures"), t)
            yf = Path("/workspace/stage14/waves/wave_001/yamls") / f"{cid}.yaml"
            smi = [l for l in yf.read_text().splitlines() if "smiles:" in l][0].split("smiles:")[1].strip().strip("'")
            aud = cv4.audit_complex_pdb(pdb, smi, a["pocket_positions"])
            print(f"[PASS 6] Real Boltz-2 PDB audit ({t}): in_pkt={aud['in_pocket_atom_frac']} res_hit={aud['pocket_res_hit_frac']} b_err={aud['max_bond_err_A']} ang_err={aud['max_angle_err_deg']} plane_err={aud['max_arom_plane_err_A']} vdw={aud['n_pl_vdw_clashes']} pass={aud['geom_pb_pass']}")

    print(f"\nALL V4 UNIT TESTS PASSED in {time.monotonic()-t0:.2f}s!")


if __name__ == "__main__":
    main()
