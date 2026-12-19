"""Stage 6 (MYPC RTX 4080): Statistical Scaling (n=5 Convergence) & Paired 3-Arm Expansion.

Runs two high-value statistical upgrades on top of Phase 2 (Stage 5) using the exact same
v3.2 log-product multi-fidelity oracle, official Ertl SA penalty, diverse 2-beam archive,
and automatic .npz cleanup (keeping WSL disk usage flat):

  Part A — Paired 3-Arm Statistical Expansion (GRU Latent vs Ergodic Graph vs Hybrid):
    - BRD4: clean_gru_04, clean_gru_05 (bringing BRD4 paired 3-arm study to n=5!)
    - DBMol 2P15: clean_gru_03 (bringing 2P15 paired 3-arm study to n=3; total n=8 paired starts!)

  Part B — n=5 Zero-Leakage 3D Pocket-Convergence Scaling (Ergodic Graph v3.2 log-product):
    - BRD4: rand_viable_01, rand_viable_02, rand_viable_03 (paired with existing c25 & benz -> n=5!)
    - DBMol 2P15: benzene, rand_viable_01, rand_viable_02
    - DBMol 3ZME: benzene, rand_viable_01
    - DBMol 2IOK: benzene, rand_viable_01
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORK = Path("/opt/bachelor-latent-study-20261217/research-v3-20261218")
STUDY = Path("/opt/bachelor-latent-study-20261217")
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import mypc_stage5_gru_vs_graph as s5  # type: ignore

# Add 3zme & 2iok to Stage 5's TARGETS dict cleanly
for tname in ("3zme", "2iok"):
    s5.TARGETS[tname] = {
        "pdb": str(STUDY / "dbmol7-fixtures" / tname / "protein.pdb"),
        "sdf": str(STUDY / "dbmol7-fixtures" / tname / "reference.sdf"),
        "pocket_json": str(STUDY / "dbmol7-fixtures" / tname / "pocket.json"),
    }

STAGE6_DEST = WORK / "stage6_scaling"
s5.DEST = STAGE6_DEST

RAND_STARTS = {
    "benzene": "c1ccccc1",
    "rand_viable_01": "O=C1NN(c2ccc3ccsc3c2)CCO1",
    "rand_viable_02": "O=C1C(=S)Oc2cc(-c3cnsc3)ccc21",
    "rand_viable_03": "Nc1cc(C(=O)O)c2cc(-c3ccccc3)nnc2c1",
}


def main():
    STAGE6_DEST.mkdir(exist_ok=True, parents=True)
    s5.torch.set_num_threads(2)
    spec = [s for s in s5.native_specs(s5.TRAIN) if s["reference"] == "natural-gru-1024"][0]
    decoder = s5.load_spec(s5.TRAIN, spec)
    decoder.eval()

    # Draw 5 deterministic clean GRU prior starts (01..03 match Stage 5; 04 & 05 are fresh!)
    clean_starts = s5.sample_gru_prior_starts(decoder, n=5, seed=20261219)
    (STAGE6_DEST / "clean_gru_starts_n5.json").write_text(
        json.dumps([{"id": sid, "smiles": smi} for sid, smi, _ in clean_starts], indent=2)
    )
    print(f"=== Stage 6 Scaling & Expansion ({len(clean_starts)} clean GRU prior starts ready) ===", flush=True)
    for sid, smi, _ in clean_starts:
        print(f"  {sid}: {smi}", flush=True)

    start_by_id = {sid: (smi, z) for sid, smi, z in clean_starts}

    jobs = []
    # Part A: Paired 3-Arm Expansion (BRD4 clean_gru_04/05 + 2P15 clean_gru_03)
    for sid in ("clean_gru_04", "clean_gru_05"):
        smi0, z0 = start_by_id[sid]
        for arm in ("gru_latent", "ergodic_graph", "hybrid_gru_graph"):
            jobs.append((f"brd4_{arm}_{sid}", "brd4", arm, sid, smi0, z0))
    smi3, z3 = start_by_id["clean_gru_03"]
    for arm in ("gru_latent", "ergodic_graph", "hybrid_gru_graph"):
        jobs.append((f"2p15_{arm}_clean_gru_03", "2p15", arm, "clean_gru_03", smi3, z3))

    # Part B: n=5 Zero-Leakage Convergence Scaling (Ergodic Graph v3.2 log-product)
    for sid in ("rand_viable_01", "rand_viable_02", "rand_viable_03"):
        jobs.append((f"brd4_v32_logprod_{sid}", "brd4", "ergodic_graph", sid, RAND_STARTS[sid], None))
    for sid in ("benzene", "rand_viable_01", "rand_viable_02"):
        jobs.append((f"2p15_v32_logprod_{sid}", "2p15", "ergodic_graph", sid, RAND_STARTS[sid], None))
    for tname in ("3zme", "2iok"):
        for sid in ("benzene", "rand_viable_01"):
            jobs.append((f"{tname}_v32_logprod_{sid}", tname, "ergodic_graph", sid, RAND_STARTS[sid], None))

    all_res = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for label, tname, arm, sid, smi0, z0 in jobs:
            all_res.append(s5.run_arm(label, tname, arm, sid, smi0, z0, decoder, pool, macro_steps=12))

    (STAGE6_DEST / "stage6_scaling_all.json").write_text(json.dumps(all_res, indent=2))
    (STAGE6_DEST / "done.txt").write_text("STAGE6_SCALING_DONE\n")
    print("=== STAGE6_SCALING_DONE ===", flush=True)


if __name__ == "__main__":
    main()
