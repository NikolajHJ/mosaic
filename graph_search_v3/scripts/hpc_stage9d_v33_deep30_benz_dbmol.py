"""Stage 9D (-n 4 gpuv100): Multi-Start v3.3 Deep-30 (benzene starts) across all 6 DBMol LIT-PCBA targets.

Complements Stage 9B (blank_c25 starts) and Stage 9C (BRD4 + 4ZZN C25 & benzene) with
non-overlapping benzene starts across 2P15, 2V3D, 2IOK, 3A2I, 3ZME, and 5L2M — enabling
full 8-target multi-start 3D convergence & zero-alert medicinal-chemistry evaluation of
Pure Ergodic Graph v3.3 with inline Stage 4 held-out scoring (Boltz-2 seed=42 + 2-seed
GNINA + 3D vdW clash audit).

Strictly uses ProcessPoolExecutor(max_workers=2) (4 total CPU threads) for LSF '-n 4'.

Usage:
  python hpc_stage9d_v33_deep30_benz_dbmol.py P2V   # 2p15 + 2v3d (benzene)
  python hpc_stage9d_v33_deep30_benz_dbmol.py I3A   # 2iok + 3a2i (benzene)
  python hpc_stage9d_v33_deep30_benz_dbmol.py Z5L   # 3zme + 5l2m (benzene)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORK = Path("/work3/s224177/research_v3_20261218")
sys.path.insert(0, str(WORK))

import hpc_stage9b_v33_deep30_dbmol as s9b

BATCHES_9D = {
    "P2V": [
        ("v33_deep30_2p15_benz", "2p15", "benzene", "c1ccccc1"),
        ("v33_deep30_2v3d_benz", "2v3d", "benzene", "c1ccccc1"),
    ],
    "I3A": [
        ("v33_deep30_2iok_benz", "2iok", "benzene", "c1ccccc1"),
        ("v33_deep30_3a2i_benz", "3a2i", "benzene", "c1ccccc1"),
    ],
    "Z5L": [
        ("v33_deep30_3zme_benz", "3zme", "benzene", "c1ccccc1"),
        ("v33_deep30_5l2m_benz", "5l2m", "benzene", "c1ccccc1"),
    ],
}


def main():
    key = sys.argv[1].upper() if len(sys.argv) > 1 else "P2V"
    assert key in BATCHES_9D, f"Unknown batch {key}"
    s9b.DEST.mkdir(exist_ok=True, parents=True)
    runs = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for job in BATCHES_9D[key]:
            runs.append(s9b.run_v33_deep30(*job, pool))
    print(f"\n=== INLINE STAGE 4 HELD-OUT + 3D CLASH AUDIT (Stage 9D {key}) ===", flush=True)
    s9b.run_inline_heldout(f"9D_{key}", runs)
    (s9b.DEST / f"done_9D_{key}.txt").write_text(f"STAGE9D_{key}_DONE\n")
    print(f"=== STAGE9D_{key}_DONE ===", flush=True)


if __name__ == "__main__":
    main()
