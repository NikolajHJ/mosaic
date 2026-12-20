"""Stage 9C (v3.3 Deep-30 on BRD4 & 4ZZN, -n 4 CPU-friendly for gpuv100/gpua100).

Completes full 8-target coverage of Pure Ergodic Graph v3.3 (patched 21/21 FG grammar +
zero-parameter monotonic RDKit PAINS/Brenk proposal gate + Deep-30 patience=8 top-3 beam)
and provides a direct paired ablation against ungated Stage 7 Deep-30 on BRD4 and 4ZZN.

Uses ProcessPoolExecutor(max_workers=2) with 2 GNINA CPUs/worker (4 total cores) to fit
strictly inside LSF '-n 4' GPU allocations for faster cluster scheduling.

Usage:
  python hpc_stage9c_v33_deep30_brd4_4zzn.py BRD4
  python hpc_stage9c_v33_deep30_brd4_4zzn.py 4ZZN
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORK = Path("/work3/s224177/research_v3_20261218")
sys.path.insert(0, str(WORK))

import hpc_stage9b_v33_deep30_dbmol as s9b

BATCHES_9C = {
    "BRD4": [
        ("v33_deep30_brd4_c25", "brd4", "blank_c25", "C" * 25),
        ("v33_deep30_brd4_benz", "brd4", "benzene", "c1ccccc1"),
    ],
    "4ZZN": [
        ("v33_deep30_4zzn_c25", "4zzn", "blank_c25", "C" * 25),
        ("v33_deep30_4zzn_benz", "4zzn", "benzene", "c1ccccc1"),
    ],
}


def main():
    key = sys.argv[1].upper() if len(sys.argv) > 1 else "BRD4"
    assert key in BATCHES_9C, f"Unknown batch {key}"
    s9b.DEST.mkdir(exist_ok=True, parents=True)
    runs = []
    # Strictly <= 4 total CPU threads (2 workers x 2 GNINA CPUs) for LSF -n 4
    with ProcessPoolExecutor(max_workers=2) as pool:
        for job in BATCHES_9C[key]:
            runs.append(s9b.run_v33_deep30(*job, pool))
    print(f"\n=== INLINE STAGE 4 HELD-OUT + 3D CLASH AUDIT (Stage 9C {key}) ===", flush=True)
    s9b.run_inline_heldout(key, runs)
    (s9b.DEST / f"done_{key}.txt").write_text(f"STAGE9C_{key}_DONE\n")
    print(f"=== STAGE9C_{key}_DONE ===", flush=True)


if __name__ == "__main__":
    main()
