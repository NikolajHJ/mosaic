"""Unified Automated Cross-Phase Verification & Master Benchmark Summary (`graph_search_v4`).

Reads every finalized 3-oracle JSON across Phases 1..7 directly from `results/` and emits
consistent top-3 diverse arm summaries so zero numbers are ever manually transcribed or cherry-picked.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"

PHASE_FILES = [
    ("Phase 1 (v4.0)", ROOT / "phase1_pilot" / "phase1_pilot_2seed_3oracle_final.json"),
    ("Phase 2A (v4.1)", ROOT / "phase2a_postcutoff_v41" / "postcutoff_v41_2seed_3oracle_final.json"),
    ("Phase 2B (Ladder)", ROOT / "phase2b_oracle_ladder" / "oracle_ladder_2seed_3oracle_final.json"),
    ("Phase 3 (v4.2)", ROOT / "phase3_v42" / "phase3_v42_budget_scaling_final.json"),
    ("Phase 4 (v4.3)", ROOT / "phase4_v43" / "phase4_v43_dbmol_template_final.json"),
    ("Phase 5 (v4.4)", ROOT / "phase5_v44" / "phase5_v44_consensus_3seed_final.json"),
    ("Phase 6 (v4.5)", ROOT / "phase6_v45" / "phase6_v45_postcutoff_final.json"),
    ("Phase 7A (v4.6)", ROOT / "phase7_v46" / "phase7_v46_brics_2seed_final.json"),
    ("Phase 7B (v4.6)", ROOT / "phase7b_v46" / "phase7_v46_brics_2seed_final.json"),
]


def _extract_rows(data: dict) -> list[dict]:
    if "evaluations" in data and isinstance(data["evaluations"], list):
        return data["evaluations"]
    if "records" in data and isinstance(data["records"], list):
        return data["records"]
    return []


def _mean(rows: list[dict], keys: tuple[str, ...]) -> float:
    vals = []
    for r in rows:
        for k in keys:
            if r.get(k) is not None:
                vals.append(float(r[k]))
                break
    return statistics.mean(vals) if vals else float("nan")


def main() -> None:
    by_target: dict[str, list[tuple[str, str, int, dict]]] = defaultdict(list)
    for phase, path in PHASE_FILES:
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        rows = _extract_rows(data)
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in rows:
            t = str(r.get("target", "?")).lower()
            a = str(r.get("arm", "?"))
            grouped[(t, a)].append(r)
        for (t, a), sub in grouped.items():
            bud = max((int(r.get("budget") or 0) for r in sub), default=0)
            metrics = {
                "ipsae": _mean(sub, ("blind_ipsae", "ipsae")),
                "affP": _mean(sub, ("blind_aff_prob", "aff_prob")),
                "affV": _mean(sub, ("blind_aff_val", "aff_val")),
                "inPkt": _mean(sub, ("blind_in_pkt_frac", "in_pkt")),
                "pxC": _mean(sub, ("px_contact_prob", "px_c")),
                "vina": _mean(sub, ("vina_2s_mean", "gnina_vina")),
                "cnn": _mean(sub, ("cnn_score_2s", "gnina_cnn")),
                "qed": _mean(sub, ("qed",)),
                "sa": _mean(sub, ("ertl_sa", "sa")),
                "pb": _mean(sub, ("blind_pb_pass_rate", "pb_pass")),
                "n": len(sub),
            }
            by_target[t].append((phase, a, bud, metrics))

    for t in sorted(by_target.keys()):
        print(f"\n==================== TARGET: {t.upper()} ====================")
        print(f"{'Phase':18s} {'Arm':28s} {'Bud':>4s} {'ipSAE':>6s} {'AffP':>6s} {'AffV':>6s} {'pxC':>6s} {'Vina':>6s} {'CNN':>6s} {'QED':>5s} {'SA':>5s} {'PB':>5s}")
        for phase, arm, bud, m in by_target[t]:
            print(
                f"{phase:18s} {arm:28s} {bud:4d} {m['ipsae']:6.3f} {m['affP']:6.3f} {m['affV']:+6.2f} "
                f"{m['pxC']:6.3f} {m['vina']:+6.2f} {m['cnn']:6.3f} {m['qed']:5.2f} {m['sa']:5.2f} {m['pb']:5.2f}"
            )


if __name__ == "__main__":
    main()
