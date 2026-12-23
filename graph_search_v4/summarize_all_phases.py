"""Unified Automated Cross-Phase Verification & Master Benchmark Summary (`graph_search_v4`).

Reads every finalized 3-oracle JSON across Phases 1..8 (including Phase 8 MSA-folded Protenix Base
3D cross-validation and 6x6 selectivity) directly from `results/` and emits consistent top-3
diverse arm summaries so zero numbers are ever manually transcribed or cherry-picked.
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
    ("Phase 9 (v4.7)", ROOT / "phase9_v47" / "phase9_v47_oracle_scaling_final.json"),
    ("Phase 9B (v4.8)", ROOT / "phase9b_v48" / "phase9_v47_oracle_scaling_final.json"),
    ("Phase 10A (v4.9)", ROOT / "phase10a_v49" / "phase9_v47_oracle_scaling_final.json"),
    ("Phase 10B (v4.9)", ROOT / "phase10b_v49" / "phase9_v47_oracle_scaling_final.json"),
]
PHASE8_MSA = ROOT / "phase8_msa_sel" / "phase8_msa_protenix_3d_audit.json"
PHASE8_SEL = ROOT / "phase8_msa_sel" / "phase8_selectivity_6x6_v46.json"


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
                "pxC": _mean(sub, ("px_contact_prob", "px_msa_contact_prob", "px_c")),
                "vina": _mean(sub, ("vina_2s_mean", "gnina_vina")),
                "cnn": _mean(sub, ("cnn_score_2s", "gnina_cnn")),
                "qed": _mean(sub, ("qed",)),
                "sa": _mean(sub, ("ertl_sa", "sa")),
                "pb": _mean(sub, ("blind_pb_pass_rate", "pb_pass_rate", "pb_pass")),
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

    if PHASE8_MSA.exists():
        p8 = json.loads(PHASE8_MSA.read_text())
        g8: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in p8.get("records", []):
            g8[(str(r["target"]).lower(), str(r["arm"]))].append(r)
        print("\n==================== PHASE 8: MSA-FOLDED PROTENIX BASE v1.0.0 + 3D CONVERGENCE ====================")
        print(f"{'Target':9s} {'Arm':18s} {'pLDDT':>6s} {'ipTM':>6s} {'px_pktIP':>8s} {'pxC':>6s} {'pxInPkt':>7s} {'pktLigC':>8s} {'pktJacc':>7s}")
        for t in ["brd4", "4zzn", "2p15full", "3zmefull", "21er", "9o0z", "9tht", "36en"]:
            for a in sorted([a for (tt, a) in g8 if tt == t], key=lambda x: (x != "crystal", x)):
                rs = g8[(t, a)]
                print(
                    f"{t:9s} {a:18s} {_mean(rs, ('px_plddt',)):6.1f} {_mean(rs, ('px_iptm',)):6.3f} "
                    f"{_mean(rs, ('px_pocket_ipsae',)):8.3f} {_mean(rs, ('px_contact_prob',)):6.3f} "
                    f"{_mean(rs, ('px_in_pocket_frac',)):7.2f} {_mean(rs, ('pkt_aligned_lig_cent_A',)):7.2f}A "
                    f"{_mean(rs, ('bz_vs_pxmsa_pkt_jacc',)):7.2f}"
                )

    if PHASE8_SEL.exists():
        sel = json.loads(PHASE8_SEL.read_text())
        print("\n==================== PHASE 8: 6x6 CROSS-TARGET SELECTIVITY ====================")
        for para, pmap in sel.get("paradigms", {}).items():
            d_ips = []
            for src_t, info in pmap.items():
                sc = info["scores"]
                on_ip = sc[src_t]["ipsae"]
                off_ip = statistics.mean(v["ipsae"] for k, v in sc.items() if k != src_t)
                on_ap = sc[src_t]["aff_prob"]
                off_ap = statistics.mean(v["aff_prob"] for k, v in sc.items() if k != src_t)
                d_ips.append(on_ip - off_ip)
                print(f"  {para:12s} | {src_t:8s}: on_ipSAE={on_ip:.3f} dIpSAE={on_ip-off_ip:+.3f} | on_AffP={on_ap:.3f} dAffP={on_ap-off_ap:+.3f}")
            print(f"  -> {para} mean dIpSAE = {statistics.mean(d_ips):+.3f} ({sum(1 for x in d_ips if x > 0)}/{len(d_ips)} positive)")


if __name__ == "__main__":
    main()
