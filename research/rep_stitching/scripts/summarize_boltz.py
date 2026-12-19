"""Summarize independent Boltz-2 (ipSAE, ipTM, Affinity) evaluation results."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

p = Path(sys.argv[1])
rows = json.loads(p.read_text())
print(f"Loaded {len(rows)} Boltz-2 scored molecules (ok={sum(1 for r in rows if r.get('ok'))})")

by_arm = defaultdict(list)
for r in rows:
    if r.get("ok"):
        by_arm[r["arm"]].append(r)

print(f"\n{'Arm':38s} {'n':>2s} | {'ipSAE avg (best)':>17s} | {'ipTM avg (best)':>17s} | {'AffP avg (best)':>17s} | {'AffV avg (best)':>17s} | {'Vina avg (best)':>17s}")
print("-" * 138)
for arm, rs in by_arm.items():
    ip = [r["ipsae"] for r in rs if r.get("ipsae") is not None]
    tm = [r["iptm"] for r in rs if r.get("iptm") is not None]
    ap = [r["aff_prob"] for r in rs if r.get("aff_prob") is not None]
    av = [r["aff_val"] for r in rs if r.get("aff_val") is not None]
    vn = [r["vina"] for r in rs if r.get("vina") is not None]
    fmt = lambda a, fn: f"{np.mean(a):.3f} ({fn(a):.3f})" if a else "-"
    print(f"{arm:38s} {len(rs):2d} | {fmt(ip, max):>17s} | {fmt(tm, max):>17s} | {fmt(ap, max):>17s} | {fmt(av, min):>17s} | {fmt(vn, min):>17s}")

print("\n=== TOP 12 DE NOVO CANDIDATES BY BOLTZ-2 AFFINITY VALUE (lower = stronger IC50) ===")
cands = [r for r in rows if r.get("ok") and r["arm"] != "ref_crystal_jq1" and r.get("aff_val") is not None]
for i, r in enumerate(sorted(cands, key=lambda x: x["aff_val"])[:12], 1):
    v = f"{r['vina']:.2f}" if r.get("vina") is not None else "n/a"
    q = f"{r['qed']:.3f}" if r.get("qed") is not None else "n/a"
    print(f"{i:2d}. {r['arm']:34s} | AffV={r['aff_val']:+.3f} AffP={r['aff_prob']:.3f} ipSAE={r['ipsae']:.3f} ipTM={r['iptm']:.3f} Vina={v} QED={q} | {r['smiles']}")

print("\n=== TOP 10 DE NOVO CANDIDATES BY BOLTZ-2 ipSAE (higher = tighter interface) ===")
for i, r in enumerate(sorted(cands, key=lambda x: -(x.get("ipsae") or 0))[:10], 1):
    v = f"{r['vina']:.2f}" if r.get("vina") is not None else "n/a"
    q = f"{r['qed']:.3f}" if r.get("qed") is not None else "n/a"
    print(f"{i:2d}. {r['arm']:34s} | ipSAE={r['ipsae']:.3f} ipTM={r['iptm']:.3f} AffP={r['aff_prob']:.3f} AffV={r['aff_val']:+.3f} Vina={v} QED={q} | {r['smiles']}")
