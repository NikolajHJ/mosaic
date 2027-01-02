#!/usr/bin/env python3
"""Build a standard panel JSON from Proof P2 live perturbation records for UNSEEN Protenix-Base + MSA
causal transfer verification, and analyze the completed Protenix outputs with strict within-anchor
permutation tests controlling for anchor fixed effect and realized Voronoi step norm |dz|.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


KEEP_DIRS = ("pos_1hZ", "pos_1hZ_5seed", "head_ipSAE", "head_aff", "const_meanG", "scalar4_raw", "wrong_prot", "orth_rand", "neg_1hZ")


def build_panel(p2_jsons: list[Path], out_panel: Path) -> None:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for pj in p2_jsons:
        d = json.loads(pj.read_text())
        tgt = str(d["target"]).lower()
        recs = [r for r in d["records"] if r["part"] == "P2" and r["dir"] in KEEP_DIRS]
        for r in recs:
            for role_tag, smi in (("base", r["anchor_smi"]), (r["dir"], r["pert_smi"])):
                key = (tgt, smi)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "target": tgt,
                    "arm": f"P2_{role_tag}",
                    "role": f"P2_{role_tag}",
                    "name": f"{tgt}_p2_{len(rows):04d}",
                    "smiles": smi,
                })
    out_panel.parent.mkdir(parents=True, exist_ok=True)
    out_panel.write_text(json.dumps(rows, indent=2))
    print(f"Wrote unseen Protenix P2 panel: {out_panel} ({len(rows)} unique target-ligand pairs across {[p.name for p in p2_jsons]})")


def within_anchor_perm(sub: list[dict], x_key: str, y_key: str, n_perm: int = 10000, seed: int = 0) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    by_a: dict[str, list[dict]] = {}
    for r in sub:
        by_a.setdefault((r["target"], r["anchor_smi"]), []).append(r)
    blocks = []
    for lst in by_a.values():
        if len(lst) < 3:
            continue
        x = np.array([r[x_key] for r in lst], dtype=float)
        s = np.array([r["realized_step"] for r in lst], dtype=float)
        y = np.array([r[y_key] for r in lst], dtype=float)
        x -= x.mean()
        s -= s.mean()
        y -= y.mean()
        ss = float(np.dot(s, s))
        if ss > 1e-12:
            x = x - (float(np.dot(x, s)) / ss) * s
            y = y - (float(np.dot(y, s)) / ss) * s
        blocks.append((x, y))
    if not blocks:
        return float("nan"), 1.0, 0
    x_all = np.concatenate([b[0] for b in blocks])
    y_all = np.concatenate([b[1] for b in blocks])
    obs = float(np.corrcoef(x_all, y_all)[0, 1])
    cnt = 0
    for _ in range(n_perm):
        yp = np.concatenate([rng.permutation(b[1]) for b in blocks])
        if float(np.corrcoef(x_all, yp)[0, 1]) >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1), len(x_all)


def analyze(p2_jsons: list[Path], px_json: Path, out_json: Path) -> None:
    px_raw = json.loads(px_json.read_text())
    px_rows = px_raw.get("rows") or px_raw.get("results") or (px_raw if isinstance(px_raw, list) else [])
    px_map: dict[tuple[str, str], dict[str, float]] = {}
    for row in px_rows:
        tgt = str(row.get("target", "")).lower()
        smi = str(row.get("smiles", ""))
        if not tgt or not smi:
            continue
        ip_p = row.get("px3d_pkt_ipsae", row.get("px_pkt_ipsae", row.get("protenix_pkt_ipsae")))
        ip_g = row.get("px3d_ipsae", row.get("px_ipsae", row.get("protenix_ipsae")))
        occ = row.get("px3d_pkt_occ", row.get("px_pkt_occ"))
        if ip_p is None and ip_g is not None:
            ip_p = ip_g
        if ip_p is not None:
            px_map[(tgt, smi)] = {
                "px_pkt": float(ip_p),
                "px_glob": float(ip_g) if ip_g is not None else float(ip_p),
                "px_occ": float(occ) if occ is not None else float("nan"),
            }

    joined: list[dict[str, Any]] = []
    for pj in p2_jsons:
        d = json.loads(pj.read_text())
        tgt = str(d["target"]).lower()
        for r in d["records"]:
            if r["part"] != "P2" or r["dir"] not in KEEP_DIRS:
                continue
            b = px_map.get((tgt, r["anchor_smi"]))
            p = px_map.get((tgt, r["pert_smi"]))
            if b is None or p is None:
                continue
            rec = dict(r)
            rec["target"] = tgt
            rec["base_px_pkt"] = b["px_pkt"]
            rec["pert_px_pkt"] = p["px_pkt"]
            rec["d_px_pkt"] = p["px_pkt"] - b["px_pkt"]
            rec["d_px_glob"] = p["px_glob"] - b["px_glob"]
            joined.append(rec)

    summary: dict[str, Any] = {"n_joined": len(joined), "by_target": {}, "pooled": {}}
    for label, sub in [("pooled", joined)] + [
        (t, [r for r in joined if r["target"] == t]) for t in sorted(set(r["target"] for r in joined))
    ]:
        block: dict[str, Any] = {"n": len(sub), "within_anchor": {}, "by_dir_mid": {}, "by_dir_all": {}}
        for role in ("all", "mid", "elite"):
            s_r = sub if role == "all" else [r for r in sub if r["role"] == role]
            r_px, p_px, n_px = within_anchor_perm(s_r, "lin_pred_dL", "d_px_pkt")
            r_bz, p_bz, _ = within_anchor_perm(s_r, "lin_pred_dL", "d_ip")
            r_cross, p_cross, _ = within_anchor_perm(s_r, "d_ip", "d_px_pkt")
            block["within_anchor"][role] = {
                "n": n_px,
                "g1hZ_vs_d_px_pkt_r": round(r_px, 4), "g1hZ_vs_d_px_pkt_p": round(p_px, 4),
                "g1hZ_vs_d_bz_ip_r": round(r_bz, 4), "g1hZ_vs_d_bz_ip_p": round(p_bz, 4),
                "d_bz_ip_vs_d_px_pkt_r": round(r_cross, 4), "d_bz_ip_vs_d_px_pkt_p": round(p_cross, 4),
            }
        for dname in KEEP_DIRS:
            sm = [r for r in sub if r["role"] == "mid" and r["dir"] == dname]
            sa = [r for r in sub if r["dir"] == dname]
            if sm:
                block["by_dir_mid"][dname] = {
                    "n": len(sm),
                    "d_px_pkt": round(float(np.mean([r["d_px_pkt"] for r in sm])), 4),
                    "d_bz_ip": round(float(np.mean([r["d_ip"] for r in sm])), 4),
                    "d_bz_J": round(float(np.mean([r["dJ"] for r in sm])), 4),
                }
            if sa:
                block["by_dir_all"][dname] = {
                    "n": len(sa),
                    "d_px_pkt": round(float(np.mean([r["d_px_pkt"] for r in sa])), 4),
                    "d_bz_ip": round(float(np.mean([r["d_ip"] for r in sa])), 4),
                }
        if label == "pooled":
            summary["pooled"] = block
        else:
            summary["by_target"][label] = block

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("build")
    p1.add_argument("--p2-jsons", nargs="+", required=True)
    p1.add_argument("--out-panel", required=True)
    p2 = sub.add_parser("analyze")
    p2.add_argument("--p2-jsons", nargs="+", required=True)
    p2.add_argument("--px-json", required=True)
    p2.add_argument("--out-json", required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        build_panel([Path(x) for x in args.p2_jsons], Path(args.out_panel))
    else:
        analyze([Path(x) for x in args.p2_jsons], Path(args.px_json), Path(args.out_json))


if __name__ == "__main__":
    main()
