"""Stage 10 (Phase 1 – CPU-Only on -q hpc): Build Deduplicated Protenix Base v1.0.0 Input Panel.

Collects ALL 8 PDB crystal references plus our key strict held-out Stage 4 winners across:
  - v3.3 Deep-30 Clean (patched grammar + monotonic PAINS/Brenk gate)
  - v3.2-Clean (monotonic PAINS/Brenk gate)
  - Stage 7 Deep-30 (ungated baseline for clean-gate ablation)
  - Stage 7B SA-Pareto (SA > 4.0)
  - v3.2 logprod & linear baselines across all 8 benchmark targets

Writes ONE single `protenix_inputs.json` so `protenix_readout.py` loads
`protenix_base_default_v1.0.0.pt` ONCE and evaluates all ~45-50 complexes continuously
on 1 GPU (>90% sustained GPU utilization, zero CPU docking).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rdkit import Chem, rdBase

rdBase.DisableLog("rdApp.*")

SCORING = Path("/work3/s224177/overnight_20261217/scoring")
FIX = SCORING / "fixtures"
WORK = Path("/work3/s224177/research_v3_20261218")
STAGE4 = WORK / "stage4_heldout"
STAGE10 = WORK / "stage10_protenix_base"

TARGETS = ["brd4", "2iok", "2p15", "2v3d", "3a2i", "3zme", "4zzn", "5l2m"]


def px_name(target: str, smi: str) -> str:
    h = hashlib.sha256(f"pxbase17:{target}:{smi}".encode()).hexdigest()[:16]
    return f"{target}_{h}"


def main():
    STAGE10.mkdir(exist_ok=True, parents=True)
    seqs = {}
    items = []
    seen_pairs = set()

    def add_item(group: str, label: str, target: str, start_id: str, smi: str, s4_row: dict | None = None):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return
        can = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
        key = (target, can)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        name = px_name(target, can)
        items.append({
            "px_name": name,
            "group": group,
            "label": label,
            "target": target,
            "start_id": start_id,
            "smi": can,
            "atoms": m.GetNumHeavyAtoms(),
            "boltz_ipsae_s42": (s4_row or {}).get("ipsae_s42"),
            "boltz_iptm_s42": (s4_row or {}).get("iptm_s42"),
            "boltz_aff_prob_s42": (s4_row or {}).get("aff_prob_s42"),
            "vina_2s_mean": (s4_row or {}).get("vina_2s_mean"),
            "cnn_score_2s": (s4_row or {}).get("cnn_score_2s"),
            "pains_brenk_ok": (s4_row or {}).get("pains_brenk_ok"),
            "geom_clash_pass": (s4_row or {}).get("geom_clash_pass"),
        })

    # 1. All 8 PDB crystal references
    for t in TARGETS:
        tdir = FIX / t
        seqs[t] = json.loads((tdir / "pocket.json").read_text())["protein_sequence"]
        ref_mol = Chem.SDMolSupplier(str(tdir / "reference.sdf"))[0]
        ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), isomericSmiles=True)
        add_item("crystal_ref", f"crystal_{t}", t, "crystal", ref_smi)

    # 2. Load ALL strict Stage 4 held-out results (prioritizing newest batches first!)
    batch_files = [
        STAGE4 / "stage4_batch7_manifest_results.json",
        WORK / "stage9b_v33_deep30" / "stage9b_batch4ZZN_heldout.json",
        STAGE4 / "stage4_batch6_manifest_results.json",
        STAGE4 / "stage4_batch4_manifest_results.json",
        STAGE4 / "stage4_batch3_manifest_results.json",
        STAGE4 / "stage4_batch2_manifest_results.json",
        STAGE4 / "stage4_batch1_manifest_results.json",
    ]
    all_s4 = []
    for bf in batch_files:
        if not bf.exists():
            continue
        rows = json.loads(bf.read_text())
        if isinstance(rows, dict):
            rows = rows.get("results", [])
        for r in rows:
            if not isinstance(r, dict):
                continue
            t = r.get("target")
            smi = r.get("smi") or r.get("smiles")
            if t not in TARGETS or not smi:
                continue
            all_s4.append(r)

    def classify(r: dict) -> str:
        m = str(r.get("method", "")).lower()
        lbl = str(r.get("label", "")).lower()
        if "v33_deep30" in m or "v33_deep30" in lbl:
            return "v33_deep30_clean"
        if "v32_clean" in m or "v32clean" in lbl:
            return "v32_clean_pains_gate"
        if "sa40" in m or "sa40" in lbl:
            return "stage7b_sa40"
        if "deep30" in m or "deep30" in lbl:
            return "stage7_deep30"
        if "logprod" in m or "logprod" in lbl:
            return "v32_logprod"
        if "v3.2" in m or "v32" in m:
            return "v32_linear"
        if "p2_pure" in m:
            return "p2_pure_graph"
        return "other"

    # Keep ALL v3.3 Clean, v3.2-Clean, Stage 7 Deep-30, Stage 7B SA4.0,
    # plus best v3.2 logprod per target across all 8 targets (for full 8-target coverage!)
    priority_groups = {"v33_deep30_clean", "v32_clean_pains_gate", "stage7_deep30", "stage7b_sa40"}
    by_target_v32 = {}
    for r in all_s4:
        g = classify(r)
        t = r["target"]
        smi = r.get("smi") or r.get("smiles")
        lbl = r.get("label", f"{g}_{t}")
        st = r.get("start_id", "")
        if g in priority_groups:
            add_item(g, lbl, t, st, smi, r)
        elif g in ("v32_logprod", "v32_linear"):
            cur = by_target_v32.get(t)
            score = float(r.get("ipsae_s42") or -1.0)
            if cur is None or score > cur[0]:
                by_target_v32[t] = (score, g, lbl, t, st, smi, r)

    for t in TARGETS:
        if t in by_target_v32:
            _, g, lbl, t, st, smi, r = by_target_v32[t]
            add_item(g, lbl, t, st, smi, r)

    # Sort by sequence length ascending so shorter proteins finish first and memory stays steady
    items.sort(key=lambda x: (len(seqs[x["target"]]), x["target"], x["group"], x["label"]))

    px_inputs = []
    for it in items:
        px_inputs.append({
            "name": it["px_name"],
            "sequences": [
                {"proteinChain": {"sequence": seqs[it["target"]], "count": 1}},
                {"ligand": {"ligand": it["smi"], "count": 1}},
            ],
        })

    (STAGE10 / "protenix_inputs.json").write_text(json.dumps(px_inputs, indent=2))
    (STAGE10 / "stage10_manifest.json").write_text(json.dumps(items, indent=2))

    from collections import Counter
    g_cnt = Counter(it["group"] for it in items)
    t_cnt = Counter(it["target"] for it in items)
    print(f"[STAGE 10 PREP] Built {len(items)} unique complexes -> {STAGE10 / 'protenix_inputs.json'}")
    print(f"  By group:  {dict(g_cnt)}")
    print(f"  By target: {dict(t_cnt)}")


if __name__ == "__main__":
    main()
