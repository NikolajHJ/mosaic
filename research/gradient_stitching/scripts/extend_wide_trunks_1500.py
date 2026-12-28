#!/usr/bin/env python3
"""Extend a 1,000-random wide_trunks_<target>_pocket_ml3_msa.pt file to 1,500 random anchors.

Preserves all existing rows (indices 0..N_old-1) and the exact first 1,000 `rand_10k_union_pos`
entries bit-for-bit so already-folded anchor chunks 00..39 remain 100% compatible, then appends
500 additional disjoint random molecules from the canonical 50k COATI bank (matching the exact
`wide_trunks_36en_pocket_ml3_msa_10k.pt` random ordering when available).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

APTS_ROOT = Path(os.environ.get("APTS_ROOT", "/work3/s224177/stitching_mol_20261219/v2"))
sys.path.insert(0, str(APTS_ROOT / "scripts"))

from grad_stitch_m2_lab import M2BoltzEngine, resolve_bank_path
from v2_extract_wide_anchor_trunks import load_target_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--src-pt", required=True)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--target-rand", type=int, default=1500)
    ap.add_argument("--ref-10k-pt", default=str(APTS_ROOT / "data" / "wide_trunks" / "wide_trunks_36en_pocket_ml3_msa_10k.pt"))
    ap.add_argument("--ref-json", default=None, help="Optional JSON with {bank_indices, smiles} canonical random order")
    ap.add_argument("--batch-size", type=int, default=50)
    args = ap.parse_args()

    out_path = Path(args.out_pt)
    if out_path.exists():
        d_ex = torch.load(out_path, map_location="cpu", weights_only=False)
        ok_ex = d_ex["ok_mask"].numpy()
        n_r_ex = sum(1 for i in d_ex.get("rand_10k_union_pos", []) if ok_ex[i])
        if n_r_ex >= args.target_rand:
            print(f"[EXTEND {args.target}] {out_path} already has {n_r_ex} rand_ok >= {args.target_rand}. Skipping.", flush=True)
            return

    t0 = time.time()
    d = torch.load(args.src_pt, map_location="cpu", weights_only=False)
    ok_old = d["ok_mask"].numpy()
    rand_ok_old = [int(i) for i in d["rand_10k_union_pos"] if ok_old[i]]
    need = int(args.target_rand) - len(rand_ok_old)
    print(f"[EXTEND {args.target}] Loaded {args.src_pt}: tot={len(d['smiles'])}, rand_ok={len(rand_ok_old)}, need={need}", flush=True)
    if need <= 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(d, out_path)
        return

    used_bidx = set(int(bi) for bi in d["bank_indices"])
    used_smis = set(str(s) for s in d["smiles"])

    # Prefer the exact canonical random ordering from ref JSON or wide_trunks_36en_pocket_ml3_msa_10k.pt
    cand_pairs: list[tuple[int, str]] = []
    if args.ref_json and Path(args.ref_json).exists():
        import json
        rj = json.loads(Path(args.ref_json).read_text())
        for bi, smi in zip(rj["bank_indices"], rj["smiles"]):
            bi_i, smi_s = int(bi), str(smi)
            if bi_i not in used_bidx and smi_s not in used_smis:
                cand_pairs.append((bi_i, smi_s))
    else:
        bank = torch.load(resolve_bank_path(), map_location="cpu", weights_only=False)
        ref_p = Path(args.ref_10k_pt)
        if ref_p.exists():
            ref = torch.load(ref_p, map_location="cpu", weights_only=False)
            for pi in ref["rand_10k_union_pos"]:
                bi = int(ref["bank_indices"][pi])
                if bi not in used_bidx:
                    cand_pairs.append((bi, str(bank["smiles"][bi])))
            del ref
        else:
            import numpy as np
            rng = np.random.default_rng(12345)
            order = rng.permutation(len(bank["smiles"])).tolist()
            for bi in order:
                bi_i = int(bi)
                if bi_i not in used_bidx:
                    cand_pairs.append((bi_i, str(bank["smiles"][bi_i])))

    # Pick need + 25 buffer in case a couple fail conformer generation
    pick_pairs = cand_pairs[: need + 25]
    pick_bidx = [p[0] for p in pick_pairs]
    pick_smis = [p[1] for p in pick_pairs]

    seq, ppos = load_target_meta(args.target)
    msa_path = str(APTS_ROOT / "msas" / f"{args.target}.a3m")
    trunk_mode = str(d.get("trunk_mode", "pocket"))
    engine = M2BoltzEngine(seq=seq, ppos=ppos, msa_path=msa_path, trunk_mode=trunk_mode)

    # Parity check against existing row 500 (first random anchor)
    check_pos = rand_ok_old[0]
    check_smi = str(d["smiles"][check_pos])
    engine.extract_trunks_batch([check_smi], layers=[21, 42, 63])
    live_z63 = engine.trunk_cache[check_smi]["layers"][63]["z_pl"].float().reshape(-1)
    stored_z63 = d["layers"][63]["z_pl"][check_pos].float().reshape(-1)
    p_cos = float(F.cosine_similarity(live_z63.unsqueeze(0), stored_z63.unsqueeze(0)).item())
    print(f"[EXTEND {args.target}] Parity check (mode={trunk_mode}): L63 z_pl_cos={p_cos:.5f}", flush=True)
    assert p_cos > 0.98, f"Trunk parity failed: {p_cos:.4f}"

    # Extract in chunks of batch_size until we have `need` valid molecules
    added_bidx, added_smis = [], []
    bs = int(args.batch_size)
    for start in range(0, len(pick_smis), bs):
        if len(added_smis) >= need:
            break
        batch_s = pick_smis[start : start + bs]
        batch_b = pick_bidx[start : start + bs]
        t_b = time.time()
        engine.extract_trunks_batch(batch_s, layers=[21, 42, 63])
        for bi, smi in zip(batch_b, batch_s):
            if smi in engine.trunk_cache and len(added_smis) < need:
                added_bidx.append(bi)
                added_smis.append(smi)
        print(f"[EXTEND {args.target}] extracted {len(added_smis)}/{need} ({time.time()-t_b:.1f}s batch)", flush=True)

    assert len(added_smis) >= need, f"Only extracted {len(added_smis)}/{need}"

    # Assemble extended tensors matching exact schema and dtypes (float16 trunks, float32 c_mean)
    n_old = len(d["smiles"])
    n_add = len(added_smis)
    new_pos = list(range(n_old, n_old + n_add))

    def _stack_layer(li: int, key: str) -> torch.Tensor:
        return torch.stack([engine.trunk_cache[s]["layers"][li][key].half().reshape(-1).cpu() for s in added_smis], dim=0)

    out = dict(d)
    out["smiles"] = list(d["smiles"]) + added_smis
    out["bank_indices"] = list(d["bank_indices"]) + added_bidx
    out["rand_10k_union_pos"] = list(d["rand_10k_union_pos"]) + new_pos
    out["ok_mask"] = torch.cat([d["ok_mask"].bool(), torch.ones(n_add, dtype=torch.bool)], dim=0)
    out["c_mean"] = torch.cat(
        [d["c_mean"].float(), torch.tensor([float(engine.trunk_cache[s]["c_mean"]) for s in added_smis], dtype=torch.float32)],
        dim=0,
    )
    out_layers = {}
    for li in (21, 42, 63):
        out_layers[li] = {
            k: torch.cat([d["layers"][li][k].half(), _stack_layer(li, k)], dim=0)
            for k in ("z_pl", "s_pkt", "s_lig")
        }
    out["layers"] = out_layers
    for k in ("z_pl", "s_pkt", "s_lig"):
        out[k] = out_layers[63][k]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".pt.tmp")
    torch.save(out, tmp_p)
    os.replace(tmp_p, out_path)
    print(f"[EXTEND {args.target}] SAVED {out_path} (tot={len(out['smiles'])}, rand_ok={len(rand_ok_old)+n_add}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
