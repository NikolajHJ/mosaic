#!/usr/bin/env python3
"""Build the 50,000-molecule unpaired COATI bank and lightweight anchor-selection pools.

Outputs:
  1. <out_dir>/coati_unpaired_50k.pt:
       - smiles: list[str] (50,000 clean drug-like ZINC-250k canonical SMILES, disjoint from crystals & pilot1)
       - Z_50k: float16 [50000, 256] frozen COATI 142M embeddings
       - mw, qed, sa: float32 [50000]
       - strict_clean: bool [50000] (exact Iter-2C/5/9 medchem filter flag for grel retrieval)
       - mu_coati: float64 [256]
       - Sigma_coati: float64 [256, 256] (unpaired COATI covariance estimated from 50,000 molecules!)
       - norm_stats: dict (p05, p50, p95, mean, z_std)
       - rand_10k_idx: int64 [10000] (nested uniform random: first 256, 1000, 3000, 10000)
       - abscos_1k_idx: int64 [1000] (nested angular pruning 1-|cos| in whitened COATI space from 50k)
       - kmeans_256_idx: int64 [256] (medoids of 256 k-means clusters in whitened COATI space)
       - val_500_idx: int64 [500] (disjoint held-out diagnostic molecules)
       - union_anchor_idx: int64 [~11400] (deduplicated union of all anchor + val indices to extract trunks for)
  2. <out_dir>/anchor_union_smiles.json:
       Lightweight JSON with the union SMILES list and index maps for zero-torch CPU preprocessing & sharded GPU extraction.
"""
import argparse
import csv
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

COATI_DIR = Path(os.environ.get("APTS_COATI_DIR", "/work3/s224177/stitching_mol_20261219/v2/coati_assets"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/work3/s224177/stitching_mol_20261219/v2/fixtures"))

HYPERVALENT_S = None
STRAINED_SMARTS = None
PCAT = None
BCAT = None


def _init_worker():
    global HYPERVALENT_S, STRAINED_SMARTS, PCAT, BCAT
    RDLogger.DisableLog("rdApp.*")
    HYPERVALENT_S = Chem.MolFromSmarts("[#16;X3,X4;H1,H2]")
    STRAINED_SMARTS = [
        Chem.MolFromSmarts(s)
        for s in [
            "[*;r3,r4]=[*;r3,r4]",
            "[*;R2;r3,r4]",
            "C12CCC1C2",
            "[#6]=[#6]=[#6]",
            "[N]=[N]=[N]",
            "[O]-[O]",
            "[S]-[S]",
            "[#6;r3,r4]#[#6]",
            "[*;r8,r9,r10,r11,r12]",
        ]
    ]
    p1 = FilterCatalog.FilterCatalogParams()
    p1.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    p2 = FilterCatalog.FilterCatalogParams()
    p2.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    PCAT = FilterCatalog.FilterCatalog(p1)
    BCAT = FilterCatalog.FilterCatalog(p2)


def _filter_chunk(raw_smis: list[str]):
    out = []
    for s in raw_smis:
        s = s.strip()
        if not s or "." in s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mw = float(Descriptors.MolWt(m))
        if not (240.0 <= mw <= 500.0):
            continue
        ha = m.GetNumHeavyAtoms()
        if ha < 16 or ha > 38 or not any(a.GetIsAromatic() for a in m.GetAtoms()):
            continue
        if PCAT.HasMatch(m) or BCAT.HasMatch(m):
            continue
        if HYPERVALENT_S is not None and m.HasSubstructMatch(HYPERVALENT_S):
            continue
        bad = False
        for pat in STRAINED_SMARTS:
            if pat is not None and m.HasSubstructMatch(pat):
                bad = True
                break
        if bad:
            continue
        sa = float(sascorer.calculateScore(m))
        qed = float(QED.qed(m))
        if sa > 4.00 or qed < 0.40:
            continue
        can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        strict = (310.0 <= mw <= 490.0) and (20 <= ha <= 38) and (sa <= 3.70) and (qed >= 0.42)
        out.append((can, mw, qed, sa, strict))
    return out


def collect_exclusions(fixture_root: Path, extra_json_paths: list[str]) -> set[str]:
    excl = set()
    for p in fixture_root.rglob("pocket.json"):
        try:
            d = json.loads(p.read_text())
            for k in ("crystal_smiles", "ligand_smiles", "smiles"):
                if d.get(k):
                    m = Chem.MolFromSmiles(d[k])
                    if m is not None:
                        excl.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        except Exception:
            pass
    for p in fixture_root.rglob("pilot1_molecules.json"):
        try:
            rows = json.loads(p.read_text())
            for r in rows:
                s = r.get("smiles") if isinstance(r, dict) else r
                if s:
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        excl.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        except Exception:
            pass
    for jp in extra_json_paths:
        p = Path(jp)
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text())
            items = obj if isinstance(obj, list) else obj.values()
            for r in items:
                s = r.get("smiles") if isinstance(r, dict) else (r if isinstance(r, str) else None)
                if s:
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        excl.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        except Exception:
            pass
    return excl


@torch.no_grad()
def encode_coati_50k(smis: list[str], device: torch.device, batch_size: int = 256) -> tuple[torch.Tensor, list[int]]:
    sys.path.insert(0, str(COATI_DIR / "COATI"))
    s3_mod = types.ModuleType("coati.common.s3")
    s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
    sys.modules["coati.common.s3"] = s3_mod
    from coati.generative.coati_purifications import embed_smiles_batch
    from coati.models.io.coati import load_e3gnn_smiles_clip_e2e

    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device=str(device))
    enc.eval()
    zs = []
    ok_idx = []
    for i in range(0, len(smis), batch_size):
        chunk = smis[i : i + batch_size]
        try:
            z = embed_smiles_batch(chunk, enc, tok).detach().float().cpu()
            if z.shape[0] == len(chunk) and torch.isfinite(z).all():
                zs.append(z)
                ok_idx.extend(range(i, i + len(chunk)))
                continue
        except Exception:
            pass
        # Fallback item-by-item for rare bad tokenizer strings
        for j, s in enumerate(chunk):
            try:
                zj = embed_smiles_batch([s], enc, tok).detach().float().cpu()
                if zj.shape[0] == 1 and torch.isfinite(zj).all():
                    zs.append(zj)
                    ok_idx.append(i + j)
            except Exception:
                pass
    return torch.cat(zs, dim=0), ok_idx


@torch.no_grad()
def fps_abscos_whitened(Xw: torch.Tensor, m: int, start: int = 0) -> np.ndarray:
    """Farthest point sampling with distance 1 - |cos| (exact irp_keyswap anchor_study.py fps_abscos)."""
    Xn = F.normalize(Xw.float(), dim=1)
    idx = [int(start)]
    smax = (Xn @ Xn[start]).abs()
    smax[start] = 2.0
    for _ in range(m - 1):
        j = int(smax.argmin().item())
        idx.append(j)
        smax = torch.maximum(smax, (Xn @ Xn[j]).abs())
        smax[j] = 2.0
    return np.array(idx, dtype=np.int64)


@torch.no_grad()
def kmeans_medoids_whitened(Xw: torch.Tensor, k: int, iters: int = 20, seed: int = 20261222) -> np.ndarray:
    """Lloyd's k-means in whitened COATI space -> nearest real point to each center (medoids)."""
    X = Xw.float()
    n = X.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    cen = X[torch.randperm(n, generator=g)[:k].to(X.device)].clone()
    x2 = (X * X).sum(1)
    asg = None
    d_min = None
    for it in range(iters + 1):
        c2 = (cen * cen).sum(1)
        d_min = torch.full((n,), float("inf"), device=X.device)
        asg = torch.zeros(n, dtype=torch.long, device=X.device)
        for i in range(0, n, 4096):
            D = x2[i : i + 4096, None] + c2[None, :] - 2.0 * (X[i : i + 4096] @ cen.T)
            dv, da = D.min(1)
            d_min[i : i + 4096] = dv
            asg[i : i + 4096] = da
        cnt = torch.bincount(asg, minlength=k)
        if it == iters and bool((cnt > 0).all()):
            break
        new_c = torch.zeros_like(cen).index_add_(0, asg, X)
        nz = cnt > 0
        cen[nz] = new_c[nz] / cnt[nz, None].to(new_c.dtype)
        if not bool(nz.all()):
            cen[~nz] = X[d_min.topk(int((~nz).sum().item())).indices]
    # Pick medoid = nearest real molecule to each center
    medoids = []
    for c in range(k):
        mask = torch.nonzero(asg == c).squeeze(1)
        if len(mask) == 0:
            continue
        best_local = mask[d_min[mask].argmin()]
        medoids.append(int(best_local.item()))
    return np.array(medoids, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zinc-csv", default="/work3/s224177/stitching_mol_20261219/data/zinc250k.csv")
    ap.add_argument("--n-bank", type=int, default=50000)
    ap.add_argument("--n-rand", type=int, default=10000)
    ap.add_argument("--n-abscos", type=int, default=1000)
    ap.add_argument("--n-kmeans", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="/work3/s224177/stitching_mol_20261219/v2/data/coati_bank_50k")
    ap.add_argument("--extra-exclude", nargs="*", default=[
        "/work3/s224177/stitching_mol_20261219/data/reference_ligands.json",
    ])
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    excl = collect_exclusions(FIXTURE_ROOT, args.extra_exclude)
    print(f"[1/4] Collected {len(excl)} excluded crystal/pilot1 SMILES ({time.time()-t0:.1f}s)", flush=True)

    raw_smis = []
    with open(args.zinc_csv, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if row:
                raw_smis.append(row[0].strip())
    print(f"      Loaded {len(raw_smis)} raw SMILES from {args.zinc_csv} ({time.time()-t0:.1f}s)", flush=True)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(raw_smis))
    raw_shuffled = [raw_smis[i] for i in perm]

    # Filter cleanly in parallel; stop early once we have n_bank + 2000 buffer
    target_need = args.n_bank + 2500
    chunk_sz = 4000
    seen = set(excl)
    kept = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        chunks = [raw_shuffled[i : i + chunk_sz] for i in range(0, len(raw_shuffled), chunk_sz)]
        for res in ex.map(_filter_chunk, chunks):
            for can, mw, qed, sa, strict in res:
                if can in seen:
                    continue
                seen.add(can)
                kept.append((can, mw, qed, sa, strict))
            if len(kept) >= target_need:
                break
    print(
        f"[2/4] Filtered {len(kept)} clean PAINS/Brenk/strain-free drug-like molecules "
        f"(strict_clean={sum(x[4] for x in kept)}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    assert len(kept) >= args.n_bank, f"Only {len(kept)} clean molecules found (< {args.n_bank})"

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cand_smis = [x[0] for x in kept[:target_need]]
    Z_all, ok_idx = encode_coati_50k(cand_smis, dev, batch_size=256)
    assert len(ok_idx) >= args.n_bank, f"Only {len(ok_idx)} encoded by COATI (< {args.n_bank})"
    keep_n = args.n_bank
    sel_ok = ok_idx[:keep_n]
    Z_50k = Z_all[:keep_n]
    smis_50k = [kept[i][0] for i in sel_ok]
    mw_50k = np.array([kept[i][1] for i in sel_ok], dtype=np.float32)
    qed_50k = np.array([kept[i][2] for i in sel_ok], dtype=np.float32)
    sa_50k = np.array([kept[i][3] for i in sel_ok], dtype=np.float32)
    strict_50k = np.array([kept[i][4] for i in sel_ok], dtype=bool)
    print(f"[3/4] Encoded {len(smis_50k)} molecules with COATI 142M in {time.time()-t0:.1f}s | Z shape={tuple(Z_50k.shape)}", flush=True)

    # Exact unpaired COATI statistics in float64
    Zd = Z_50k.double()
    mu_coati = Zd.mean(0)
    Zc = Zd - mu_coati
    Sigma_coati = (Zc.T @ Zc) / (len(Zd) - 1)
    Sigma_coati = 0.5 * (Sigma_coati + Sigma_coati.T)
    ev, V = torch.linalg.eigh(Sigma_coati)
    ev = ev.clamp_min(1e-10)
    pr_coati = float((ev.sum() ** 2 / (ev ** 2).sum()).item())
    # Exact whitener with theory shrinkage d / (d + N_50k) ~ 0.005
    d_z = Zd.shape[1]
    g_z = d_z / (d_z + len(Zd))
    ev_s = (1.0 - g_z) * ev + g_z * ev.mean()
    W_coati = (V * ev_s.rsqrt()[None, :]) @ V.T
    Zw = (Zc @ W_coati).float().to(dev)

    norms = Z_50k.norm(dim=1)
    norm_stats = {
        "p05": float(torch.quantile(norms, 0.05).item()),
        "p50": float(torch.quantile(norms, 0.50).item()),
        "p95": float(torch.quantile(norms, 0.95).item()),
        "mean": float(norms.mean().item()),
        "z_std": float(Z_50k.std().item()),
        "pr_coati_50k": round(pr_coati, 2),
        "gamma_coati_50k": round(g_z, 6),
    }

    # Anchor selection pools (all indexed into the 50,000 bank!)
    # Reserve the LAST n_val molecules as strictly disjoint held-out diagnostic validation set
    n_train_pool = keep_n - args.n_val
    val_500_idx = np.arange(n_train_pool, keep_n, dtype=np.int64)
    # 1) Uniform random nested ladder (256 -> 1000 -> 3000 -> 10000)
    rand_10k_idx = np.arange(0, args.n_rand, dtype=np.int64)
    # 2) Angular pruning 1 - |cos| in whitened COATI space over the 49,500 train pool
    abscos_1k_idx = fps_abscos_whitened(Zw[:n_train_pool], args.n_abscos, start=0)
    # 3) K-means medoids (k=256) in whitened COATI space over the 49,500 train pool
    kmeans_256_idx = kmeans_medoids_whitened(Zw[:n_train_pool], args.n_kmeans, iters=20, seed=args.seed)

    # Deduplicated ordered union (preserving rand_10k first so chunks 0..19 are pure rand_10k!)
    seen_u = set()
    union_list = []
    for arr in (rand_10k_idx, val_500_idx, abscos_1k_idx, kmeans_256_idx):
        for idx in arr.tolist():
            if idx not in seen_u:
                seen_u.add(idx)
                union_list.append(idx)
    union_anchor_idx = np.array(union_list, dtype=np.int64)
    idx_to_union_pos = {int(idx): pos for pos, idx in enumerate(union_list)}

    print(
        f"[4/4] Selected anchor pools ({time.time()-t0:.1f}s): "
        f"rand={len(rand_10k_idx)}, val={len(val_500_idx)}, abscos={len(abscos_1k_idx)}, "
        f"kmeans={len(kmeans_256_idx)} -> union={len(union_anchor_idx)} unique mols | "
        f"COATI 50k PR={pr_coati:.1f}, norm_p50={norm_stats['p50']:.2f}",
        flush=True,
    )

    bank_path = out_dir / "coati_unpaired_50k.pt"
    torch.save(
        {
            "smiles": smis_50k,
            "Z_50k": Z_50k.half(),
            "mw": torch.from_numpy(mw_50k),
            "qed": torch.from_numpy(qed_50k),
            "sa": torch.from_numpy(sa_50k),
            "strict_clean": torch.from_numpy(strict_50k),
            "mu_coati": mu_coati,
            "Sigma_coati": Sigma_coati,
            "W_coati": W_coati,
            "norm_stats": norm_stats,
            "rand_10k_idx": torch.from_numpy(rand_10k_idx),
            "abscos_1k_idx": torch.from_numpy(abscos_1k_idx),
            "kmeans_256_idx": torch.from_numpy(kmeans_256_idx),
            "val_500_idx": torch.from_numpy(val_500_idx),
            "union_anchor_idx": torch.from_numpy(union_anchor_idx),
        },
        bank_path,
    )

    union_meta = {
        "n_bank": keep_n,
        "n_union": len(union_list),
        "norm_stats": norm_stats,
        "smiles": [smis_50k[i] for i in union_list],
        "bank_indices": union_list,
        "rand_10k_union_pos": [idx_to_union_pos[int(i)] for i in rand_10k_idx],
        "val_500_union_pos": [idx_to_union_pos[int(i)] for i in val_500_idx],
        "abscos_1k_union_pos": [idx_to_union_pos[int(i)] for i in abscos_1k_idx],
        "kmeans_256_union_pos": [idx_to_union_pos[int(i)] for i in kmeans_256_idx],
    }
    (out_dir / "anchor_union_smiles.json").write_text(json.dumps(union_meta))
    print(f"SAVED {bank_path} ({bank_path.stat().st_size / 1e6:.1f} MB) + anchor_union_smiles.json", flush=True)


if __name__ == "__main__":
    main()
