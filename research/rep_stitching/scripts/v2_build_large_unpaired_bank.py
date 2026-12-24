#!/usr/bin/env python3
"""Expand coati_unpaired_50k.pt -> coati_unpaired_250k.pt (bit-for-bit prefix compatible!).

Preserves indices 0..49,999 IDENTICALLY from coati_unpaired_50k.pt so every existing
wide_trunks_*.pt (`bank_indices`, `rand_10k_idx`, `val_500_idx`) remains 100% valid with
zero trunk re-extraction, then appends up to `target_n - 50000` additional disjoint, clean,
drug-like SMILES (from ZINC250k / MOSES / ChEMBL CSVs) encoded with frozen COATI 142M.

Recomputes exact unpaired `mu_coati` and `Sigma_coati` over all `N` molecules (250k+) and
also preserves `mu_coati_50k` / `Sigma_coati_50k` for matched ablations.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
import types
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED
from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

COATI_DIR = Path(os.environ.get("APTS_COATI_DIR", "/opt/rep_stitching_20261220/coati_assets"))
FIXTURE_ROOT = Path(os.environ.get("APTS_FIXTURES", "/opt/rep_stitching_20261220/fixtures"))

DEFAULT_URLS = [
    ("zinc250k.csv", "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"),
    ("moses_v1.csv", "https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv"),
]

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


def _read_smiles_file(path: Path, max_raw: int) -> list[str]:
    op = gzip.open if path.suffix == ".gz" else open
    smis = []
    with op(path, "rt", errors="ignore") as fh:
        first = fh.readline().strip()
        if not first:
            return []
        cols = [c.strip().strip('"').lower() for c in first.split(",")]
        smi_col = None
        for idx, c in enumerate(cols):
            if c in ("smiles", "smi", "canonical_smiles"):
                smi_col = idx
                break
        if smi_col is None:
            # Treat as headerless 1-col or whitespace-delimited SMILES
            tok0 = first.split(",")[0].split()[0].strip().strip('"')
            if tok0:
                smis.append(tok0)
            for line in fh:
                tok = line.strip().split(",")[0].split()[0].strip().strip('"')
                if tok:
                    smis.append(tok)
                    if len(smis) >= max_raw:
                        break
        else:
            rdr = csv.reader(fh)
            for row in rdr:
                if len(row) > smi_col:
                    tok = row[smi_col].strip()
                    if tok:
                        smis.append(tok)
                        if len(smis) >= max_raw:
                            break
    return smis


@torch.no_grad()
def encode_coati_batch(smis: list[str], device: torch.device, batch_size: int = 512) -> tuple[torch.Tensor, list[int]]:
    sys.path.insert(0, str(COATI_DIR / "COATI"))
    s3_mod = types.ModuleType("coati.common.s3")
    s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
    sys.modules["coati.common.s3"] = s3_mod
    from coati.generative.coati_purifications import embed_smiles_batch
    from coati.models.io.coati import load_e3gnn_smiles_clip_e2e

    enc, tok = load_e3gnn_smiles_clip_e2e(str(COATI_DIR / "grande_closed.pkl"), device=str(device))
    enc.eval()
    zs, ok_idx = [], []
    t0 = time.time()
    for i in range(0, len(smis), batch_size):
        chunk = smis[i : i + batch_size]
        try:
            z = embed_smiles_batch(chunk, enc, tok).detach().float().cpu()
            if z.shape[0] == len(chunk) and torch.isfinite(z).all():
                zs.append(z)
                ok_idx.extend(range(i, i + len(chunk)))
                if (i // batch_size) % 40 == 0:
                    print(f"  [COATI] encoded {len(ok_idx)}/{len(smis)} in {time.time()-t0:.1f}s", flush=True)
                continue
        except Exception:
            pass
        for j, s in enumerate(chunk):
            try:
                zj = embed_smiles_batch([s], enc, tok).detach().float().cpu()
                if zj.shape[0] == 1 and torch.isfinite(zj).all():
                    zs.append(zj)
                    ok_idx.append(i + j)
            except Exception:
                pass
    return torch.cat(zs, dim=0), ok_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bank-pt", required=True, help="Existing coati_unpaired_50k.pt (preserved as exact prefix!)")
    ap.add_argument("--out-pt", required=True, help="Output expanded bank .pt (e.g. coati_unpaired_250k.pt)")
    ap.add_argument("--cache-dir", default="/tmp/unpaired_smiles_sources")
    ap.add_argument("--sources", nargs="*", default=[], help="Optional local CSV/SMI paths (downloads ZINC250k + MOSES if omitted)")
    ap.add_argument("--target-n", type=int, default=250000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.time()
    base = torch.load(Path(args.base_bank_pt), map_location="cpu", weights_only=False)
    base_smis = list(base["smiles"])
    n_base = len(base_smis)
    need = int(args.target_n) - n_base
    assert need > 0, f"target_n={args.target_n} <= base n={n_base}"
    print(f"[BUILD-LARGE-BANK] base={n_base} -> target={args.target_n} (need +{need})", flush=True)

    excl = set(base_smis)
    for p in FIXTURE_ROOT.rglob("pocket.json"):
        try:
            d = json.loads(p.read_text())
            for k in ("crystal_smiles", "ligand_smiles", "smiles"):
                if d.get(k):
                    m = Chem.MolFromSmiles(d[k])
                    if m is not None:
                        excl.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        except Exception:
            pass

    src_paths = [Path(s) for s in args.sources]
    if not src_paths:
        cdir = Path(args.cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        for fn, url in DEFAULT_URLS:
            dst = cdir / fn
            if not dst.exists() or dst.stat().st_size < 100000:
                print(f"[DOWNLOAD] {url} -> {dst}", flush=True)
                urllib.request.urlretrieve(url, dst)
            src_paths.append(dst)

    raw_pool = []
    for sp in src_paths:
        rs = _read_smiles_file(sp, max_raw=900000)
        print(f"  [SRC] {sp.name}: read {len(rs)} raw SMILES", flush=True)
        raw_pool.extend(rs)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(raw_pool))
    # Filter in chunks until we have need + 5000 clean unique molecules
    extra_rows = []
    seen = set(excl)
    chunk_sz = 40000
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for i0 in range(0, len(order), chunk_sz):
            if len(extra_rows) >= need + 3000:
                break
            batch = [raw_pool[int(j)] for j in order[i0 : i0 + chunk_sz]]
            sub_chunks = [batch[k : k + 2500] for k in range(0, len(batch), 2500)]
            for res in ex.map(_filter_chunk, sub_chunks):
                for row in res:
                    if row[0] not in seen:
                        seen.add(row[0])
                        extra_rows.append(row)
                        if len(extra_rows) >= need + 3000:
                            break
            print(f"  [FILTER] processed {min(i0+chunk_sz, len(order))}/{len(order)} -> {len(extra_rows)}/{need} clean unique extras ({time.time()-t0:.1f}s)", flush=True)

    extra_rows = extra_rows[: need + 2000]
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[ENCODE] Encoding {len(extra_rows)} extra molecules with COATI on {dev}...", flush=True)
    Z_ext, ok_idx = encode_coati_batch([r[0] for r in extra_rows], device=dev, batch_size=512)
    keep = ok_idx[:need]
    Z_ext = Z_ext[: len(keep)].half()
    ext_rows_ok = [extra_rows[i] for i in keep]

    Z_all = torch.cat([base["Z_50k"].half(), Z_ext], dim=0)
    smis_all = base_smis + [r[0] for r in ext_rows_ok]
    mw_all = torch.cat([base["mw"].float(), torch.tensor([r[1] for r in ext_rows_ok], dtype=torch.float32)], dim=0)
    qed_all = torch.cat([base["qed"].float(), torch.tensor([r[2] for r in ext_rows_ok], dtype=torch.float32)], dim=0)
    sa_all = torch.cat([base["sa"].float(), torch.tensor([r[3] for r in ext_rows_ok], dtype=torch.float32)], dim=0)
    strict_all = torch.cat([base["strict_clean"].bool(), torch.tensor([r[4] for r in ext_rows_ok], dtype=torch.bool)], dim=0)

    # Exact population mean & covariance over all N molecules in float64
    Zf = Z_all.double()
    mu = Zf.mean(0)
    Zc = Zf - mu[None, :]
    Sigma = (Zc.T @ Zc) / float(len(Zf) - 1)
    Sigma = 0.5 * (Sigma + Sigma.T)
    norms = Zf.norm(dim=1)
    norm_stats = {
        "p05": float(torch.quantile(norms, 0.05).item()),
        "p50": float(torch.quantile(norms, 0.50).item()),
        "p95": float(torch.quantile(norms, 0.95).item()),
        "mean": float(norms.mean().item()),
        "z_std": float(Zc.std().item()),
    }

    out = dict(base)
    out["smiles"] = smis_all
    out["Z_50k"] = Z_all  # keep canonical key name for zero-friction drop-in with all scripts!
    out["mw"] = mw_all
    out["qed"] = qed_all
    out["sa"] = sa_all
    out["strict_clean"] = strict_all
    out["mu_coati"] = mu
    out["Sigma_coati"] = Sigma
    out["norm_stats"] = norm_stats
    out["mu_coati_50k"] = base["mu_coati"]
    out["Sigma_coati_50k"] = base["Sigma_coati"]
    out["n_total"] = len(smis_all)

    out_p = Path(args.out_pt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(out, tmp_p)
    tmp_p.rename(out_p)
    print(f"[DONE] Saved {out_p} | N={len(smis_all)} (strict_clean={int(strict_all.sum())}) | norm_mean={norm_stats['mean']:.3f} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
