"""Stitching v2 — Iteration 2A: Pocket-Conditioned & Multi-Recycle Boltz-2 Trunk Signal Ablation.

Directly tests whether upgrading Boltz-2 Pairformer trunk extraction from the old stitching agent's
`blind, recycling_steps=0` to `pocket-conditioned (constraints: - pocket:, force: false)` and
`recycling_steps in {0, 1, 3}` increases the predictive signal (`LOO R^2` + Spearman rho) of
`z_pocket_lig` vs `s_lig` for REAL held-out BLIND full-diffusion `ipSAE`, `AffProb`, and `-AffVal`
on `4ZZN` (338-aa kinase) and `2P15` (242-aa nuclear receptor), plus `5L2M` (493-aa large pocket).
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from scipy.stats import spearmanr

Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

sys.path.insert(0, "/workspace/rep_stitching/scripts")
from runpod_extract_boltz2_trunk import get_fixture_dir, load_boltz2_trunk
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.main import check_inputs, process_inputs


def rbf_loo_r2(X: torch.Tensor, y: torch.Tensor) -> float:
    Xn = F.normalize(X.double(), dim=1)
    yd = y.double()
    yc = yd - yd.mean()
    denom = float((yc * yc).sum().item())
    if denom < 1e-12:
        return 0.0
    d2 = torch.cdist(Xn, Xn, p=2.0).pow(2)
    med = float(torch.median(d2[d2 > 0]).item()) if (d2 > 0).any() else 1.0
    med = max(med, 1e-6)
    best_r2 = -1e9
    for ls in (0.3, 0.7, 1.2, 2.0, 4.0):
        K = torch.exp(-d2 / (2.0 * (ls ** 2) * med))
        evals, evecs = torch.linalg.eigh(K)
        evals = torch.clamp(evals, min=0.0)
        Ety = evecs.T @ yc
        for reg in (1e-3, 1e-2, 5e-2, 0.2, 0.8):
            inv = 1.0 / (evals + reg)
            alpha = evecs @ (inv * Ety)
            kinv_d = (evecs * evecs) @ inv
            err = alpha / torch.clamp(kinv_d, min=1e-6)
            r2 = 1.0 - float((err * err).sum().item()) / denom
            if r2 > best_r2:
                best_r2 = r2
    return round(best_r2, 4)


def run_mode(model, boltz_cache, seq, ppos, smis, mode: str, recs: list[int], device):
    p_idx = torch.tensor([p - 1 for p in ppos], dtype=torch.long, device=device)
    cstr = ", ".join(f"[A, {p}]" for p in ppos)
    cb = torch.linspace(model.min_dist, model.max_dist, model.num_bins, device=device) < 8.0
    n = len(smis)

    work = Path(tempfile.mkdtemp(prefix=f"pkt_abl_{mode}_", dir="/tmp"))
    yd = work / "y"; yd.mkdir()
    od = work / "o"; od.mkdir()
    id_to_i = {}
    for i, s in enumerate(smis):
        rid = f"m_{i:04d}"
        id_to_i[rid] = i
        y = (
            "version: 1\nsequences:\n"
            f"  - protein:\n      id: A\n      sequence: {seq}\n      msa: empty\n"
            f"  - ligand:\n      id: B\n      smiles: '{s}'\n"
        )
        if mode == "pocket":
            y += f"constraints:\n  - pocket:\n      binder: B\n      contacts: [{cstr}]\n      max_distance: 6.0\n      force: false\n"
        (yd / f"{rid}.yaml").write_text(y)

    with patch.object(AllChem, "Descriptors", Descriptors, create=True):
        process_inputs(
            data=check_inputs(yd), out_dir=od, ccd_path=boltz_cache / "ccd.pkl",
            mol_dir=boltz_cache / "mols", use_msa_server=False, msa_server_url="",
            msa_pairing_strategy="greedy", boltz2=True, preprocessing_threads=6, max_msa_seqs=1,
        )
    pd = od / "processed"
    dm = Boltz2InferenceDataModule(
        manifest=Manifest.load(pd / "manifest.json"), target_dir=pd / "structures",
        msa_dir=pd / "msa", mol_dir=boltz_cache / "mols", num_workers=0,
        constraints_dir=pd / "constraints" if (pd / "constraints").exists() else None,
        template_dir=pd / "templates" if (pd / "templates").exists() else None,
        extra_mols_dir=pd / "mols" if (pd / "mols").exists() else None,
    )
    dm.setup("predict")

    # Pre-load batches into RAM once so rec=0,1,3 don't re-read disk
    batches = list(dm.predict_dataloader())
    out_by_rec = {}
    for rec in recs:
        t0 = time.time()
        s_lig_m, z_pl_m, s_pkt_f, c_mean, c_max, ok = {}, {}, {}, {}, {}, np.zeros(n, dtype=bool)
        for b in batches:
            rid = b["record"][0].id if hasattr(b["record"][0], "id") else str(b["record"][0])
            idx = id_to_i[rid]
            bd = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = model(bd, recycling_steps=rec)
            s = o["s"][0].float()
            z = o["z"][0].float()
            cp = torch.softmax(o["pdistogram"][0, :, :, 0, :].float(), dim=-1)[..., cb].sum(-1)
            pad = bd["token_pad_mask"][0].bool()
            prot_idx = torch.where((bd["mol_type"][0] == 0) & pad)[0]
            lig_idx = torch.where((bd["mol_type"][0] != 0) & pad)[0]
            p_tok = prot_idx[p_idx]
            sub_c = cp[p_tok][:, lig_idx]
            c_mean[idx] = float(sub_c.max(0).values.mean().item())
            c_max[idx] = float(sub_c.max().item())
            s_lig_m[idx] = s[lig_idx].mean(0).cpu().numpy()
            z_pl = z[p_tok][:, lig_idx]  # [P, L, 128]
            z_pl_m[idx] = np.concatenate([z_pl.mean(1).reshape(-1).cpu().numpy(), z_pl.max(1).values.reshape(-1).cpu().numpy()])
            s_pkt_f[idx] = s[p_tok].reshape(-1).cpu().numpy()
            ok[idx] = True
        dt = time.time() - t0
        out_by_rec[rec] = {
            "ok": ok, "dt": round(dt, 2), "s_per_mol": round(dt / max(int(ok.sum()), 1), 3),
            "s_lig": np.stack([s_lig_m[i] for i in range(n) if ok[i]]),
            "z_pl": np.stack([z_pl_m[i] for i in range(n) if ok[i]]),
            "s_pkt": np.stack([s_pkt_f[i] for i in range(n) if ok[i]]),
            "c_mean": np.array([c_mean[i] for i in range(n) if ok[i]]),
            "c_max": np.array([c_max[i] for i in range(n) if ok[i]]),
        }
    return out_by_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed64-json", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    bc = Path("/workspace/boltz_cache")
    fix = Path("/workspace/fixtures")
    device = torch.device("cuda")
    model = load_boltz2_trunk(bc, device)
    print(f"[{args.target}] Loaded Boltz-2 in {time.time()-t0:.1f}s", flush=True)

    rows = [r for r in json.loads(Path(args.seed64_json).read_text()) if r.get("ok") and r.get("ipsae") is not None and r.get("aff_val") is not None]
    smis = [r["smiles"] for r in rows]
    y_ip = np.array([float(r["ipsae"]) for r in rows])
    y_av = np.array([-float(r["aff_val"]) for r in rows])
    y_ap = np.array([float(r.get("aff_prob", 0.0)) for r in rows])

    pkt = json.loads((get_fixture_dir(fix, args.target) / "pocket.json").read_text())
    seq = pkt["protein_sequence"]
    ppos = sorted({int(r["sequence_position"]) for r in pkt["residues"]})

    res = {"target": args.target, "n": len(rows), "modes": {}}
    for mode, recs in [("blind", [0, 3]), ("pocket", [0, 1, 3])]:
        out = run_mode(model, bc, seq, ppos, smis, mode, recs, device)
        for rec, d in out.items():
            ok = d["ok"]
            yip_t = torch.tensor(y_ip[ok], dtype=torch.float32)
            yav_t = torch.tensor(y_av[ok], dtype=torch.float32)
            yap_t = torch.tensor(y_ap[ok], dtype=torch.float32)
            k = f"{mode}_rec{rec}"
            rec_stat = {
                "s_per_mol": d["s_per_mol"],
                "c_mean_avg": round(float(d["c_mean"].mean()), 4),
                "rho_cmean_ipsae": round(float(spearmanr(d["c_mean"], y_ip[ok]).statistic), 4),
                "rho_cmean_affp": round(float(spearmanr(d["c_mean"], y_ap[ok]).statistic), 4),
                "rho_cmean_negaffv": round(float(spearmanr(d["c_mean"], y_av[ok]).statistic), 4),
                "z_pl_r2_ipsae": rbf_loo_r2(torch.from_numpy(d["z_pl"]), yip_t),
                "z_pl_r2_negaffv": rbf_loo_r2(torch.from_numpy(d["z_pl"]), yav_t),
                "z_pl_r2_affp": rbf_loo_r2(torch.from_numpy(d["z_pl"]), yap_t),
                "s_lig_r2_ipsae": rbf_loo_r2(torch.from_numpy(d["s_lig"]), yip_t),
                "s_lig_r2_affp": rbf_loo_r2(torch.from_numpy(d["s_lig"]), yap_t),
                "s_pkt_r2_ipsae": rbf_loo_r2(torch.from_numpy(d["s_pkt"]), yip_t),
                "s_pkt_r2_affp": rbf_loo_r2(torch.from_numpy(d["s_pkt"]), yap_t),
            }
            res["modes"][k] = rec_stat
            print(
                f"[{args.target.upper()} {k:11s}] {d['s_per_mol']:.2f}s/mol c={rec_stat['c_mean_avg']:.3f} | "
                f"rho(c,ip/ap/av)={rec_stat['rho_cmean_ipsae']:+.3f}/{rec_stat['rho_cmean_affp']:+.3f}/{rec_stat['rho_cmean_negaffv']:+.3f} | "
                f"z_pl R2(ip/av/ap)={rec_stat['z_pl_r2_ipsae']:+.3f}/{rec_stat['z_pl_r2_negaffv']:+.3f}/{rec_stat['z_pl_r2_affp']:+.3f} | "
                f"s_lig ip={rec_stat['s_lig_r2_ipsae']:+.3f} s_pkt ip={rec_stat['s_pkt_r2_ipsae']:+.3f}",
                flush=True,
            )

    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
