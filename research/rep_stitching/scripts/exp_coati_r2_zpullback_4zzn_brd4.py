"""Round 2 Zero-Training COATI 142M Z-Space Pullback (NO custom VAE, NO extra GPU trunk extraction!).
Pools ALL already-Boltz-2-scored molecules for 4ZZN (~130+ mols) and BRD4 (~250+ mols),
encodes them in 0.5s with frozen published COATI (grande_closed.pkl, z=256), fits exact-LOO RBF GPs
for (ipSAE, -AffV, pBind) directly in COATI R^256 + pulled-back (Protenix+Boltz2) U-space via inverse stitcher,
and decodes strictly unseen novel drug-like ligands via COATI LC20!
"""
import json, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/external/coati/COATI")

s3_mod = types.ModuleType("coati.common.s3")
s3_mod.cache_read = lambda path, mode="rb": open(path, mode)
sys.modules["coati.common.s3"] = s3_mod

import numpy as np, torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_lc16
from ks import maps
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def _dock_worker(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def collect_scored_bank(target: str):
    """Gather all unique Boltz-2-scored molecules for target from existing result JSONs (excluding crystal_ref)."""
    RES = ROOT / "results"
    files = [
        f"boltz2_{target}_seed64.json",
        f"boltz2_coati_denovo_{target}.json",
        f"boltz2_nf4_{target}.json",
        f"pub_part3_oracle_single_{target}.json",
        f"pub_part3_oracle_multi_{target}.json",
    ]
    if target == "4zzn":
        files.append("boltz2_p4_4zzn_r1_v4.json")
    elif target == "brd4":
        files += ["boltz2_p5_brd4_v3.json", "boltz2_p5_brd4_v4.json", "boltz2_nwfix_brd4.json", "boltz2_flow_coati_brd4.json"]

    bank = {}
    for fn in files:
        p = RES / fn
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            data = data.get("rows", data.get("results", []))
        for r in data:
            if r.get("arm") == "crystal_ref":
                continue
            if not (r.get("boltz_ok") or r.get("ok")):
                continue
            if r.get("aff_val") is None or r.get("ipsae") is None:
                continue
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            can = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            if can not in bank:
                bank[can] = {
                    "smiles": can,
                    "ipsae": float(r["ipsae"]),
                    "aff_val": float(r["aff_val"]),
                    "aff_prob": float(r.get("aff_prob", 0.0)),
                }
    return list(bank.values())


def encode_coati_safe(enc, tok, smi_list):
    Y_list, ok = [], np.ones(len(smi_list), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(smi_list), 128):
            chunk = smi_list[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        ok[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    return torch.cat(Y_list, dim=0), ok


def run_r2(target: str, enc, tok, mols, Y_anc_all, valid_anc, all_anc_smis):
    t0 = time.time()
    n_mols = len(mols)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bank = collect_scored_bank(target)
    b_smis = [r["smiles"] for r in bank]
    Z_bank, ok_b = encode_coati_safe(enc, tok, b_smis)
    bank = [r for r, o in zip(bank, ok_b) if o]
    Z_bank = Z_bank[ok_b]
    target_norm = float(Z_bank.norm(dim=1).mean().item())
    Z_bank_n = F.normalize(Z_bank, dim=1)

    y_ip = torch.tensor([r["ipsae"] for r in bank], dtype=torch.float32)
    y_av = torch.tensor([-r["aff_val"] for r in bank], dtype=torch.float32)
    y_pb = torch.tensor([r["aff_prob"] for r in bank], dtype=torch.float32)
    gp_ip = DifferentiableRBFGP(Z_bank_n, y_ip)
    gp_av = DifferentiableRBFGP(Z_bank_n, y_av)
    gp_pb = DifferentiableRBFGP(Z_bank_n, y_pb)

    # Also fit Multi-Model U-space Vina+Contact GP pulled back to COATI z via inverse stitcher!
    px_main = np.load(ROOT / f"data/protenix_base_{target}_main.npz")
    px_n2 = np.load(ROOT / f"data/protenix_base_{target}_noise2.npz")
    bz_main = np.load(ROOT / f"data/boltz2_{target}_main.npz")
    bz_n2 = np.load(ROOT / f"data/boltz2_{target}_noise2.npz")
    vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{target}.json").read_text())}
    ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols] & valid_anc
    tr_idx = np.array([i for i in range(1536) if ok[i]])
    X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
    X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
    st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
    st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
    W_px, _ = st_px.whitener(0.10); W_bz, _ = st_bz.whitener(0.10)
    Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
    Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
    U_tr = torch.cat([Z_px[tr_idx], Z_bz[tr_idx]], dim=1)
    d_px = Z_px.shape[1]

    v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
    gp_v = DifferentiableRBFGP(U_tr, torch.tensor(-v_tr, dtype=torch.float32))
    M_inv = maps.fit_ridge(Y_anc_all[tr_idx], U_tr)
    mu_s_inv, L_inv, mu_t_inv = M_inv.mu_s.float(), M_inv.L.float(), M_inv.mu_t.float()

    print(f"[{target.upper()} COATI R2] Bank N={len(bank)} | COATI Z-GP LOO R2: ipSAE={gp_ip.loo_r2:+.3f}, -AffV={gp_av.loo_r2:+.3f}, pBind={gp_pb.loo_r2:+.3f} | U-Vina={gp_v.loo_r2:+.3f}", flush=True)

    exclude_smis = set(all_anc_smis[i] for i in tr_idx) | set(b_smis)

    # Composite acquisition score for selecting top 24 diverse seeds from bank
    comp = (y_av - y_av.mean()) / (y_av.std() + 1e-6) + 0.8 * (y_ip - y_ip.mean()) / (y_ip.std() + 1e-6) + 0.6 * (y_pb - y_pb.mean()) / (y_pb.std() + 1e-6)
    top_idx = torch.topk(comp, min(24, len(bank))).indices

    def opt_coati_z(w_av, w_ip, w_pb, w_v, trust_cos=0.55, seed=17):
        torch.manual_seed(seed)
        X = (Z_bank_n[top_idx] + 0.08 * torch.randn_like(Z_bank_n[top_idx])).clone().detach().float().requires_grad_(True)
        opt = torch.optim.Adam([X], lr=0.03)
        eye = torch.eye(len(X))
        for _ in range(90):
            opt.zero_grad()
            zn = F.normalize(X, dim=1)
            mu_a, sd_a = gp_av.predict(zn)
            mu_i, sd_i = gp_ip.predict(zn)
            mu_p, sd_p = gp_pb.predict(zn)
            z_raw = zn * target_norm
            u_h = (z_raw - mu_s_inv) @ L_inv + mu_t_inv
            u_hn = torch.cat([F.normalize(u_h[:, :d_px], dim=1), F.normalize(u_h[:, d_px:], dim=1)], dim=1)
            mu_v, _ = gp_v.predict(u_hn)
            obj = w_av * (mu_a + 0.35 * sd_a) + w_ip * (mu_i + 0.35 * sd_i) + w_pb * (mu_p + 0.25 * sd_p) + w_v * mu_v
            # Trust region to bank + repulsion from duplicates & bank exact copies
            cos_b = (zn @ Z_bank_n.T).max(dim=1).values
            tr_pen = F.relu(trust_cos - cos_b).pow(2).sum() * 12.0 + F.relu(cos_b - 0.96).pow(2).sum() * 15.0
            rep = F.relu(zn @ zn.T - eye - 0.80).pow(2).sum() * 6.0
            loss = -obj.sum() + tr_pen + rep
            loss.backward(); opt.step()
        return (F.normalize(X.detach(), dim=1) * target_norm).float()

    arms_z = {
        "COATI_R2_AffV_Pullback": opt_coati_z(w_av=1.6, w_ip=0.8, w_pb=0.6, w_v=0.35, trust_cos=0.55, seed=17),
        "COATI_R2_Balanced_DrugLike": opt_coati_z(w_av=1.1, w_ip=1.2, w_pb=1.0, w_v=0.45, trust_cos=0.60, seed=29),
    }
    arms_smis = {k: decode_coati_lc16(enc, tok, Zq, exclude_smis, n_stoch=19) for k, Zq in arms_z.items()}
    all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
    print(f"[{target.upper()} COATI R2] Decoded strictly unseen novel mols: { {k: len(v) for k, v in arms_smis.items()} } -> docking {len(all_u)}...", flush=True)

    vina_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for smi, val in ex.map(_dock_worker, [(target, s) for s in all_u]):
            if val is not None:
                vina_map[smi] = float(val)

    panel = []
    for arm, sl in arms_smis.items():
        scored = []
        for s in sl:
            if s not in vina_map:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or not (18 <= m.GetNumHeavyAtoms() <= 35):
                continue
            q = float(QED.qed(m))
            sa = float(sascorer.calculateScore(m))
            v = vina_map[s]
            # Rank by GP predicted composite + Vina + QED!
            with torch.no_grad():
                zc = F.normalize(embed_smiles_batch([s], enc, tok).float(), dim=1)
                pa = float(gp_av.predict(zc)[0].item())
                pi = float(gp_ip.predict(zc)[0].item())
                pp = float(gp_pb.predict(zc)[0].item())
            # Enforce drug-like QED bonus in balanced arm
            q_w = 2.5 if "DrugLike" in arm else 1.2
            rank_sc = 1.4 * pa + 1.0 * pi + 0.8 * pp - 0.25 * v + q_w * q - 0.35 * sa
            scored.append({
                "arm": arm, "smiles": s, "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 3),
                "mw": round(float(Descriptors.MolWt(m)), 1), "pred_affv": round(-pa, 3), "pred_ipsae": round(pi, 3),
                "rank_sc": round(rank_sc, 3),
            })
        scored.sort(key=lambda x: -x["rank_sc"])
        picked, pfps = [], []
        for c in scored:
            fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
            if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.72 for pf in pfps):
                picked.append(c); pfps.append(fp)
            if len(picked) == 8:
                break
        for j, c in enumerate(picked):
            c["label"] = f"coatir2_{target}_{arm}_{j}"
            panel.append(c)
        if picked:
            print(f"  [{target.upper()} | {arm:28s}] n={len(picked)} Vina={np.mean([c['vina'] for c in picked]):.2f} predAffV={np.mean([c['pred_affv'] for c in picked]):+.2f} QED={np.mean([c['qed'] for c in picked]):.3f} MW={np.mean([c['mw'] for c in picked]):.0f}", flush=True)

    out_p = ROOT / f"data/boltz_panel_coati_r2_{target}.json"
    out_p.write_text(json.dumps(panel, indent=2) + "\n")
    print(f"Saved {out_p} ({len(panel)} mols) in {time.time()-t0:.1f}s", flush=True)


def main():
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_anc, ok_anc = encode_coati_safe(enc, tok, all_smis)
    for tgt in ["4zzn", "brd4"]:
        run_r2(tgt, enc, tok, mols, Y_anc, ok_anc, all_smis)


if __name__ == "__main__":
    main()
