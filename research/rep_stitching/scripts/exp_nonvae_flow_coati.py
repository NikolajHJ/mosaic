"""Non-VAE Architecture Exploration:
Tests a 100% NON-VAE pipeline:
  Frozen Protenix Base + Boltz-2 Trunk -> Conditional Flow Matching (generative velocity field, NO MSE shrinkage!)
  vs Closed-Form NW-BlockRidge + RBF (with Norm Restoration)
  -> Frozen Published 142M-Molecule COATI Transformer (NOT a VAE — CLIP-contrastive + autoregressive Transformer!).

Evaluates on BRD4, 2P15, 3ZME, 4ZZN:
  Part A: Unseen 512-mol stitching & zero-gallery decoding fidelity (R@1, FVE, norm ratio, greedy DecTan, diversity).
  Part B: End-to-end strictly zero-Boltz-2 de novo generation (Flow-to-COATI vs NW-BR+RBF-to-COATI), exporting
          boltz_panel_flow_coati_{tgt}.json (12 mols/target = 48 mols total) for real held-out Boltz-2 + 3D check on RTX 4080!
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

import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from coati.generative.coati_purifications import embed_smiles_batch
from coati.models.io.coati import load_e3gnn_smiles_clip_e2e
from dock_pilot1_vina import dock_one
from exp_coati_denovo_pilot import decode_coati_lc16, optimize_gp_points
from exp_stitch_coati_pretrained import decode_coati_batch, eval_decoded_list
from ks import maps
from pilot1_multitarget_v3_eval import fit_rbf_pred
from pilot1_stitch_eval import stats_from_noise_cov
from pilot12_boltz2_multimodel_cpu import build_views, eval_pred
from pilot4_boltz2_guided_embed_opt import DifferentiableRBFGP

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


class ConditionalFlowBridge(nn.Module):
    """Lightweight Conditional Flow Matching velocity network v_theta(z_t, t, cond) in COATI R^256 space."""
    def __init__(self, d_cond: int, d_z: int = 256, hid: int = 512):
        super().__init__()
        self.cond_proj = nn.Sequential(nn.Linear(d_cond, hid), nn.LayerNorm(hid), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(d_z + hid + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(),
            nn.Linear(hid, d_z),
        )

    def forward(self, zt, t, cond):
        h = self.cond_proj(cond)
        return self.net(torch.cat([zt, h, t], dim=-1))


def fit_flow_bridge(U_tr: torch.Tensor, Y_tr: torch.Tensor, steps: int = 900, bs: int = 128, lr: float = 1e-3, seed: int = 17):
    torch.manual_seed(seed)
    mu_y = Y_tr.mean(0, keepdim=True)
    sd_y = Y_tr.std(0, keepdim=True).clamp_min(1e-4)
    Yn = (Y_tr - mu_y) / sd_y
    model = ConditionalFlowBridge(U_tr.shape[1], Y_tr.shape[1], hid=512)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(U_tr)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,))
        u = U_tr[idx]
        y1 = Yn[idx]
        y0 = torch.randn_like(y1)
        t = torch.rand(bs, 1)
        yt = (1.0 - t) * y0 + t * y1
        vt = y1 - y0
        pred = model(yt, t, u)
        loss = F.mse_loss(pred, vt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model, mu_y, sd_y


@torch.no_grad()
def sample_flow(model, mu_y, sd_y, U_q: torch.Tensor, n_ode: int = 24, n_avg: int = 1, seed: int = 17, noise_scale: float = 1.0):
    """Integrate ODE dz/dt = v_theta(z_t, t, u) from t=0 to t=1 (Heun 2nd-order)."""
    gen = torch.Generator().manual_seed(seed)
    outs = []
    dt = 1.0 / n_ode
    for _ in range(n_avg):
        z = torch.randn((len(U_q), mu_y.shape[1]), generator=gen) * noise_scale
        for k in range(n_ode):
            t0 = torch.full((len(U_q), 1), k * dt)
            t1 = torch.full((len(U_q), 1), (k + 1) * dt)
            v0 = model(z, t0, U_q)
            z_e = z + dt * v0
            v1 = model(z_e, t1, U_q)
            z = z + 0.5 * dt * (v0 + v1)
        outs.append(z * sd_y + mu_y)
    return torch.stack(outs, dim=0).mean(dim=0)


def _dock_worker(t_s):
    target, smi = t_s
    try:
        res = dock_one((0, smi, target))
        return smi, res.get("vina")
    except Exception:
        return smi, None


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    mols = json.loads((ROOT / "data/pilot1_molecules.json").read_text())
    n_mols = len(mols)
    all_smis = [Chem.MolToSmiles(Chem.MolFromSmiles(m["smiles"]), canonical=True, isomericSmiles=False) for m in mols]
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    enc, tok = load_e3gnn_smiles_clip_e2e(str(ROOT / "external/coati/grande_closed.pkl"), device="cpu")
    enc.eval()
    Y_list, valid_mask = [], np.ones(n_mols, dtype=bool)
    with torch.no_grad():
        for i in range(0, n_mols, 128):
            chunk = all_smis[i : i + 128]
            try:
                Y_list.append(embed_smiles_batch(chunk, enc, tok).float())
            except Exception:
                sub = []
                for j, s in enumerate(chunk):
                    try:
                        sub.append(embed_smiles_batch([s], enc, tok).float())
                    except Exception:
                        valid_mask[i + j] = False
                        sub.append(torch.zeros(1, enc.embed_dim))
                Y_list.append(torch.cat(sub, dim=0))
    Y_all = torch.cat(Y_list, dim=0)

    summary = {}
    for tgt in ["brd4", "2p15", "3zme", "4zzn"]:
        px_main = np.load(ROOT / f"data/protenix_base_{tgt}_main.npz")
        px_n2 = np.load(ROOT / f"data/protenix_base_{tgt}_noise2.npz")
        bz_main = np.load(ROOT / f"data/boltz2_{tgt}_main.npz")
        bz_n2 = np.load(ROOT / f"data/boltz2_{tgt}_noise2.npz")
        vina_rows = {r["idx"]: r for r in json.loads((ROOT / f"data/pilot1_vina_{tgt}.json").read_text())}

        ok = px_main["ok"][:n_mols].copy() & bz_main["ok"][:n_mols] & valid_mask
        tr_idx = np.array([i for i in range(1536) if ok[i]])
        te_idx = np.array([i for i in range(1536, n_mols) if ok[i]])
        exclude_smis = set(all_smis[i] for i in tr_idx)

        X_px, X_px1, X_px2, _ = build_views(px_main, px_n2, n_mols, tr_idx, ok)
        X_bz, X_bz1, X_bz2, _ = build_views(bz_main, bz_n2, n_mols, tr_idx, ok)
        st_px = stats_from_noise_cov(X_px[tr_idx], X_px1, X_px2, eta=0.85)
        st_bz = stats_from_noise_cov(X_bz[tr_idx], X_bz1, X_bz2, eta=1.00)
        W_px, _ = st_px.whitener(0.10)
        W_bz, _ = st_bz.whitener(0.10)
        Z_px = F.normalize(((X_px.to(maps.DT) - st_px.mu) @ W_px).float(), dim=1)
        Z_bz = F.normalize(((X_bz.to(maps.DT) - st_bz.mu) @ W_bz).float(), dim=1)
        U_all = torch.cat([Z_px, Z_bz], dim=1)
        U_tr, U_te = U_all[tr_idx], U_all[te_idx]
        Y_tr, Y_te = Y_all[tr_idx], Y_all[te_idx]
        d_px = Z_px.shape[1]
        mu_t = Y_tr.mean(0, keepdim=True)
        tn = float(Y_tr.norm(dim=1).mean().item())

        # Fit Bridge 1: NW-BlockRidge + RBF (with norm restoration)
        M_br = maps.BlockRidge([Z_px[tr_idx], Z_bz[tr_idx]], Y_tr, rescale=False)
        Yh_nw = 0.5 * M_br([Z_px[te_idx], Z_bz[te_idx]]).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_te).float()
        Yh_nw_rn = Yh_nw * (tn / (Yh_nw.norm(dim=1, keepdim=True) + 1e-8))
        m_nw = eval_pred(Yh_nw, Y_te, mu_t)

        # Fit Bridge 2: Conditional Flow Matching in COATI R^256 (0% MSE shrinkage!)
        fm, mu_fm, sd_fm = fit_flow_bridge(U_tr, Y_tr, steps=900, bs=128, lr=1e-3, seed=17)
        Yh_fm_1 = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=1.0)
        Yh_fm_det = sample_flow(fm, mu_fm, sd_fm, U_te, n_ode=24, n_avg=1, seed=17, noise_scale=0.0)
        m_fm1 = eval_pred(Yh_fm_1, Y_te, mu_t)
        m_fmd = eval_pred(Yh_fm_det, Y_te, mu_t)
        # Hybrid: 50% NW-BlockRidge+RBF + 50% Flow Matching (zero-shrinkage generative refinement!)
        Yh_hyb = 0.5 * Yh_nw_rn + 0.5 * Yh_fm_1
        Yh_hyb = Yh_hyb * (tn / (Yh_hyb.norm(dim=1, keepdim=True) + 1e-8))
        m_hyb = eval_pred(Yh_hyb, Y_te, mu_t)

        gt64 = [all_smis[i] for i in te_idx[:64]]
        d_nw = eval_decoded_list(decode_coati_batch(enc, tok, Yh_nw_rn[:64], "cpu", 32, 10.0, 1), gt64, mfg)
        d_fm1 = eval_decoded_list(decode_coati_batch(enc, tok, Yh_fm_1[:64], "cpu", 32, 10.0, 1), gt64, mfg)
        d_fmd = eval_decoded_list(decode_coati_batch(enc, tok, Yh_fm_det[:64], "cpu", 32, 10.0, 1), gt64, mfg)
        d_hyb = eval_decoded_list(decode_coati_batch(enc, tok, Yh_hyb[:64], "cpu", 32, 10.0, 1), gt64, mfg)

        print(f"[{tgt.upper()} FLOW-COATI ALIGN] NW: R@1={m_nw['r1']:.1f}% FVE={m_nw['fve']:+.3f} norm={Yh_nw.norm(dim=1).mean()/tn:.2f} DecTan={d_nw['dec_tan_mean']:.3f}", flush=True)
        print(f"[{tgt.upper()} FLOW-COATI ALIGN] FM(sto): R@1={m_fm1['r1']:.1f}% FVE={m_fm1['fve']:+.3f} norm={Yh_fm_1.norm(dim=1).mean()/tn:.2f} DecTan={d_fm1['dec_tan_mean']:.3f}", flush=True)
        print(f"[{tgt.upper()} FLOW-COATI ALIGN] FM(det): R@1={m_fmd['r1']:.1f}% FVE={m_fmd['fve']:+.3f} norm={Yh_fm_det.norm(dim=1).mean()/tn:.2f} DecTan={d_fmd['dec_tan_mean']:.3f}", flush=True)
        print(f"[{tgt.upper()} FLOW-COATI ALIGN] Hybrid:  R@1={m_hyb['r1']:.1f}% FVE={m_hyb['fve']:+.3f} norm={Yh_hyb.norm(dim=1).mean()/tn:.2f} DecTan={d_hyb['dec_tan_mean']:.3f}", flush=True)

        # Part B: Strictly Zero-Boltz-2 De Novo Generation comparing Flow-to-COATI vs NW-to-COATI vs Hybrid-to-COATI
        px_c = np.asarray(px_main["contact_prob"][:n_mols], dtype=np.float64)[tr_idx]
        bz_c = np.asarray(bz_main["pocket_contact_mean"][:n_mols], dtype=np.float64)[tr_idx]
        v_tr = np.array([float(vina_rows[int(i)]["vina"]) if int(i) in vina_rows and vina_rows[int(i)].get("ok") else -6.0 for i in tr_idx])
        q_tr = np.array([float(mols[int(i)]["qed"]) for i in tr_idx])
        ha_tr = np.array([float(mols[int(i)]["heavy_atoms"]) for i in tr_idx])
        def zs(a): return (a - a.mean()) / (a.std() + 1e-8)
        y_zbz = torch.tensor(0.25 * zs(px_c) + 0.25 * zs(bz_c) - 0.65 * zs(v_tr) + 0.25 * zs(q_tr) - 0.25 * np.abs(ha_tr - 27.0) / 6.0, dtype=torch.float32)
        gp = DifferentiableRBFGP(U_tr, y_zbz)
        top_idx = torch.topk(y_zbz, 24).indices
        U_opt = optimize_gp_points(U_tr, gp, U_tr[top_idx] + 0.05 * torch.randn_like(U_tr[top_idx]), n_steps=80, lr=0.04, beta=0.45, split_d=d_px)

        Z_nw_o = 0.5 * M_br([U_opt[:, :d_px], U_opt[:, d_px:]]).float() + 0.5 * fit_rbf_pred(U_tr, Y_tr, U_opt).float()
        Z_nw_o = Z_nw_o * (tn / (Z_nw_o.norm(dim=1, keepdim=True) + 1e-8))
        Z_fm_o = sample_flow(fm, mu_fm, sd_fm, U_opt, n_ode=24, n_avg=1, seed=42, noise_scale=0.85)
        Z_hyb_o = 0.5 * Z_nw_o + 0.5 * Z_fm_o
        Z_hyb_o = Z_hyb_o * (tn / (Z_hyb_o.norm(dim=1, keepdim=True) + 1e-8))

        arms_smis = {
            "COATI_FlowMatching_NonVAE": decode_coati_lc16(enc, tok, Z_fm_o, exclude_smis, n_stoch=11),
            "COATI_NW_NormFix_NonVAE": decode_coati_lc16(enc, tok, Z_nw_o, exclude_smis, n_stoch=11),
            "COATI_Hybrid_FlowNW_NonVAE": decode_coati_lc16(enc, tok, Z_hyb_o, exclude_smis, n_stoch=11),
        }
        all_u = list(dict.fromkeys(s for sl in arms_smis.values() for s in sl))
        vina_map = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for smi, val in ex.map(_dock_worker, [(tgt, s) for s in all_u]):
                if val is not None:
                    vina_map[smi] = float(val)

        panel = []
        for arm, sl in arms_smis.items():
            scored = []
            for s in sl:
                if s not in vina_map:
                    continue
                m = Chem.MolFromSmiles(s)
                if m is None or not (16 <= m.GetNumHeavyAtoms() <= 34):
                    continue
                q = float(QED.qed(m))
                sa = float(sascorer.calculateScore(m))
                v = vina_map[s]
                scored.append({"arm": arm, "smiles": s, "vina": round(v, 3), "qed": round(q, 3), "sa": round(sa, 3), "mw": round(float(Descriptors.MolWt(m)), 1), "rank_sc": -v + 2.0 * q - 0.5 * sa})
            scored.sort(key=lambda x: -x["rank_sc"])
            picked, pfps = [], []
            for c in scored:
                fp = mfg.GetFingerprint(Chem.MolFromSmiles(c["smiles"]))
                if all(DataStructs.TanimotoSimilarity(fp, pf) < 0.70 for pf in pfps):
                    picked.append(c); pfps.append(fp)
                if len(picked) == 5:
                    break
            for j, c in enumerate(picked):
                c["label"] = f"flowcoati_{tgt}_{arm}_{j}"
                panel.append(c)
            if picked:
                print(f"  [{tgt.upper()} | {arm:28s}] n={len(picked)} Vina={np.mean([c['vina'] for c in picked]):.2f} MW={np.mean([c['mw'] for c in picked]):.0f} QED={np.mean([c['qed'] for c in picked]):.3f}", flush=True)

        (ROOT / f"data/boltz_panel_flow_coati_{tgt}.json").write_text(json.dumps(panel, indent=2) + "\n")
        summary[tgt] = {
            "align_nw": {**m_nw, **d_nw},
            "align_fm_stoch": {**m_fm1, **d_fm1},
            "align_fm_det": {**m_fmd, **d_fmd},
            "align_hybrid": {**m_hyb, **d_hyb},
        }

    (ROOT / "results/exp_nonvae_flow_coati_align.json").write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "targets": summary}, indent=2) + "\n")
    print(f"All 4 Non-VAE Flow-to-COATI targets done in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
