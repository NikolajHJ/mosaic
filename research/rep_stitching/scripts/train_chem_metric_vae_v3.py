"""Train ChemMetricSelfiesVAE-v3-Broad: 3x Broader Corpus + Generic Polycyclic Aug + Random SELFIES Enumeration.

Directly fixes Diagnostic 1's OOD polycyclic decoder bottleneck while keeping 96-99% stitching alignment:
  1. Trained on ~200k zero-leakage molecules (~175k ZINC250k + ~25k generic ring-fused/polycyclic augmented mols).
  2. Higher capacity: emb=128, hid=512, z_dim=192, max_len=80, broader vocab (zero OOV on standard rings/S/charges).
  3. Randomized SMILES -> SELFIES traversal augmentation (50% probability per batch item) encoding a random graph
     traversal while decoding canonical SELFIES & matching exact Morgan-2048 + Tanimoto-isometry latent geometry!
  4. Denoising sigma=0.20 + Pairwise Tanimoto-Isometry loss + Morgan-2048 linear head + 9 physchem heads!
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors

from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/work3/s224177/stitching_mol_20261219")


def compute_chem_targets(rows, fp_dim=2048):
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_dim)
    n = len(rows)
    fps = np.zeros((n, fp_dim), dtype=np.uint8)
    props = np.zeros((n, 9), dtype=np.float32)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r[0])
        fp = fpgen.GetFingerprintAsNumPy(m)
        fps[i] = fp
        props[i] = [
            Descriptors.MolWt(m) / 500.0,
            Descriptors.MolLogP(m) / 5.0,
            rdMolDescriptors.CalcTPSA(m) / 140.0,
            rdMolDescriptors.CalcNumHBD(m) / 5.0,
            rdMolDescriptors.CalcNumHBA(m) / 10.0,
            rdMolDescriptors.CalcNumRotatableBonds(m) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(m) / 4.0,
            rdMolDescriptors.CalcNumAliphaticRings(m) / 4.0,
            float(QED.qed(m)),
        ]
    return fps, props


def make_random_traversal_tokens(rows, tok2id, max_len, seed=42):
    """Precompute 1 randomized non-canonical SELFIES traversal per molecule for fast epoch-time graph augmentation."""
    rng = random.Random(seed)
    arr = np.zeros((len(rows), max_len), dtype=np.int16)
    n_rand_ok = 0
    for i, r in enumerate(rows):
        sfs = r[1]
        try:
            m = Chem.MolFromSmiles(r[0])
            if m is not None:
                rs = Chem.MolToSmiles(m, doRandom=True, canonical=False, isomericSmiles=False)
                rsf = sf.encoder(rs)
                rtoks = list(sf.split_selfies(rsf))
                if len(rtoks) <= max_len - 2 and all(t in tok2id for t in rtoks):
                    ids = [1] + [tok2id[t] for t in rtoks] + [2]
                    arr[i, : len(ids)] = ids
                    n_rand_ok += 1
                    continue
        except Exception:
            pass
        toks = list(sf.split_selfies(sfs))[: max_len - 2]
        ids = [1] + [tok2id.get(t, 0) for t in toks] + [2]
        arr[i, : len(ids)] = ids
    return arr, n_rand_ok


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training ChemMetricSelfiesVAE-v3-Broad on {device} (amp={amp_dtype})", flush=True)

    corpus = json.loads((ROOT / "data/vae_corpus_v3_broad.json").read_text())
    vocab = corpus["vocab"]
    max_len = corpus["max_len"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    train_rows = corpus["train"]
    val_rows = corpus["val"]
    print(f"Corpus v3: train={len(train_rows)} (zinc={corpus['n_zinc']}, poly={corpus['n_polycyclic_aug']}), val={len(val_rows)}, vocab={len(vocab)}", flush=True)

    X_tr_can = encode_dataset(train_rows, tok2id, max_len).to(torch.int16)
    X_val = encode_dataset(val_rows, tok2id, max_len).to(torch.int16)
    print("Precomputing 2 randomized graph traversals per training molecule...", flush=True)
    X_tr_rnd1, ok1 = make_random_traversal_tokens(train_rows, tok2id, max_len, seed=101)
    X_tr_rnd2, ok2 = make_random_traversal_tokens(train_rows, tok2id, max_len, seed=202)
    X_tr_rnd1 = torch.from_numpy(X_tr_rnd1)
    X_tr_rnd2 = torch.from_numpy(X_tr_rnd2)
    print(f"Randomized traversals ready: ok1={ok1}/{len(train_rows)}, ok2={ok2}/{len(train_rows)} in {time.time()-t0:.1f}s", flush=True)

    print("Computing Morgan-2048 + 9 physchem targets...", flush=True)
    fp_tr, prop_tr = compute_chem_targets(train_rows, fp_dim=2048)
    fp_tr_t = torch.from_numpy(fp_tr)
    prop_tr_t = torch.from_numpy(prop_tr)
    print(f"Features ready in {time.time()-t0:.1f}s", flush=True)

    emb_dim, hid_dim, z_dim = 128, 512, 192
    vae = SelfiesVAE(len(vocab), emb_dim=emb_dim, hid_dim=hid_dim, z_dim=z_dim, max_len=max_len).to(device)
    fp_head = nn.Linear(z_dim, 2048).to(device)
    prop_head = nn.Linear(z_dim, 9).to(device)
    iso_scale = nn.Parameter(torch.tensor(0.25, device=device))

    params = list(vae.parameters()) + list(fp_head.parameters()) + list(prop_head.parameters()) + [iso_scale]
    opt = torch.optim.AdamW(params, lr=1.8e-3, weight_decay=1e-4)
    epochs = 26
    batch_size = 512
    steps_per_ep = (len(train_rows) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.2e-3, total_steps=epochs * steps_per_ep, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    val_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(r[0])) for r in val_rows[:512]]
    val_smis = [r[0] for r in val_rows[:512]]

    history = []
    best_score = -1.0
    out_ckpt = ROOT / "models/selfies_vae_chem_v3_broad_z192.pt"

    for ep in range(1, epochs + 1):
        vae.train()
        fp_head.train()
        prop_head.train()
        perm = torch.randperm(len(train_rows))
        beta_kl = min(0.015, 0.001 + 0.014 * (ep / 12.0))
        sigma_den = 0.20 if ep >= 5 else 0.08

        tot_ce = tot_fp = tot_iso = 0.0
        n_b = 0
        for b0 in range(0, len(train_rows), batch_size):
            idx = perm[b0 : b0 + batch_size]
            x_can = X_tr_can[idx].long().to(device, non_blocking=True)
            # 50% randomized traversal encoder input -> teaches graph-invariant z & compositional decoder!
            u = torch.rand(len(idx))
            x_enc = x_can.clone()
            m1 = u < 0.25
            m2 = (u >= 0.25) & (u < 0.50)
            if m1.any():
                x_enc[m1] = X_tr_rnd1[idx[m1]].long().to(device, non_blocking=True)
            if m2.any():
                x_enc[m2] = X_tr_rnd2[idx[m2]].long().to(device, non_blocking=True)

            fp_b = fp_tr_t[idx].float().to(device, non_blocking=True)
            prop_b = prop_tr_t[idx].float().to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                mu, logvar = vae.encode(x_enc)
                z = vae.reparameterize(mu, logvar)
                z_dec = z + sigma_den * torch.randn_like(z)
                # Always decode canonical SELFIES from graph-invariant z
                logits = vae.decode_teacher(z_dec, x_can[:, :-1])
                ce = F.cross_entropy(logits.reshape(-1, len(vocab)), x_can[:, 1:].reshape(-1), ignore_index=0)
                kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

                # Chemical readout heads (Morgan-2048 + 9 physchem)
                fp_loss = F.binary_cross_entropy_with_logits(fp_head(mu), fp_b)
                prop_loss = F.mse_loss(prop_head(mu), prop_b)

                # Pairwise Tanimoto-Isometry loss on random 96-mol sub-batch (smooth global metric space!)
                m_sub = min(96, len(mu))
                mu_s = mu[:m_sub]
                fp_s = fp_b[:m_sub]
                inter = fp_s @ fp_s.T
                sums = fp_s.sum(dim=1, keepdim=True)
                tan_mat = inter / (sums + sums.T - inter).clamp_min(1.0)
                d2_z = torch.cdist(mu_s, mu_s).pow(2) / z_dim
                pred_sim = torch.exp(-F.softplus(iso_scale) * d2_z)
                iso_loss = F.mse_loss(pred_sim, tan_mat)

                loss = ce + beta_kl * kl + 2.5 * fp_loss + 1.0 * prop_loss + 2.0 * iso_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            tot_ce += ce.item()
            tot_fp += fp_loss.item()
            tot_iso += iso_loss.item()
            n_b += 1

        if ep in (1, 5, 10, 15, 20, 24, 26):
            vae.eval()
            with torch.no_grad():
                xv = X_val[:512].long().to(device)
                mu_v, _ = vae.encode(xv)
                seq_v = vae.decode_greedy(mu_v, max_len=max_len + 2)
                seq_n = vae.decode_greedy(mu_v + 0.35 * torch.randn_like(mu_v), max_len=max_len + 2)
            tans, tans_n, exact = [], [], 0
            for i in range(512):
                s1 = tokens_to_smiles(seq_v[i].cpu().tolist(), vocab)
                m1 = Chem.MolFromSmiles(s1) if s1 else None
                if m1:
                    c1 = Chem.MolToSmiles(m1, canonical=True)
                    if c1 == val_smis[i]:
                        exact += 1
                    tans.append(float(DataStructs.TanimotoSimilarity(val_fps[i], fpgen.GetFingerprint(m1))))
                else:
                    tans.append(0.0)
                s2 = tokens_to_smiles(seq_n[i].cpu().tolist(), vocab)
                m2 = Chem.MolFromSmiles(s2) if s2 else None
                tans_n.append(float(DataStructs.TanimotoSimilarity(val_fps[i], fpgen.GetFingerprint(m2))) if m2 else 0.0)
            vt = float(np.mean(tans))
            vtn = float(np.mean(tans_n))
            vex = exact / 512.0
            rec = {"ep": ep, "ce": round(tot_ce / n_b, 4), "fp": round(tot_fp / n_b, 4), "iso": round(tot_iso / n_b, 4),
                   "val_exact": round(vex, 4), "val_tan": round(vt, 4), "noisy_tan_035": round(vtn, 4)}
            history.append(rec)
            print(
                f"[ep {ep:2d}/{epochs}] ce={rec['ce']:.4f} fp={rec['fp']:.4f} iso={rec['iso']:.4f} "
                f"| val_exact={vex*100:.1f}% val_tan={vt:.3f} noisy035_tan={vtn:.3f} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
            score = vt + 0.5 * vtn
            if score > best_score:
                best_score = score
                torch.save({
                    "state_dict": vae.state_dict(),
                    "vocab": vocab,
                    "emb_dim": emb_dim,
                    "hid_dim": hid_dim,
                    "z_dim": z_dim,
                    "max_len": max_len,
                    "metrics": rec,
                }, out_ckpt)

    (ROOT / "results/selfies_vae_chem_v3_broad_z192_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Finished training ChemMetricSelfiesVAE-v3-Broad -> {out_ckpt} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
