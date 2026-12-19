"""Train a Denoising-Hardened Continuous SELFIES VAE (z_dim=256, hid_dim=512) specifically for latent stitching.

Adds calibrated latent Gaussian denoising (sigma=0.12) + mild decoder token dropout during training so stitched
and hallucinated latent vectors decode with maximum chemical fidelity even under cross-space mapping noise.
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator

from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = json.loads((ROOT / "data" / "vae_corpus.json").read_text())
    vocab = corpus["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    max_len = corpus["max_len"]

    train_x = encode_dataset(corpus["train"], tok2id, max_len)
    val_x = encode_dataset(corpus["val"], tok2id, max_len)
    val_smiles = [r[0] for r in corpus["val"]]

    z_dim = 256
    hid_dim = 512
    model = SelfiesVAE(len(vocab), emb_dim=160, hid_dim=hid_dim, z_dim=z_dim, max_len=max_len).to(device)
    print(f"Training Denoising SelfiesVAE z={z_dim} hid={hid_dim}, params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    epochs = 26
    batch_size = 512
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.2e-3, total_steps=epochs * steps_per_epoch, pct_start=0.08)

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    val_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in val_smiles[:256]]

    best_score = -1.0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x))
        beta = min(0.005, 0.0001 + (ep / 14.0) * 0.0049)
        # Ramp up explicit stitching-robustness denoising noise on z!
        denoise_sigma = min(0.14, 0.02 + (ep / 16.0) * 0.12)
        tot_ce, tot_kl, nb = 0.0, 0.0, 0
        for i in range(0, len(train_x), batch_size):
            xb = train_x[perm[i : i + batch_size]].long().to(device)
            x_in = xb[:, :-1].clone()
            # 12% decoder input token masking forces z to encode full global molecular structure
            drop_m = (torch.rand_like(x_in.float()) < 0.12) & (x_in > 2)
            x_in[drop_m] = 0
            x_tgt = xb[:, 1:]

            mu, logvar = model.encode(xb)
            z = model.reparameterize(mu, logvar) + denoise_sigma * torch.randn_like(mu)
            logits = model.decode_teacher(z, x_in)
            ce = F.cross_entropy(logits.reshape(-1, len(vocab)), x_tgt.reshape(-1), ignore_index=0)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = ce + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_ce += float(ce.item())
            tot_kl += float(kl.item())
            nb += 1

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vx = val_x[:256].long().to(device)
                vmu, _ = model.encode(vx)
                vseq = model.decode_greedy(vmu)
                exact, tans = 0, []
                for j in range(256):
                    s = tokens_to_smiles(vseq[j].cpu().tolist(), vocab)
                    if s is not None:
                        if s == val_smiles[j]:
                            exact += 1
                        tans.append(DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(Chem.MolFromSmiles(s)), val_fps[j]))
                # Test stronger stitching noise (0.25!) to directly measure robustness to cross-space error
                nseq = model.decode_greedy(vmu + 0.25 * torch.randn_like(vmu))
                ntans = []
                for j in range(256):
                    s = tokens_to_smiles(nseq[j].cpu().tolist(), vocab)
                    if s is not None:
                        ntans.append(DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(Chem.MolFromSmiles(s)), val_fps[j]))
                pseq = model.decode_greedy(torch.randn(256, z_dim, device=device))
                psmis = [tokens_to_smiles(pseq[j].cpu().tolist(), vocab) for j in range(256)]
                pvalid = [s for s in psmis if s is not None]
                rec = {
                    "epoch": ep,
                    "ce": round(tot_ce / nb, 4),
                    "kl": round(tot_kl / nb, 4),
                    "val_exact": round(exact / 256, 4),
                    "val_tan": round(float(np.mean(tans)), 4),
                    "noisy_tan_025": round(float(np.mean(ntans)), 4),
                    "prior_valid": round(len(pvalid) / 256, 4),
                    "prior_uniq": round(len(set(pvalid)) / max(len(pvalid), 1), 4),
                    "prior_qed": round(float(np.mean([QED.qed(Chem.MolFromSmiles(s)) for s in pvalid])), 4),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                history.append(rec)
                print(json.dumps(rec), flush=True)
                score = 0.40 * rec["val_tan"] + 0.40 * rec["noisy_tan_025"] + 0.20 * rec["val_exact"]
                if score > best_score and ep >= 8:
                    best_score = score
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "vocab": vocab,
                            "max_len": max_len,
                            "emb_dim": 160,
                            "hid_dim": hid_dim,
                            "z_dim": z_dim,
                            "metrics": rec,
                        },
                        ROOT / "models" / "selfies_vae_z256_denoise.pt",
                    )

    (ROOT / "results" / "selfies_vae_z256_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Done in {time.time()-t0:.1f}s, best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
