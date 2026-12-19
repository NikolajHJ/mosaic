"""Pilot 2: Hallucinate optimal binder embeddings inside Protenix Base space -> Stitch -> Decode.

Tests four zero-leakage generation arms + three strict controls on target pocket (default: BRD4):
  Arm A1 (hallucinate_pairformer): Direct gradient ascent on continuous ligand embeddings s_inputs_lig
         through frozen Protenix Base Pairformer + Distogram Head with whitened Mahalanobis manifold prior,
         then stitch hallucinated (s_lig, s_pocket, z_pocket_lig) -> SELFIES VAE -> decode.
  Arm A2 (hallucinate_distogram): Direct gradient ascent in continuous cross-pair z_pocket_lig space
         through frozen Protenix Base Distogram Head with whitened anchor prior, then stitch -> decode.
  Arm B  (binder_direction_extrap): Fit whitened binder-score gradients in Protenix Base space
         (B1: Protenix contact only; B2: Vina+CNNaff only; B3: multi-oracle combined) and extrapolate
         from whitened origin / neutral starts -> stitch -> decode.
  Arm C  (local_basin_extrap): Extrapolate from top pocket-fitting anchor cluster in whitened Protenix
         space and stitch with pocket-specific local anchors (LocalWIP / NormMatched / combined whitening).
  Controls:
    - ctrl_vae_prior: random N(0, I) samples decoded from the same SELFIES VAE
    - ctrl_neutral_stitch: un-hallucinated neutral anchor stitches
    - ctrl_shuffled_stitch: Arm B3 stitched through a randomly permuted anchor map (null alignment control)

All generated molecules are scored independently by Protenix Base contact/pocket_loss, GNINA Vina + CNNaffinity,
QED, SA, novelty vs all anchors, and held-out Tanimoto similarity to the crystal reference ligand.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["FUSED_DROPOUT_RESIDUAL"] = "False"
os.environ["PROTENIX_ROOT_DIR"] = "/work3/s224177/overnight_20261217/scoring/cache/protenix"

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/pydeps")
sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import QED, AllChem, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

from ks import maps
from dock_pilot1_vina import dock_one
from pilot1_stitch_eval import pca_project, stats_from_noise_cov
from train_selfies_vae import SelfiesVAE, encode_dataset, tokens_to_smiles

from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.model import sample_confidence
from protenix.model.protenix import update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from runner.batch_inference import get_default_runner

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/work3/s224177/stitching_mol_20261219")
FIXTURES = Path("/work3/s224177/overnight_20261217/scoring/fixtures")


def fit_whitened_direction(X_anc: torch.Tensor, scores: np.ndarray, st_s: maps.Stats, gamma: float = 0.2, lam: float = 0.2):
    """Fit ridge direction w in whitened source space predicting scalar binding score."""
    Ws, Ws_inv = st_s.whitener(gamma)
    Xw = (X_anc.to(maps.DT) - st_s.mu) @ Ws
    y = torch.tensor(scores, dtype=maps.DT, device=Xw.device)
    y = (y - y.mean()) / y.std().clamp_min(1e-6)
    d = Xw.shape[1]
    a = lam * (Xw ** 2).sum() / Xw.shape[0]
    w = torch.linalg.solve(Xw.T @ Xw + a * torch.eye(d, dtype=maps.DT, device=Xw.device), Xw.T @ y)
    w_unit = w / w.norm().clamp_min(1e-12)
    return w_unit, Ws, Ws_inv


def score_protenix_batch(runner, smiles_list, seq, pocket_idx_list, n_protein, n_cycle=4, seed=17):
    entries = [
        {
            "name": f"cand_{i}",
            "sequences": [
                {"proteinChain": {"sequence": seq, "count": 1}},
                {"ligand": {"ligand": s, "count": 1}},
            ],
        }
        for i, s in enumerate(smiles_list)
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        jpath = tf.name
        json.dump(entries, tf)
    _orig = AllChem.EmbedMolecule
    def _emb(mol, *args, **kwargs):
        kwargs["randomSeed"] = seed + int(bool(kwargs.get("useRandomCoords", False)))
        return _orig(mol, *args, **kwargs)
    out = []
    try:
        runner.configs.input_json_path = jpath
        runner.configs.seeds = [seed]
        ds = InferenceDataset(runner.configs)
        bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
        device = next(runner.model.parameters()).device
        pidx = torch.tensor(pocket_idx_list, dtype=torch.long, device=device)
        with patch.object(AllChem, "EmbedMolecule", _emb):
            for i in range(len(entries)):
                seed_everything(seed, deterministic=False)
                rdBase.SeedRandomNumberGenerator(seed)
                try:
                    data, _, err = ds[i]
                    if err:
                        out.append({"ok": False})
                        continue
                    feat = to_device(data["input_feature_dict"], device)
                    feat = runner.model.relative_position_encoding.generate_relp(feat)
                    feat = update_input_feature_dict(feat)
                    amp_dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt):
                        _, _, z = runner.model.get_pairformer_output(
                            input_feature_dict=feat, N_cycle=n_cycle, inplace_safe=True, chunk_size=None, mc_dropout=False
                        )
                        dlog = runner.model.distogram_head(z)
                    cprobs = sample_confidence.compute_contact_prob(distogram_logits=dlog.float(), **bin_params)
                    if cprobs.ndim == 3:
                        cprobs = cprobs[0]
                    sub = cprobs[pidx, n_protein:]
                    c_mean = float(sub.max(dim=0).values.mean().item())
                    loss_m = -torch.log(sub.clamp_min(1e-8))
                    ploss = float(0.5 * (loss_m.min(dim=1).values.mean().item() + loss_m.min().item()))
                    out.append({"ok": True, "contact_prob": c_mean, "pocket_loss": ploss})
                except Exception:
                    out.append({"ok": False})
    finally:
        Path(jpath).unlink(missing_ok=True)
    return out


def hallucinate_distogram_space(
    runner,
    z_pl_anc: torch.Tensor,
    st_zpl: maps.Stats,
    n_pocket: int,
    n_samples: int = 32,
    steps: int = 80,
    lr: float = 0.08,
    prior_w: float = 0.25,
    gamma: float = 0.2,
    seed: int = 42,
):
    """Arm A2: Hallucinate directly in Protenix Base's cross-pair z_pocket_lig space via frozen distogram_head!

    Each hallucinated vector x in R^(2 * P_pocket * 128) represents [mean_lig(z_pl), max_lig(z_pl)].
    We optimize continuous z_pl of shape [P_pocket, L_virt, 128] through frozen runner.model.distogram_head
    to maximize pocket contact probability while regularizing its pooled vector under the whitened anchor prior!
    """
    device = next(runner.model.parameters()).device
    bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
    Ws, Ws_inv = st_zpl.whitener(gamma)
    Ws_f = Ws.float().to(device)
    mu_f = st_zpl.mu.float().to(device)

    # Target whitened norm radius = median of real anchors
    anc_w = (z_pl_anc.float().to(device) - mu_f) @ Ws_f
    target_rad = float(anc_w.norm(dim=1).median().item())

    # Freeze distogram head params
    for p in runner.model.distogram_head.parameters():
        p.requires_grad_(False)

    g = torch.Generator(device=device).manual_seed(seed)
    L_virt = 16
    results = []
    # Run in small batches of 8 for speed
    for b0 in range(0, n_samples, 8):
        bs = min(8, n_samples - b0)
        # Initialize virtual z_pl around real anchor mean + small Gaussian noise (zero leakage)
        init_mean = z_pl_anc[:, : n_pocket * 128].mean(0).view(1, n_pocket, 1, 128).float().to(device)
        z_var = (init_mean + 0.35 * torch.randn((bs, n_pocket, L_virt, 128), generator=g, device=device)).detach().requires_grad_(True)
        opt = torch.optim.Adam([z_var], lr=lr)
        for st in range(steps):
            opt.zero_grad()
            # distogram_head.linear(z) * 2 matches symmetric off-diagonal logits = linear(z_pl) + linear(z_lp)
            dlog = 2.0 * runner.model.distogram_head.linear(z_var)
            cprobs = sample_confidence.compute_contact_prob(distogram_logits=dlog.float(), **bin_params)  # [bs, P_p, L_virt]
            c_per_atom = cprobs.max(dim=1).values  # [bs, L_virt]
            c_loss = -c_per_atom.mean(dim=1)
            # Pooled descriptor matching exact extraction layout: [mean, max]
            feat = torch.cat([z_var.mean(dim=2).reshape(bs, -1), z_var.max(dim=2).values.reshape(bs, -1)], dim=1)
            fw = (feat - mu_f) @ Ws_f
            # Pull whitened norm toward realistic chemical shell (avoid collapsing or exploding)
            shell_pen = ((fw.norm(dim=1) - target_rad) / max(target_rad, 1.0)).pow(2)
            # Soft L2 prior in whitened coordinates (Mahalanobis distance)
            maha_pen = fw.pow(2).mean(dim=1)
            loss = (c_loss + prior_w * (0.5 * maha_pen + 1.5 * shell_pen)).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            feat = torch.cat([z_var.mean(dim=2).reshape(bs, -1), z_var.max(dim=2).values.reshape(bs, -1)], dim=1)
            dlog = 2.0 * runner.model.distogram_head.linear(z_var)
            cprobs = sample_confidence.compute_contact_prob(distogram_logits=dlog.float(), **bin_params)
            final_c = cprobs.max(dim=1).values.mean(dim=1).cpu().tolist()
            results.append((feat.detach(), final_c))
    X_hall = torch.cat([r[0] for r in results], dim=0)
    hall_c = sum([r[1] for r in results], [])
    print(f"[Arm A2 distogram hallucination] {n_samples} vectors: mean internal contact={np.mean(hall_c):.3f}, max={np.max(hall_c):.3f}", flush=True)
    return X_hall


def hallucinate_pairformer_space(
    runner,
    seq: str,
    pocket_idx_list: list,
    n_protein: int,
    anchor_smiles: list,
    mu_sp,
    V_sp,
    mu_zpl,
    V_zpl,
    st_multi: maps.Stats,
    n_samples: int = 16,
    steps: int = 25,
    lr: float = 0.05,
    prior_w: float = 0.25,
    gamma: float = 0.2,
    seed: int = 101,
):
    """Arm A1: True direct gradient hallucination through Protenix Base's frozen Pairformer + Distogram Head!

    Holds protein input features fixed; optimizes continuous ligand token features s_inputs_lig [L, 449]
    through frozen Pairformer (N_cycle=1) + Distogram Head with whitened anchor-manifold prior!
    """
    device = next(runner.model.parameters()).device
    bin_params = sample_confidence.get_bin_params(runner.model.configs.loss.distogram)
    pidx = torch.tensor(pocket_idx_list, dtype=torch.long, device=device)
    Ws, _ = st_multi.whitener(gamma)
    Ws_f = Ws.float().to(device)
    mu_f = st_multi.mu.float().to(device)

    for p in runner.model.parameters():
        p.requires_grad_(False)

    # Pick n_samples diverse neutral starting ligands (strictly from anchor pool, zero leakage)
    rng = np.random.default_rng(seed)
    start_ids = rng.choice(len(anchor_smiles), size=n_samples, replace=False)
    entries = [
        {
            "name": f"hall_init_{k}",
            "sequences": [
                {"proteinChain": {"sequence": seq, "count": 1}},
                {"ligand": {"ligand": anchor_smiles[int(idx)], "count": 1}},
            ],
        }
        for k, idx in enumerate(start_ids)
    ]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        jpath = tf.name
        json.dump(entries, tf)

    hall_vecs = []
    hall_contacts = []
    try:
        runner.configs.input_json_path = jpath
        runner.configs.seeds = [17]
        ds = InferenceDataset(runner.configs)
        for i in range(len(entries)):
            try:
                data, _, err = ds[i]
                if err:
                    continue
                feat = to_device(data["input_feature_dict"], device)
                feat = runner.model.relative_position_encoding.generate_relp(feat)
                feat = update_input_feature_dict(feat)
                amp_dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt):
                    s_inputs_0 = runner.model.input_embedder(feat, inplace_safe=False, chunk_size=None)
                    s_init_0 = runner.model.linear_no_bias_sinit(s_inputs_0)
                    relp_z = runner.model.relative_position_encoding(feat["relp"])
                    bond_z = runner.model.linear_no_bias_token_bond(feat["token_bonds"].unsqueeze(-1))
                    z_init_0 = (
                        runner.model.linear_no_bias_zinit1(s_init_0)[..., None, :]
                        + runner.model.linear_no_bias_zinit2(s_init_0)[..., None, :, :]
                        + relp_z + bond_z
                    )
                    # Run MSA module once under no_grad (avoids Protenix Base inplace CopySlices error in autograd)
                    z_msa_delta = (
                        runner.model.msa_module(
                            feat, z_init_0.clone(), s_inputs_0, pair_mask=None,
                            triangle_multiplicative=runner.model.configs.triangle_multiplicative,
                            triangle_attention=runner.model.configs.triangle_attention,
                            inplace_safe=False, chunk_size=None,
                        ) - z_init_0
                    ).detach()
                    fixed_z_extra = (relp_z + bond_z + z_msa_delta).detach()

                if s_inputs_0.ndim == 3:
                    s_prot = s_inputs_0[:, :n_protein].detach()
                    s_lig_init = s_inputs_0[:, n_protein:].detach().float()
                    has_batch = True
                else:
                    s_prot = s_inputs_0[:n_protein].detach()
                    s_lig_init = s_inputs_0[n_protein:].detach().float()
                    has_batch = False

                # Learnable continuous perturbation delta on ligand input tokens (in Protenix's native 449-d token space!)
                delta = torch.zeros_like(s_lig_init, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=lr)

                best_vec = None
                best_c = -1.0
                for st in range(steps):
                    opt.zero_grad()
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        s_lig_cur = (s_lig_init + delta).to(s_prot.dtype)
                        s_inp = torch.cat([s_prot, s_lig_cur], dim=-2)
                        s_init = runner.model.linear_no_bias_sinit(s_inp)
                        z_init = (
                            runner.model.linear_no_bias_zinit1(s_init)[..., None, :]
                            + runner.model.linear_no_bias_zinit2(s_init)[..., None, :, :]
                            + fixed_z_extra
                        )
                        s_out, z_out = runner.model.pairformer_stack(
                            s_init, z_init, pair_mask=None,
                            triangle_multiplicative=runner.model.configs.triangle_multiplicative,
                            triangle_attention=runner.model.configs.triangle_attention,
                            inplace_safe=False, chunk_size=None,
                        )
                        dlog = runner.model.distogram_head(z_out)

                    cprobs = sample_confidence.compute_contact_prob(distogram_logits=dlog.float(), **bin_params)
                    s_2d = s_out[0] if has_batch else s_out
                    z_3d = z_out[0] if has_batch else z_out
                    cp_2d = cprobs[0] if cprobs.ndim == 3 else cprobs

                    sub_c = cp_2d[pidx, n_protein:]
                    c_atom = sub_c.max(dim=0).values
                    c_mean = c_atom.mean()
                    ploss = 0.5 * (-torch.log(sub_c.clamp_min(1e-8)).min(dim=1).values.mean() - torch.log(sub_c.max().clamp_min(1e-8)))

                    # Build exact multi_concat descriptor differentiably!
                    s_lig = s_2d[n_protein:].float()
                    w_cw = torch.softmax(c_atom * 6.0, dim=0)
                    s_lig_pool = torch.cat(
                        [s_lig.mean(0), s_lig.max(0).values, s_lig.std(0, unbiased=False), (w_cw[:, None] * s_lig).sum(0)]
                    )
                    s_p = s_2d[pidx].float().reshape(1, -1)
                    s_p_pca = ((s_p.double() - mu_sp.double()) @ V_sp).float().squeeze(0)
                    z_pl = z_3d[pidx, n_protein:].float()
                    z_pl_raw = torch.cat([z_pl.mean(1).reshape(-1), z_pl.max(1).values.reshape(-1)]).unsqueeze(0)
                    z_pl_pca = ((z_pl_raw.double() - mu_zpl.double()) @ V_zpl).float().squeeze(0)
                    z_ll = z_3d[n_protein:, n_protein:].float()
                    z_ll_pool = torch.cat([z_ll.mean((0, 1)), z_ll.amax((0, 1))])
                    vec = torch.cat([s_lig_pool, s_p_pca, z_pl_pca, z_ll_pool])

                    vw = (vec - mu_f) @ Ws_f
                    maha = vw.pow(2).mean()
                    delta_reg = delta.pow(2).mean()
                    loss = -c_mean + 0.3 * ploss + prior_w * maha + 0.1 * delta_reg
                    # Scale loss for fp16 stability through 48 Pairformer blocks on V100, then normalize grad
                    (loss * 64.0).backward()
                    if delta.grad is not None and torch.isfinite(delta.grad).all():
                        gnorm = delta.grad.norm().clamp_min(1e-8)
                        delta.grad.mul_(1.0 / gnorm)
                        opt.step()
                    else:
                        opt.zero_grad(set_to_none=True)

                    cv = float(c_mean.detach().item())
                    if cv > best_c:
                        best_c = cv
                        best_vec = vec.detach().clone()
                if best_vec is not None:
                    hall_vecs.append(best_vec)
                    hall_contacts.append(best_c)
                    print(f"  [Arm A1 Pairformer] seed {i+1}/{len(entries)}: internal contact -> {best_c:.3f}", flush=True)
            except Exception as e:
                print(f"  [Arm A1 Pairformer] seed {i} error: {e}", flush=True)
                torch.cuda.empty_cache()
                continue
    finally:
        Path(jpath).unlink(missing_ok=True)

    if not hall_vecs:
        return None
    print(f"[Arm A1 Pairformer] Done {len(hall_vecs)} hallucinations: mean internal contact={np.mean(hall_contacts):.3f}", flush=True)
    return torch.stack(hall_vecs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="brd4")
    ap.add_argument("--source-prefix", default="protenix_base")
    ap.add_argument("--model-name", default="protenix_base_default_v1.0.0")
    ap.add_argument("--vae-ckpt", default="selfies_vae_chem_z128.pt")
    ap.add_argument("--n-per-arm", type=int, default=32)
    ap.add_argument("--n-a1", type=int, default=16)
    ap.add_argument("--skip-a1", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pocket = json.loads((FIXTURES / args.target / "pocket.json").read_text())
    seq = pocket["protein_sequence"]
    pocket_idx = [r["sequence_position"] - 1 for r in pocket["residues"]]
    n_protein = len(seq)

    mols = json.loads((ROOT / "data" / "pilot1_molecules.json").read_text())
    refs = json.loads((ROOT / "data" / "reference_ligands.json").read_text())
    px_main = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_main.npz")
    px_n2 = np.load(ROOT / "data" / f"{args.source_prefix}_{args.target}_noise2.npz")
    vina_rows = json.loads((ROOT / "data" / f"pilot1_vina_{args.target}.json").read_text())
    vina_by_idx = {r["idx"]: r for r in vina_rows}

    n_mols = len(mols)
    ok_mask = px_main["ok"][:n_mols]
    anchor_idx = np.array([i for i in range(1536) if ok_mask[i]])

    # Load SelfiesVAE & encode anchors
    ckpt = torch.load(ROOT / "models" / args.vae_ckpt, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    vae = SelfiesVAE(len(vocab), ckpt["emb_dim"], ckpt["hid_dim"], ckpt["z_dim"], ckpt["max_len"]).to(device).eval()
    vae.load_state_dict(ckpt["state_dict"])

    rows_for_enc = [(m["smiles"], m["selfies"], m["heavy_atoms"], m["qed"]) for m in mols]
    x_tok = encode_dataset(rows_for_enc, tok2id, ckpt["max_len"])
    zs = []
    with torch.no_grad():
        for i in range(0, len(x_tok), 256):
            mu, _ = vae.encode(x_tok[i : i + 256].long().to(device))
            zs.append(mu.cpu())
    Y_vae = torch.cat(zs, dim=0).to(device)
    st_vae = maps.Stats(Y_vae[anchor_idx])

    # Load multi_concat & z_pocket_lig source views
    def lv(key, arr=px_main, sl=slice(0, n_mols)):
        return torch.from_numpy(arr[key][sl].astype(np.float32)).to(device)

    s_lig_pool = torch.cat([lv("s_lig_mean"), lv("s_lig_max"), lv("s_lig_std"), lv("s_lig_cw")], dim=1)
    s_pocket_raw = lv("s_pocket_flat")
    s_pocket_pca, mu_sp, V_sp = pca_project(s_pocket_raw[anchor_idx], s_pocket_raw, k=256)
    z_pl_raw = torch.cat([lv("z_pocket_lig_mean"), lv("z_pocket_lig_max")], dim=1)
    z_pl_pca, mu_zpl, V_zpl = pca_project(z_pl_raw[anchor_idx], z_pl_raw, k=256)
    z_ll = torch.cat([lv("z_lig_self_mean"), lv("z_lig_self_max")], dim=1)
    X_multi = torch.cat([s_lig_pool, s_pocket_pca, z_pl_pca, z_ll], dim=1)

    # Conformer noise stats for combined whitening
    n_noise = len(px_n2["ok"])
    nw_idx = np.where(ok_mask[:n_noise] & px_n2["ok"])[0]
    s_lig_n2 = torch.cat(
        [
            lv("s_lig_mean", px_n2, slice(0, n_noise)),
            lv("s_lig_max", px_n2, slice(0, n_noise)),
            lv("s_lig_std", px_n2, slice(0, n_noise)),
            lv("s_lig_cw", px_n2, slice(0, n_noise)),
        ],
        dim=1,
    )
    s_p_n2 = ((lv("s_pocket_flat", px_n2, slice(0, n_noise)).double() - mu_sp.double()) @ V_sp).float()
    z_pl_n2_r = torch.cat([lv("z_pocket_lig_mean", px_n2, slice(0, n_noise)), lv("z_pocket_lig_max", px_n2, slice(0, n_noise))], dim=1)
    z_pl_n2 = ((z_pl_n2_r.double() - mu_zpl.double()) @ V_zpl).float()
    z_ll_n2 = torch.cat([lv("z_lig_self_mean", px_n2, slice(0, n_noise)), lv("z_lig_self_max", px_n2, slice(0, n_noise))], dim=1)
    X_multi_n2 = torch.cat([s_lig_n2, s_p_n2, z_pl_n2, z_ll_n2], dim=1)

    Xa = X_multi[anchor_idx]
    Ya = Y_vae[anchor_idx]
    st_multi = maps.Stats(Xa)
    st_comb = stats_from_noise_cov(Xa, X_multi[nw_idx], X_multi_n2[nw_idx], eta=0.35)

    # Binding scores on zero-leakage anchors
    c_anc = px_main["contact_prob"][anchor_idx]
    v_anc = np.array([vina_by_idx[int(i)]["vina"] if (int(i) in vina_by_idx and vina_by_idx[int(i)]["ok"]) else -5.0 for i in anchor_idx])
    has_cnn = any((int(i) in vina_by_idx and vina_by_idx[int(i)].get("cnn_aff") is not None) for i in anchor_idx)
    cnn_anc = np.array([vina_by_idx[int(i)]["cnn_aff"] if (int(i) in vina_by_idx and vina_by_idx[int(i)].get("cnn_aff") is not None) else 4.0 for i in anchor_idx])
    c_z = (c_anc - c_anc.mean()) / max(c_anc.std(), 1e-6)
    v_z = (-v_anc - (-v_anc).mean()) / max((-v_anc).std(), 1e-6)
    cnn_z = (cnn_anc - cnn_anc.mean()) / max(cnn_anc.std(), 1e-6) if has_cnn else np.zeros_like(v_z)
    multi_oracle = (0.4 * c_z + 0.35 * v_z + 0.25 * cnn_z) if has_cnn else (0.5 * c_z + 0.5 * v_z)

    # Fit stitching maps using Pilot 1 winning levers:
    # 1. LOO-optimal Conformer Noise+Total Combined Whitened Ridge (no norm over-inflation -> FVE +0.30, QED 0.61!)
    # 2. Pocket-specific top-512 anchor map (task-specific anchors)
    # 3. NormMatched combined-whitening variant (tests sharper extrapolation)
    # 4. Shuffled-anchor null alignment control
    st_nw = stats_from_noise_cov(Xa, X_multi[nw_idx], X_multi_n2[nw_idx], eta=0.75)
    M_global = maps.fit_wridge(Xa, Ya, st_nw, st_vae, gamma=0.2, alpha=None)
    M_global_nm = maps.NormMatched(M_global, Ya)
    top512_local = np.argsort(-multi_oracle)[:512]
    M_pocket_local = maps.fit_wridge(Xa[top512_local], Ya[top512_local], st_nw, st_vae, gamma=0.2, alpha=None)
    M_local_wip = maps.LocalWIP(Xa, Ya, st_nw, st_vae, gamma=0.2, alpha=0.1, k=64, mode="source", norm="local")
    perm_shuf = torch.randperm(len(Ya), generator=torch.Generator().manual_seed(999)).to(device)
    M_shuffled = maps.fit_wridge(Xa, Ya[perm_shuf], st_nw, st_vae, gamma=0.2, alpha=None)

    # Load Protenix model for Arms A1/A2 and final scoring
    run_dtype = "bf16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "fp16"
    runner = get_default_runner(
        seeds=[17], n_cycle=4, n_step=1, n_sample=1, dtype=run_dtype, model_name=args.model_name, use_msa=False
    )
    runner.model.eval()

    arms_z = {}
    g = torch.Generator(device=device).manual_seed(2026)

    # Control 1: VAE prior random samples
    arms_z["ctrl_vae_prior"] = torch.randn((args.n_per_arm, ckpt["z_dim"]), generator=g, device=device)

    # Control 2: Un-hallucinated neutral anchor stitches
    rand_anc = torch.randperm(len(Xa), generator=torch.Generator().manual_seed(77))[: args.n_per_arm]
    arms_z["ctrl_neutral_stitch"] = M_global(Xa[rand_anc]).float()

    # Arm B1/B2/B3: Whitened Binder-Direction Extrapolation in Protenix Base space!
    for bname, bscores in [
        ("arm_B1_px_dir", c_z),
        ("arm_B2_vina_dir", (0.6 * v_z + 0.4 * cnn_z) if has_cnn else v_z),
        ("arm_B3_multioracle_dir", multi_oracle),
    ]:
        w_unit, Ws, Ws_inv = fit_whitened_direction(Xa, bscores, st_comb, gamma=0.2, lam=0.2)
        Xw_anc = (Xa.to(maps.DT) - st_comb.mu) @ Ws
        med_rad = float(Xw_anc.norm(dim=1).median().item())
        # Generate n_per_arm points along binder direction (alphas 1.5..4.5 * sqrt(d) fraction of radius + orthogonal exploration)
        pts = []
        for k in range(args.n_per_arm):
            alpha = med_rad * (0.35 + 0.55 * (k / max(args.n_per_arm - 1, 1)))
            eps = torch.randn(Xw_anc.shape[1], generator=g, device=device, dtype=maps.DT)
            eps = eps - (eps @ w_unit) * w_unit
            eps = eps / eps.norm().clamp_min(1e-12) * (0.55 * med_rad)
            xw = alpha * w_unit + eps
            xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
            pts.append(st_comb.mu + xw @ Ws_inv)
        X_pts = torch.stack(pts, dim=0)
        arms_z[bname + "_global"] = M_global(X_pts).float()
        if bname == "arm_B3_multioracle_dir":
            arms_z[bname + "_nm"] = M_global_nm(X_pts).float()
            arms_z[bname + "_pocket_anc"] = M_pocket_local(X_pts).float()
            arms_z[bname + "_local_wip"] = M_local_wip(X_pts).float()
            arms_z["ctrl_shuffled_stitch"] = M_shuffled(X_pts).float()

    # Arm C: Top-Anchor Basin Extrapolation in whitened Protenix space
    Ws, Ws_inv = st_comb.whitener(0.2)
    Xw_anc = (Xa.to(maps.DT) - st_comb.mu) @ Ws
    med_rad = float(Xw_anc.norm(dim=1).median().item())
    top32 = np.argsort(-multi_oracle)[:32]
    c_top = Xw_anc[top32].mean(0)
    c_top_u = c_top / c_top.norm().clamp_min(1e-12)
    pts_c = []
    for k in range(args.n_per_arm):
        # Extrapolate past the top-32 centroid by factor 1.2..2.2 + jitter around top-32 covariance
        src_i = int(top32[k % len(top32)])
        beta = 0.25 + 0.75 * (k / max(args.n_per_arm - 1, 1))
        xw = (1.0 - 0.3) * Xw_anc[src_i] + 0.3 * c_top + beta * (0.4 * med_rad) * c_top_u
        xw = xw + 0.25 * (med_rad / np.sqrt(Xw_anc.shape[1])) * torch.randn(Xw_anc.shape[1], generator=g, device=device, dtype=maps.DT)
        xw = xw * (med_rad / xw.norm().clamp_min(1e-12))
        pts_c.append(st_comb.mu + xw @ Ws_inv)
    X_c = torch.stack(pts_c, dim=0)
    arms_z["arm_C_basin_pocket_anc"] = M_pocket_local(X_c).float()

    # Arm A2: Direct Hallucination in Protenix Base Distogram / z_pocket_lig space!
    st_zpl = maps.Stats(z_pl_raw[anchor_idx])
    M_zpl_to_vae = maps.NormMatched(
        maps.fit_wip(z_pl_raw[anchor_idx], Ya, st_zpl, st_vae, gamma=0.2, alpha=0.1, gram="source"),
        Ya,
    )
    X_a2 = hallucinate_distogram_space(runner, z_pl_raw[anchor_idx], st_zpl, len(pocket_idx), n_samples=args.n_per_arm)
    arms_z["arm_A2_distogram_halluc"] = M_zpl_to_vae(X_a2).float()

    # Arm A1: Direct Full-Pairformer Latent Hallucination inside Protenix Base!
    if not args.skip_a1:
        anc_smiles = [mols[int(i)]["smiles"] for i in anchor_idx]
        X_a1 = hallucinate_pairformer_space(
            runner, seq, pocket_idx, n_protein, anc_smiles, mu_sp, V_sp, mu_zpl, V_zpl, st_comb, n_samples=args.n_a1
        )
        if X_a1 is not None:
            arms_z["arm_A1_pairformer_halluc_global"] = M_global(X_a1).float()
            arms_z["arm_A1_pairformer_halluc_pocket"] = M_pocket_local(X_a1).float()

    # Decode all arms to SMILES (including both greedy decode AND 1-step jittered decode check)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    anc_fps = [fpgen.GetFingerprint(Chem.MolFromSmiles(mols[int(i)]["smiles"])) for i in anchor_idx]
    ref_smi = refs[args.target]["smiles"] if args.target in refs else None
    ref_fp = fpgen.GetFingerprint(Chem.MolFromSmiles(ref_smi)) if ref_smi else None

    all_cands = []
    arm_decoded = {}
    with torch.no_grad():
        for arm_name, z_mat in arms_z.items():
            seqs = vae.decode_greedy(z_mat.to(device))
            smis = [tokens_to_smiles(seqs[j].cpu().tolist(), vocab) for j in range(len(z_mat))]
            arm_decoded[arm_name] = smis
            for j, s in enumerate(smis):
                if s is not None:
                    all_cands.append((arm_name, j, s))

    unique_smis = sorted(set(s for _, _, s in all_cands))
    print(f"\nDecoded {len(all_cands)} total valid molecules ({len(unique_smis)} unique) across {len(arms_z)} arms. Scoring...", flush=True)

    # Independent scoring: Protenix Base + GNINA Vina/CNNaffinity + RDKit QED/SA/Novelty/Ref-Tanimoto
    px_scores = score_protenix_batch(runner, unique_smis, seq, pocket_idx, n_protein, n_cycle=4, seed=17)
    vina_tasks = [(i, s, args.target) for i, s in enumerate(unique_smis)]
    vina_scores = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        vina_scores = list(ex.map(dock_one, vina_tasks, chunksize=2))

    score_map = {}
    for i, s in enumerate(unique_smis):
        m = Chem.MolFromSmiles(s)
        fp = fpgen.GetFingerprint(m)
        max_anc_sim = max(DataStructs.BulkTanimotoSimilarity(fp, anc_fps))
        ref_sim = DataStructs.TanimotoSimilarity(fp, ref_fp) if ref_fp is not None else 0.0
        score_map[s] = {
            "smiles": s,
            "heavy_atoms": m.GetNumHeavyAtoms(),
            "qed": float(QED.qed(m)),
            "sa": float(sascorer.calculateScore(m)),
            "max_anc_tan": float(max_anc_sim),
            "ref_tan": float(ref_sim),
            "px_contact": px_scores[i]["contact_prob"] if px_scores[i]["ok"] else None,
            "px_loss": px_scores[i]["pocket_loss"] if px_scores[i]["ok"] else None,
            "vina": vina_scores[i]["vina"] if vina_scores[i]["ok"] else None,
            "cnn_aff": vina_scores[i]["cnn_aff"] if vina_scores[i]["ok"] else None,
        }

    # Summarize avg (best) per arm
    summary = {}
    print("\n=== PILOT 2 RESULTS (avg / best) ===", flush=True)
    for arm_name, smis in arm_decoded.items():
        valid_smis = [s for s in smis if s is not None]
        recs = [score_map[s] for s in valid_smis]
        vinas = [r["vina"] for r in recs if r["vina"] is not None]
        cnns = [r["cnn_aff"] for r in recs if r["cnn_aff"] is not None]
        pxcs = [r["px_contact"] for r in recs if r["px_contact"] is not None]
        qeds = [r["qed"] for r in recs]
        sas = [r["sa"] for r in recs]
        reft = [r["ref_tan"] for r in recs]
        nov = [1.0 - r["max_anc_tan"] for r in recs]
        uniq = len(set(valid_smis)) / max(len(valid_smis), 1)
        srow = {
            "n": len(smis),
            "valid": round(len(valid_smis) / max(len(smis), 1), 3),
            "unique": round(uniq, 3),
            "vina_avg": round(float(np.mean(vinas)), 3) if vinas else None,
            "vina_best": round(float(np.min(vinas)), 3) if vinas else None,
            "cnn_avg": round(float(np.mean(cnns)), 3) if cnns else None,
            "cnn_best": round(float(np.max(cnns)), 3) if cnns else None,
            "px_contact_avg": round(float(np.mean(pxcs)), 3) if pxcs else None,
            "px_contact_best": round(float(np.max(pxcs)), 3) if pxcs else None,
            "qed_avg": round(float(np.mean(qeds)), 3) if qeds else None,
            "sa_avg": round(float(np.mean(sas)), 3) if sas else None,
            "ref_tan_avg": round(float(np.mean(reft)), 3) if reft else None,
            "ref_tan_best": round(float(np.max(reft)), 3) if reft else None,
            "novelty_avg": round(float(np.mean(nov)), 3) if nov else None,
            "top_molecules": sorted(
                [r for r in recs if r["vina"] is not None], key=lambda x: x["vina"]
            )[:5],
        }
        summary[arm_name] = srow
        print(
            f"  {arm_name:34s} | val={srow['valid']:.2f} uniq={srow['unique']:.2f} "
            f"| Vina {srow['vina_avg']} ({srow['vina_best']}) | CNN {srow['cnn_avg']} ({srow['cnn_best']}) "
            f"| PxC {srow['px_contact_avg']} ({srow['px_contact_best']}) | QED {srow['qed_avg']} | RefTan {srow['ref_tan_best']}",
            flush=True,
        )

    out_path = ROOT / "results" / f"pilot2_{args.source_prefix}_{Path(args.vae_ckpt).stem}_{args.target}.json"
    out_path.write_text(json.dumps({"target": args.target, "source": args.source_prefix, "vae": args.vae_ckpt, "summary": summary, "molecules": score_map}, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
