#!/usr/bin/env python3
"""Exploratory Folding-Agnostic Unpaired Manifold Prior (Rectified Flow on COATI Y_space).

Trained ONCE strictly on unpaired drug-like COATI embeddings (zero protein data, zero folding data).
Automatically adapts to any generator's active variance subspace via smooth `var_keep=0.999` (no hard
dimension cutoff). At inference, guides the ODE with exact analytical training-free `KneeCCA`
Bayes-Kalman likelihood updates (zero backprop through the flow, zero external bank, zero softmax).

Usage:
  1. Train once (~2 min on RTX 4080):
     python v2_unpaired_coati_flow.py --bank-pt coati_unpaired_50k.pt --out-pt coati_unpaired_flow.pt
  2. Inference inside UnifiedStitchModel (`decode_mode="flow_kalman"`):
     Load checkpoint and call `sample_kalman_guided(kcca, X_q, ...)`.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn


class SinTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=t.dtype))
        ang = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ResMLPBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class UnpairedVelocityMLP(nn.Module):
    """Tiny residual Rectified Flow velocity network v_theta(y_t, t) in whitened generator PCA coords."""

    def __init__(self, d_act: int, hidden: int = 512, n_blocks: int = 4, t_dim: int = 64):
        super().__init__()
        self.d_act = d_act
        self.t_emb = SinTimeEmb(t_dim)
        self.in_proj = nn.Linear(d_act + t_dim, hidden)
        self.blocks = nn.ModuleList([ResMLPBlock(hidden) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, d_act)

    def forward(self, y_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([y_t, self.t_emb(t)], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h))


class UnpairedCOATIFlow:
    """Wrapper holding generator PCA basis + trained Rectified Flow velocity MLP for zero-shot guidance."""

    def __init__(self, ckpt: dict, device: torch.device | str = "cpu"):
        dev = torch.device(device)
        self.device = dev
        self.d_act = int(ckpt["d_act"])
        self.mu_raw = ckpt["mu_raw"].float().to(dev)          # [d_raw]
        self.V_act = ckpt["V_act"].float().to(dev)            # [d_raw, d_act] orthonormal
        self.std_act = ckpt["std_act"].float().to(dev)        # [d_act]
        self.r0_shell = float(ckpt["r0_shell"])
        self.net = UnpairedVelocityMLP(
            d_act=self.d_act,
            hidden=int(ckpt["hidden"]),
            n_blocks=int(ckpt["n_blocks"]),
        ).to(dev)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

    def to(self, device: torch.device | str) -> "UnpairedCOATIFlow":
        dev = torch.device(device)
        self.device = dev
        self.mu_raw = self.mu_raw.to(dev)
        self.V_act = self.V_act.to(dev)
        self.std_act = self.std_act.to(dev)
        self.net = self.net.to(dev)
        return self

    def raw_to_flow(self, Z_raw: torch.Tensor) -> torch.Tensor:
        return ((Z_raw.to(self.device).float() - self.mu_raw[None, :]) @ self.V_act) / self.std_act[None, :]

    def flow_to_raw(self, y_flow: torch.Tensor) -> torch.Tensor:
        return (y_flow.to(self.device).float() * self.std_act[None, :]) @ self.V_act.T + self.mu_raw[None, :]

    @torch.no_grad()
    def sample_kalman_guided(
        self,
        kcca,
        X_sp: torch.Tensor,
        n_steps: int = 24,
        guide_scale: float = 0.85,
        init_noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Sample from p_flow(Z) guided analytically by closed-form KneeCCA Bayes-Kalman likelihood!

        Zero backprop through the flow, zero bank, zero softmax, zero per-protein training.
        """
        dev = self.device
        B = int(X_sp.shape[0])
        mu_a = kcca.mu_a.float().to(dev)
        mu_b = kcca.mu_b.float().to(dev)
        P = kcca.P.to(dev)
        Q = kcca.Q.to(dev)
        r = kcca.r.to(dev)
        u_x = (X_sp.to(dev).float() - mu_a) @ P  # [B, m]

        # Exact linear maps between flow coords (d_act) and kcca Y_space coords (ky)
        # raw = mu_raw + (y_flow * std_act) @ V_act.T
        # y_sp = (raw / size_y - mean_y) @ axes_y
        # So y_flow -> y_sp is affine: y_sp = y_flow @ M_f2y + c_f2y, and y_sp -> y_flow is y_sp @ M_y2f + c_y2f
        ys = kcca.y_space
        sz_y = float(ys.size[0])
        ax_y = ys.axes.float().to(dev)                                   # [d_raw, ky]
        mn_y = ys.mean.float().to(dev)                                   # [d_raw]
        Vy_s = (ys.V.double() * ys.var.sqrt()[None, :]).float().to(dev) * sz_y  # [d_raw, ky]

        M_f2y = (self.std_act[:, None] * self.V_act.T) @ (ax_y / sz_y)   # [d_act, ky]
        c_f2y = (self.mu_raw / sz_y - mn_y) @ ax_y                       # [ky]
        M_y2f = (Vy_s.T @ self.V_act) / self.std_act[None, :]            # [ky, d_act]

        # Start from pure Gaussian prior in active flow space
        y_t = init_noise_scale * torch.randn((B, self.d_act), device=dev, dtype=torch.float32)
        dt = 1.0 / float(n_steps)
        for step in range(n_steps):
            t_val = float(step) / float(n_steps)
            t_vec = torch.full((B,), t_val, device=dev, dtype=torch.float32)
            v = self.net(y_t, t_vec)
            # Tweedie / straight-line clean endpoint prediction y1_hat
            rem = max(1.0 - t_val, 0.08)
            y1_hat_f = y_t + (1.0 - t_val) * v
            y1_hat_sp = y1_hat_f @ M_f2y + c_f2y[None, :]
            # Exact closed-form Bayes-Kalman innovation on clean endpoint with schedule h_t = clip(1 - t, 0.25, 1.0)
            h_t = max(0.25, min(1.0, 1.0 - 0.65 * t_val))
            K_h = kcca._kalman_step_matrix(Q, r, h=h_t, tau=1.0).to(dev)
            v_y1 = (y1_hat_sp - mu_b) @ Q
            dy1_sp = (u_x - r[None, :] * v_y1) @ K_h
            dy1_f = dy1_sp @ M_y2f
            # Smooth bounded velocity steering toward Bayes-Kalman-updated clean endpoint
            y_t = y_t + dt * (v + float(guide_scale) * dy1_f / rem)
        return self.flow_to_raw(y_t).cpu()


def train_flow(
    bank_pt: Path,
    out_pt: Path,
    var_keep: float = 0.999,
    hidden: int = 512,
    n_blocks: int = 4,
    steps: int = 12000,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cuda",
    seed: int = 20261224,
):
    t0 = time.time()
    torch.manual_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    bank = torch.load(bank_pt, map_location="cpu", weights_only=False)
    Z = bank["Z_50k"].double()
    n = int(Z.shape[0])
    mu = Z.mean(0)
    Zc = Z - mu[None, :]
    C = (Zc.T @ Zc) / float(n - 1)
    C = 0.5 * (C + C.T)
    e, V = torch.linalg.eigh(C)
    e, V = e.flip(0).clamp_min(0.0), V.flip(1)
    cum = e.cumsum(0) / e.sum().clamp_min(1e-30)
    d_act = min(len(e), int((cum < float(var_keep)).sum().item()) + 1)
    V_act = V[:, :d_act].float()
    std_act = e[:d_act].clamp_min(1e-12).sqrt().float()
    Y_data = ((Zc.float() @ V_act) / std_act[None, :]).to(dev)  # [N, d_act], cov = I_{d_act}
    r0_shell = float(Z.norm(dim=1).mean().item())
    print(f"[UNPAIRED-FLOW] N={n} | var_keep={var_keep} -> auto d_act={d_act}/{Z.shape[1]} | r0={r0_shell:.3f} | dev={dev}", flush=True)

    # Hold out 2,000 unpaired vectors for clean validation flow-matching loss
    perm = torch.randperm(n, device=dev)
    Y_val = Y_data[perm[:2000]]
    Y_tr = Y_data[perm[2000:]]
    n_tr = int(Y_tr.shape[0])

    net = UnpairedVelocityMLP(d_act=d_act, hidden=hidden, n_blocks=n_blocks).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (batch_size,), device=dev)
        y1 = Y_tr[idx]
        y0 = torch.randn_like(y1)
        t = torch.rand((batch_size,), device=dev)
        yt = (1.0 - t[:, None]) * y0 + t[:, None] * y1
        target = y1 - y0
        pred = net(yt, t)
        loss = (pred - target).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == 1:
            with torch.no_grad():
                y0v = torch.randn_like(Y_val)
                tv = torch.rand((len(Y_val),), device=dev)
                ytv = (1.0 - tv[:, None]) * y0v + tv[:, None] * Y_val
                vloss = float((net(ytv, tv) - (Y_val - y0v)).pow(2).mean().item())
            print(f"  step={step:5d}/{steps} | tr_mse={float(loss.item()):.4f} | val_mse={vloss:.4f} | {time.time()-t0:.1f}s", flush=True)

    # Quick unconditional sample norm sanity check
    net.eval()
    with torch.no_grad():
        ys = torch.randn((512, d_act), device=dev)
        dt = 1.0 / 24.0
        for s in range(24):
            tv = torch.full((512,), s / 24.0, device=dev)
            ys = ys + dt * net(ys, tv)
        Zs = (ys * std_act.to(dev)[None, :]) @ V_act.to(dev).T + mu.float().to(dev)[None, :]
        sn = Zs.norm(dim=1)
        print(f"[SANITY] Unconditional flow samples (n=512): ||Z|| = {sn.mean():.3f} +/- {sn.std():.3f} (real r0={r0_shell:.3f})", flush=True)

    ckpt = {
        "d_act": d_act,
        "var_keep": var_keep,
        "hidden": hidden,
        "n_blocks": n_blocks,
        "mu_raw": mu.float().cpu(),
        "V_act": V_act.cpu(),
        "std_act": std_act.cpu(),
        "r0_shell": r0_shell,
        "n_train_unpaired": n,
        "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_pt.with_suffix(".pt.tmp")
    torch.save(ckpt, tmp_p)
    tmp_p.rename(out_pt)
    print(f"[DONE] Saved unpaired COATI flow prior -> {out_pt} ({out_pt.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-pt", required=True)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--var-keep", type=float, default=0.999)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    train_flow(
        Path(args.bank_pt), Path(args.out_pt),
        var_keep=args.var_keep, hidden=args.hidden, n_blocks=args.n_blocks,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, device=args.device,
    )


if __name__ == "__main__":
    main()
