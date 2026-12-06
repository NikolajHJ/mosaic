"""Two PSD preconditioners. Both preserve the unscaled gradient norm."""

from collections import deque

import numpy as np


def finish(g, preconditioned, **info):
    # p is uphill by convention. Return a descent vector with the SGD norm.
    norm = np.linalg.norm(g)
    pnorm = np.linalg.norm(preconditioned)
    if not norm:
        return np.zeros_like(g), None, info
    cos = float(g @ preconditioned / (norm * pnorm)) if pnorm else 0.0
    if not np.isfinite(cos) or cos <= 0:
        raise ValueError("Not a positive preconditioner")
    return -preconditioned * (norm / pnorm), None, dict(info, cosine_negative_gradient=cos)


class Secant:
    """Limited-memory BFGS, skipping pairs that fail a positive curvature check."""

    def __init__(self):
        self.previous = None
        self.pairs = deque(maxlen=5)

    def __call__(self, z, g, _):
        x = z.astype(float)
        stored = False
        if self.previous is not None:
            s, y = x - self.previous[0], g - self.previous[1]
            if s @ y > max(1e-12, 1e-3 * np.linalg.norm(s) * np.linalg.norm(y)):
                self.pairs.append((s, y, 1 / (s @ y)))
                stored = True
        self.previous = (x, g.copy())
        q = g.copy()
        alphas = []
        for s, y, rho in reversed(self.pairs):
            a = rho * (s @ q)
            alphas.append(a)
            q -= a * y
        if self.pairs:
            s, y, rho = self.pairs[-1]
            q *= 1 / (rho * (y @ y))
        for (s, y, rho), a in zip(self.pairs, reversed(alphas), strict=True):
            q += s * (a - rho * (y @ q))
        return finish(g, q, pairs=len(self.pairs), stored=stored)


def inverse_metric(g, j):
    """Apply (J^T J + lambda I)^-1 up to scale, condition number <= 11."""
    gram = j @ j.T
    ridge = max(1e-12, 0.1 * np.linalg.eigvalsh(gram)[-1])
    return finish(
        g,
        g - j.T @ np.linalg.solve(gram + ridge * np.eye(len(j)), j @ g),
        ridge=ridge,
        decoder_vjp=len(j),
    )


class DecoderMetric:
    """Fixed random projection of the Jacobian of sqrt probabilities."""

    def __init__(self, model, active):
        self.model = model
        self.active = active

    def __call__(self, z, g, _):
        import torch
        from .argmax_blend import graph_from_decoder

        active = self.active
        x = torch.from_numpy(z[None]).requires_grad_(True)
        graph = graph_from_decoder(
            self.model.decode(x), self.model.spec, temperature=1.0, fixed_active=active
        )
        mask = torch.triu(active[:, None] & active[None, :], diagonal=1)
        parts = [graph.atoms[0, active], graph.charges[0, active], graph.bonds[0, mask]]
        # Mean squared Hellinger change per field. Omit constants canceled by ridge scaling.
        features = torch.cat([((a + 1e-8).sqrt() / len(a) ** 0.5).flatten() for a in parts])
        rng = np.random.default_rng(1616)
        signs = torch.from_numpy(
            rng.choice([-1.0, 1.0], size=(16, features.numel())).astype(np.float32)
        )
        j = [
            torch.autograd.grad(features, x, grad_outputs=sign, retain_graph=i < 15)[0]
            for i, sign in enumerate(signs)
        ]
        return inverse_metric(g, torch.cat(j).detach().numpy().astype(float) / 4)


def experiment(args, model, scorer, refs, contract, seed, saved):
    from .argmax_blend import LatentDesignConfig, initial_state, write_json
    from .base_gap import advance

    _, ref, active = refs[seed]
    design = LatentDesignConfig(**ref["design"])
    z, labels, upper, start = saved
    clean = initial_state(
        model, design, scorer, z, active, labels, upper, expected_smiles=start["smiles"]
    )
    write_json(
        args.output / "contract.json",
        dict(
            contract,
            seed=seed,
            steps=15,
            rate=ref["learning_rates"]["gradient"],
            cap=0.5,
            backtracking=True,
            decoder_sign_seed=1616,
            vjp=16,
            ridge_fraction=0.1,
            memory=5,
        ),
    )
    write_json(args.output / "founder.json", clean)
    for arm, provider in [("secant", Secant()), ("decoder", DecoderMetric(model, active))]:
        path = args.output / arm
        path.mkdir()
        row = dict(clean)
        for i in range(1, 16):
            row = advance(
                "sgd",
                row,
                i,
                path,
                model,
                scorer,
                active,
                design,
                ref["learning_rates"],
                direction_provider=provider,
            )
            row.update(arm=arm)
            write_json(path / f"step-{i:04d}.json", row)
            print(seed, arm, i, row["contact"], row["valid"], flush=True)
    return dict(trajectories=2, attempts=30)
