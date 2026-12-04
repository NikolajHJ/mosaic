"""Differentiate a pocket-specific Vina regression through the frozen graph decoder."""
import math

import numpy as np
import torch

from latentmol.design.latent_protenix import hard_from_graph, schedules
from latentmol.experiments import file_sha256, write_json
from latentmol.graph_policy import graph_from_decoder

from .approximate import batch_scorer
from .argmax_blend import decode
from .one_update import NO_REPAIR, SCALES, STEP
from .rescore_argmax import score_batch
from .trajectory import _observe, one_iteration, read_state


def features(graph, active):
    """Permutation-invariant soft counts, degree histograms, walks and ring-sensitive traces."""
    a = graph.atoms[0, active, 1:].double()
    c = graph.charges[0, active].double()
    b = graph.bonds[0, active][:, active, 1:].double()
    adj = b.sum(-1)
    degree = adj.sum(1)
    bins = torch.arange(1, 6, dtype=a.dtype)
    counts = torch.exp(-2 * (degree[:, None] - bins)**2)
    walk = adj / 2
    two = walk @ walk
    three = two @ walk
    return torch.cat([a.sum(0), c.sum(0), b.sum((0, 1))/2, (a.T @ counts).flatten(),
                      *( (a.T @ x @ a).flatten() for x in (walk, two, three) ),
                      torch.stack([three.trace(), (two*two).sum(), (two*three).sum(), (three*three).sum()])])


class Predictor:
    def __init__(self, x, y):
        self.mean = x.mean(0)
        self.scale = x.std(0).clamp_min(.5)
        self.train = (x-self.mean)/self.scale
        self.width = torch.pdist(self.train).square().median().clamp_min(1.)
        k = torch.exp(-torch.cdist(self.train, self.train).square()/self.width)
        self.baseline = y.mean()
        self.coef = torch.linalg.solve(k + .2*torch.eye(len(y), dtype=k.dtype), y-self.baseline)

    def predict(self, x):
        d = (x-self.mean)/self.scale - self.train
        k = torch.exp(-d.square().sum(-1)/self.width)
        return self.baseline + k @ self.coef, k.max()


def validation(y, predicted, reference):
    from scipy.stats import spearmanr
    y, predicted = np.asarray(y), np.asarray(predicted)
    rho = float(spearmanr(y, predicted).statistic)
    return dict(n=len(y), mae=float(np.abs(y-predicted).mean()),
                baseline_mae=float(np.abs(y-reference).mean()), spearman=rho if math.isfinite(rho) else None)


@torch.no_grad()
def fit(args, model):
    panel = read_state(args.vina_labels)
    masks = {}
    for seed, file in [(17, args.block), *((s, args.founders/f"initial-{i}.npz")
                                            for i, s in enumerate((18, 23, 29), 1))]:
        with np.load(file, allow_pickle=False) as saved:
            masks[seed] = torch.from_numpy(saved["atoms"][0] != 0)
    x, y, test, skipped, train = [], [], [], [], []
    for row in panel["rows"]:
        active = masks[row["seed"]]
        graph = decode(model, active, row["latent"])
        if _observe(graph, None, active, model.spec)["smiles"] != row["smiles"]:
            skipped.append(row["smiles"])
            continue
        hard = hard_from_graph(graph).to_relaxed(model.spec)
        pair = (features(graph, active), features(hard, active))
        if row["seed"] == 18:
            test.append((row, pair))
        else:
            train.append(row["smiles"])
            x.extend(pair)
            y.extend([row["score"]]*2)
    if len(train) < 100 or len(test) < 10 or set(train) & {r["smiles"] for r, _ in test}:
        raise ValueError(f"Inadequate split or replay: {len(train)} train and {len(test)} test")
    proxy = Predictor(torch.stack(x), torch.tensor(y, dtype=torch.float64))
    rows = [dict(smiles=r["smiles"], score=r["score"], soft=float(proxy.predict(f[0])[0]),
                 hard=float(proxy.predict(f[1])[0])) for r, f in test]
    metrics = {k: validation([r["score"] for r in rows], [r[k] for r in rows], np.median(y))
               for k in ("soft", "hard")}
    write_json(args.output/"validation.json", dict(training=train, test=rows, skipped=skipped,
               metrics=metrics, train_median=float(np.median(y)), width=float(proxy.width), ridge=.2))
    print("Held-out proxy validation", metrics, flush=True)
    return proxy


def balanced(norms):
    p, v = np.asarray(norms, dtype=float).mean(axis=0)
    if not np.isfinite([p, v]).all() or min(p, v) <= 1e-12:
        raise ValueError("Cannot calibrate negligible or nonfinite gradients")
    return .5, float(.5*p/v)


def optimize(args, contract, reference, founder, model, active, scorer, design):
    if args.case != "18" or design.temperature_initial != 1 or design.temperature_final != 1:
        raise ValueError("Unexpected founder or temperature")
    root, rates = args.output, reference["learning_rates"]
    write_json(root/"contract.json", dict(contract, seed=18, updates=100, learning_rates=rates,
               backtracking_scales=SCALES, radius=design.max_step_norm, rank=16, batch_width=4,
               fd_step=STEP, labels=file_sha256(args.vina_labels), founder_block=reference["block"],
               calibration_updates=10, freeze="pooled ratio of mean norms", validity_gate=False))
    proxy = fit(args, model)

    def predict(graph):
        return proxy.predict(features(graph, active))

    def derivatives(z, with_protenix):
        x = torch.from_numpy(z[None]).requires_grad_()
        graph = graph_from_decoder(model.decode(x), model.spec, temperature=1., fixed_active=active)
        v = predict(graph)[0]
        gv, = torch.autograd.grad(v, x, retain_graph=with_protenix)
        if not with_protenix:
            return float(v.detach()), gv.flatten().numpy()
        p, _ = scorer(graph)
        gp, = torch.autograd.grad(p, x)
        return graph, float(p.detach()), float(v.detach()), gp.double(), gv.double()

    @torch.no_grad()
    def readout(row):
        graph = decode(model, active, row["latent"])
        hard = hard_from_graph(graph).to_relaxed(model.spec)
        p, ph = score_batch(scorer, [graph, hard])
        v, similarity = predict(graph)
        vh, _ = predict(hard)
        row.update(protenix=p, hard_contact=ph, vina_proxy=float(v), hard_proxy=float(vh),
                   nearest_kernel=float(similarity))

    readout(founder)
    write_json(root/"founder.json", founder)
    history, locked = [], None
    states = {(policy, method): founder for policy in ("joint", "control") for method in ("gradient", "hessian")}
    for policy, method in states:
        (root/f"{policy}-{method}").mkdir()
    for step in range(1, 101):
        for (policy, method), prev in states.items():
            folder = root/f"{policy}-{method}"
            graph, p, v, gp, gv = derivatives(np.asarray(prev["latent"], dtype=np.float32), True)
            pn, vn = float(gp.norm()), float(gv.norm())
            if policy == "control":
                wp, wv = 1., 0.
            elif step <= 10:
                history.append((pn, vn))
                wp, wv = balanced([(pn, vn)])
            else:
                wp, wv = locked

            def center(z, i):
                return dict(graph=graph, schedule=schedules(design, i), target_bundle=NO_REPAIR,
                            chemistry=0., binding=wp*p+wv*v, gradient=wp*gp+wv*gv)

            def probes(points):
                for z, (g, value) in zip(points, batch_scorer(model, scorer, active, points), strict=True):
                    if wv:
                        guess, grad = derivatives(z, False)
                        yield wp*g.astype(float)+wv*grad.astype(float), wp*value+wv*guess
                    else:
                        yield g, value

            def trial(z, schedule):
                candidate = decode(model, active, z)
                loss = wp*scorer.value(candidate) + wv*float(predict(candidate)[0])
                return dict(binding=loss, chemistry=0., graph=candidate, schedule=schedule)

            row = one_iteration(method, prev, step, model, scorer, active, design, folder, rates=rates,
                                hessian_proposal="block-krylov16", batch_width=4, save_matrix=False,
                                evaluate_center=center, evaluate_trials=trial, evaluate_probe_batch=probes)
            readout(row)
            if abs(row["contact"] - wp*row["protenix"] - wv*row["vina_proxy"]) > 2e-5:
                raise ValueError("Committed objective failed replay")
            row.update(weights=[wp, wv], gradient_norms=[pn, vn],
                       weighted_ratio=wv*vn/(wp*pn) if pn else None,
                       cosine=float((gp*gv).sum())/(pn*vn) if pn*vn else None,
                       protenix_change=row["protenix"]-p, proxy_change=row["vina_proxy"]-v)
            write_json(folder/f"step-{step:04d}.json", row)
            states[policy, method] = row
        if step == 10:
            assert len(history) == 20
            locked = balanced(history)
            write_json(root/"locked.json", dict(weights=locked, mean_norms=np.mean(history,axis=0).tolist(),
                       measurements=history, order="SGD then Newton for attempts 1 through 10"))
        if step == 1 or step % 10 == 0:
            print("attempt", step, [(k, r["protenix"], r["vina_proxy"], r["valid"]) for k,r in states.items()], flush=True)
    return dict(updates=100, physical_updates=400, weights=locked)
