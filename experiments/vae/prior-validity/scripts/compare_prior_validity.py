"""Decode unconditional Gaussian draws and compare their latent validity distributions."""
import json
from pathlib import Path
import sys

import numpy as np


COUNT = 10_000
SEED = 2026120901


def decode(checkpoint, out):
    import torch
    from rdkit import RDLogger

    from mosaic.small_molecule.core.state import RelaxedGraph
    from mosaic.small_molecule.Stage1.diagnostics import raw_readout
    from mosaic.small_molecule.VAE.provider import load_provider

    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.error")
    model = load_provider(checkpoint)
    generator = torch.Generator().manual_seed(SEED)
    z = torch.randn((COUNT, model.latent_dim), generator=generator, dtype=torch.float32)
    sanitized = np.empty(COUNT, dtype=bool)
    fragments = np.empty(COUNT, dtype=np.int32)
    with torch.inference_mode(), (out / "validity.jsonl").open("x") as stream:
        for i, latent in enumerate(z):
            atoms, bonds = model.decode_logits(latent.unsqueeze(0))
            slots = model.occupancy_log_odds(atoms).argsort(descending=True, stable=True)[:25].sort().values
            x, e = (value.numpy() for value in model.decode_slots(atoms, bonds, slots))
            _, report = raw_readout(RelaxedGraph(x, e))
            sanitized[i] = report["rdkit_sanitized"]
            fragments[i] = report["fragment_count"]
            stream.write(json.dumps({
                "draw": i, "valid": bool(sanitized[i] and fragments[i] == 1),
                "rdkit_sanitized": bool(sanitized[i]), "fragment_count": int(fragments[i]),
                "smiles": report["canonical_smiles"], "sanitization_error": report["sanitization_error"],
            }) + "\n")
            if (i + 1) % 1000 == 0:
                print(f"Decoded {i + 1}/{COUNT}", flush=True)
    valid = sanitized & (fragments == 1)
    np.savez_compressed(out / "latent-draws.npz", z=z.numpy(), valid=valid, sanitized=sanitized,
                        fragment_count=fragments, seed=SEED)
    return z.numpy(), valid, sanitized


def plot_pca(z, valid, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, svd_solver="randomized", random_state=17)
    xy = pca.fit_transform(z)
    np.save(out / "pca-coordinates.npy", xy)
    invalid_rate = float((~valid).mean())
    bins = 14
    n, x, y = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)
    bad, _, _ = np.histogram2d(xy[~valid, 0], xy[~valid, 1], bins=(x, y))
    fraction = np.divide(bad, n, out=np.zeros_like(n), where=n > 0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    fig.suptitle("Graph validity across 10,000 VAE prior draws")
    for flag, color, label in ((False, "#b94e2c", "Invalid"), (True, "#006680", "Valid")):
        points = xy[valid == flag]
        axes[0].scatter(*points.T, s=6, alpha=0.28, color=color, label=f"{label} (n={len(points):,})", linewidths=0)
    axes[0].set_title("Shared PCA projection")
    axes[0].legend(markerscale=2.3, frameon=False)
    span = min(1.0, max(0.10, float(np.max(np.abs(fraction[n >= 25] - invalid_rate)))))
    mesh = axes[1].pcolormesh(x, y, np.ma.masked_where(n.T < 25, fraction.T - invalid_rate) * 100,
                             cmap="RdBu_r", vmin=-span * 100, vmax=span * 100)
    fig.colorbar(mesh, ax=axes[1], label="Difference from overall invalid rate (pp)")
    axes[1].set_title(f"Invalid fraction by bin (overall {invalid_rate:.1%})")
    for ax in axes[:2]:
        ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
               ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    norms = np.linalg.norm(z, axis=1)
    edges = np.histogram_bin_edges(norms, bins=32)
    for flag, color, label in ((False, "#b94e2c", "Invalid"), (True, "#006680", "Valid")):
        axes[2].hist(norms[valid == flag], bins=edges, density=True, histtype="step",
                     linewidth=2, color=color, label=label)
    axes[2].set(title="Distance from the latent origin", xlabel="Latent L2 norm", ylabel="Density")
    axes[2].legend(frameon=False)
    fig.savefig(out / "prior-validity-pca.png", dpi=210)
    plt.close(fig)
    return {
        "pca_variance": pca.explained_variance_ratio_.tolist(),
        "minimum_bin_count": 25,
        "valid_norm_median": float(np.median(norms[valid])),
        "invalid_norm_median": float(np.median(norms[~valid])),
    }


def predictability(z, valid, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train, test = train_test_split(np.arange(len(z)), test_size=0.2, random_state=17, stratify=valid)
    y = valid[test]
    rng = np.random.default_rng(17)
    shuffled = [rng.permutation(y) for _ in range(999)]
    report = {}
    predictions = {"draw": test, "valid": y}
    models = {
        "logistic": LogisticRegression(max_iter=300, random_state=17),
        "mlp_32": MLPClassifier(hidden_layer_sizes=(32,), alpha=0.01, early_stopping=True,
                                validation_fraction=0.15, max_iter=150, random_state=17),
    }
    for name, estimator in models.items():
        predictor = make_pipeline(StandardScaler(), estimator)
        predictor.fit(z[train], valid[train])
        probabilities = predictor.predict_proba(z[test])[:, 1]
        auc = float(roc_auc_score(y, probabilities))
        null = np.array([roc_auc_score(labels, probabilities) for labels in shuffled])
        positives, negatives = np.flatnonzero(y), np.flatnonzero(~y)
        bootstrap = []
        for _ in range(500):
            indices = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
            bootstrap.append(roc_auc_score(y[indices], probabilities[indices]))
        report[name] = {
            "test_auroc": auc,
            "test_auroc_bootstrap_95pct": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "test_average_precision": float(average_precision_score(y, probabilities)),
            "permutation_auroc_95pct": np.quantile(null, [0.025, 0.975]).tolist(),
            "permutation_p": float((1 + (null >= auc).sum()) / (1 + len(null))),
        }
        predictions[name] = probabilities
    np.savez_compressed(out / "held-out-predictions.npz", **predictions)
    return {"train_count": len(train), "test_count": len(test), "test_positive_fraction": float(y.mean()),
            "parameters": {"logistic": z.shape[1] + 1, "mlp_32": (z.shape[1] + 1) * 32 + 33},
            "models": report}


if __name__ == "__main__":
    checkpoint, out = map(Path, sys.argv[1:])
    latent, valid, sanitized = decode(checkpoint, out)
    summary = {"draws": COUNT, "latent_dimensions": latent.shape[1], "seed": SEED,
               "valid": int(valid.sum()), "invalid": int((~valid).sum()),
               "sanitization_failures": int((~sanitized).sum()),
               "sanitized_disconnected": int((sanitized & ~valid).sum())}
    summary.update(plot_pca(latent, valid, out))
    (out / "pca-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PCA ready, starting held-out prediction", flush=True)
    summary["predictability"] = predictability(latent, valid, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
