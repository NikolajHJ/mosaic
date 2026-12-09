"""Compare neighborhood sizes and evaluate validity on the fixed test set."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_VALUES = (1, 3, 5, 11, 21, 51, 101, 201, 401, 801, 1201, 1601, 2401, 3201)


def votes(train_z, train_y, query_z, metric):
    estimator = NearestNeighbors(n_neighbors=max(K_VALUES), algorithm="brute",
                                 metric=metric, n_jobs=1).fit(train_z)
    neighbors = estimator.kneighbors(query_z, return_distance=False)
    totals = np.cumsum(train_y[neighbors], axis=1, dtype=np.int16)
    return totals[:, np.array(K_VALUES) - 1] / np.array(K_VALUES)


def run(draws, previous_test, out, *, metric):
    with np.load(draws, allow_pickle=False) as data:
        z, valid = data["z"], data["valid"]
    train, test = train_test_split(np.arange(len(z)), test_size=0.2, random_state=17, stratify=valid)
    with np.load(previous_test, allow_pickle=False) as previous:
        if not np.array_equal(test, previous["draw"]):
            raise ValueError("The test IDs differ from the original split")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    oof = np.empty((len(train), len(K_VALUES)))
    aucs = []
    for fit, hold in cv.split(z[train], valid[train]):
        oof[hold] = votes(z[train[fit]], valid[train[fit]], z[train[hold]], metric)
        aucs.append([roc_auc_score(valid[train[hold]], column) for column in oof[hold].T])
    mean = np.mean(aucs, axis=0)
    spread = np.std(aucs, axis=0, ddof=1)
    best = int(np.argmax(mean))
    fpr, tpr, thresholds = roc_curve(valid[train], oof[:, best], drop_intermediate=False)
    threshold = float(thresholds[np.argmax((tpr - fpr)[1:]) + 1])
    score = votes(z[train], valid[train], z[test], metric)[:, best]
    predicted = score >= threshold
    auc = roc_auc_score(valid[test], score)
    rng = np.random.default_rng(17)
    yes, no = np.flatnonzero(valid[test]), np.flatnonzero(~valid[test])
    bootstrap = []
    for _ in range(500):
        take = np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))]
        bootstrap.append(roc_auc_score(valid[test][take], score[take]))
    summary = {
        "metric": metric, "train_draws": len(train), "test_draws": len(test), "selected_k": K_VALUES[best],
        "cv": [{"k": k, "mean_auroc": m, "fold_sd": s} for k, m, s in zip(K_VALUES, mean, spread)],
        "test_auroc": auc, "test_auroc_95pct": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "test_average_precision": average_precision_score(valid[test], score),
        "oof_vote_threshold": threshold,
        "test_balanced_accuracy": balanced_accuracy_score(valid[test], predicted),
        "test_confusion_matrix_invalid_then_valid": confusion_matrix(valid[test], predicted).tolist(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out / "held-out-knn.npz", draw=test, valid=valid[test],
                        neighbor_valid_fraction=score, predicted_valid=predicted)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.errorbar(K_VALUES, mean, yerr=spread, fmt="o-", color="#006680", capsize=3,
                label="Training CV mean and fold SD")
    ax.scatter(K_VALUES[best], mean[best], s=85, color="#b94e2c", zorder=4, label=f"Selected k = {K_VALUES[best]:,}")
    ax.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="Neighbors (k)", ylabel="Validation AUROC", title=f"Validity prediction with {metric} neighbors")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(out / "knn-selection.png", dpi=210)
    plt.close(fig)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("draws", "previous_test", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--metric", choices=("euclidean", "cosine"), default="euclidean")
    run(**vars(parser.parse_args()))
