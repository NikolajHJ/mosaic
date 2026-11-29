"""Build insertion-ready figures, tables and standalone interactive HTML."""

import csv
from datetime import datetime
import json
from pathlib import Path
import zipfile

from dataset import ARMS, CALIBRATION_NORMS

HERE = Path(__file__).resolve().parent
COLORS = {"hessian": "#006e63", "gradient": "#b14a29"}


def paragraph(data):
    lines = []
    for key in ("matched", "original"):
        r = data["runs"][key]
        h, g = (r["stats"][a] for a in ARMS)
        lines.append(
            f"In the {r['title'].lower()} comparison, {r['n']} of {r['target']} iterations "
            f"were recorded. Relaxed contact loss reached {h['loss']:.5f} with the full Hessian "
            f"and {g['loss']:.5f} with gradient descent. The respective cumulative latent L2 "
            f"distances were {h['path']:.4f} and {g['path']:.4f}."
        )
    return " ".join(lines) + " Both comparisons use the same seed-17 founder."


def figure(data, out):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aab7b2",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.35), layout="constrained")
        for ax, key in zip(axs, ("matched", "original")):
            r = data["runs"][key]
            for a in ARMS:
                values = [r["founder"]] + [row["loss"] for row in r["rows"][a]]
                ax.plot(
                    range(len(values)),
                    values,
                    color=COLORS[a],
                    linestyle="-" if a == "hessian" else "--",
                    linewidth=1.8,
                    label="Full Hessian" if a == "hessian" else "Gradient",
                )
                ax.scatter(len(values) - 1, values[-1], color=COLORS[a], s=16, zorder=4)
            ax.set_title(f"{r['title']}\n{r['n']} / {r['target']} iterations", fontsize=11, loc="left")
            ax.set_xlabel("Optimizer iteration")
            ax.set_ylabel("Relaxed contact loss")
            ax.yaxis.grid(True, color="#e1e8e4")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.legend(frameon=False, fontsize=8)
        for extension in ("pdf", "svg", "png"):
            fig.savefig(out / ("hessian-relaxed-loss." + extension), dpi=240)
        plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            names = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)


def exports(data, out):
    steps, trials = [], []
    for key, r in data["runs"].items():
        if r["founder"] is None:
            continue
        for a in r["rows"]:
            steps.append(dict(run=key, arm=a, step=0, loss=r["founder"], path=0.0, cumCalls=0))
            for row in r["rows"][a]:
                flat = {
                    k: v for k, v in row.items() if k not in ("trials", "curvature", "callSplit", "timing")
                }
                steps.append(
                    dict(
                        run=key,
                        arm=a,
                        **flat,
                        **row["curvature"],
                        **{"calls_" + k: v for k, v in row["callSplit"].items()},
                        **{"seconds_" + k: v for k, v in row["timing"].items()},
                    )
                )
                for j, t in enumerate(row["trials"], 1):
                    trials.append(dict(run=key, arm=a, step=row["step"], trial=j, **t))
    write_csv(out / "steps.csv", steps)
    write_csv(out / "trials.csv", trials)
    rate_rows = [dict(job=r["job"], **row) for r in data["rateSweep"] for row in r["rows"]]
    write_csv(out / "proportional-steps.csv", rate_rows)
    if not rate_rows:
        (out / "proportional-steps.csv").write_text(
            "job,step,arm,loss,change,length,step_length_cv,predicted,path,calls,gradient_norm,direction_norm,learning_rate,pair_seconds\n",
            encoding="utf-8",
        )
    (out / "calibration-norms.csv").write_bytes(CALIBRATION_NORMS.read_bytes())
    variation_rows = []
    for run in data["rateSweep"]:
        for study, group in data["calibrationVariation"].items():
            for arm in ARMS:
                rate, stats = run["rates"][arm], group[arm]
                variation_rows.append(dict(
                    source_study=study, centers=group["centers"], arm=arm, learning_rate=rate,
                    projected_mean=rate * stats["mean"], projected_sd=rate * stats["sd"],
                    cv=stats["sd"] / stats["mean"], projected_max=rate * stats["maximum"],
                ))
    write_csv(out / "projected-step-variation.csv", variation_rows)
    (out / "directions.json").write_text(json.dumps(data["panel"], indent=2), encoding="utf-8")
    (out / "hessian-benchmark.json").write_text(json.dumps(data["benchmark"], indent=2), encoding="utf-8")
    receipt = {k: v for k, v in data.items() if k not in ("runs", "panel", "rateSweep", "moleculeView", "benchmark")}
    receipt["rate_levels"] = [{k: v for k, v in r.items() if k != "rows"} for r in data["rateSweep"]]
    receipt["runs"] = {k: {f: v for f, v in r.items() if f != "rows"} for k, r in data["runs"].items()}
    receipt["optimization_calls"] = ["center", "probes", "trial"]
    receipt["digest_definition"] = (
        "SHA-256 of relative path, tab, file SHA-256 and newline for each input in dataset.py traversal order."
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    when = datetime.fromisoformat(data["captured"]).strftime("%Y-%m-%d %H:%M UTC")
    (out / "results.md").write_text(f"{data['paragraph']}\n\nSnapshot {when}.\n", encoding="utf-8")
    figure(data, out)
    tex = (
        r"\begin{figure}[htbp]"
        "\n"
        r"  \centering"
        "\n"
        r"  \includegraphics[width=\linewidth]{hessian-relaxed-loss.pdf}"
        "\n"
        r"  \caption{Relaxed BRD4 contact loss from the same molecular latent. Lower values indicate "
        "improvement. The matched search commits both directions at equal latent step lengths within "
        r"0.5\%. Each marker denotes the latest completed iteration. "
        + data["paragraph"]
        + " Snapshot "
        + when
        + ".}\n"
        r"  \label{fig:brd4-latent-optimization}"
        "\n"
        r"\end{figure}"
        "\n"
    )
    (out / "hessian-progress.tex").write_text(tex, encoding="utf-8")
    with zipfile.ZipFile(out / "thesis-insert.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("hessian-progress.tex", "hessian-relaxed-loss.pdf", "results.md"):
            bundle.write(out / name, name)


def html(data, asset_path, portable=False):
    # Keep the document usable from file://, including on a machine without the connector.
    payload = json.dumps(dict(data, portable=portable), separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    label = "interactive report bundle"
    link = label if portable else f'<a href="{asset_path}/interactive-report.zip" download>{label}</a>'
    return (
        (HERE / "report.html")
        .read_text(encoding="utf-8")
        .replace("__CSS__", (HERE / "style.css").read_text(encoding="utf-8"))
        .replace("__JS__", (HERE / "viewer.js").read_text(encoding="utf-8"))
        .replace("__ASSETS__", asset_path)
        .replace("__PORTABLE_LINK__", link)
        .replace("__DATA__", payload)
    )
