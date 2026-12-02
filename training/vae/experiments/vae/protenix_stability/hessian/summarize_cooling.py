"""Summarize the archived input screen and, when supplied, a completed optimizer fork."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def input_figure(rows, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    temps = sorted({r["temperature"] for r in rows}, reverse=True)

    def values(metric):
        return [median(r[metric] for r in rows if r["temperature"] == t) for t in temps]

    for metric, label, color in (("element_mean_tv", "Element probability", "#126773"),
                                 ("bond_presence_mean_abs", "Bond presence", "#ac5119")):
        left.plot(temps, values(metric), marker="o", color=color, label=label)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    left.set(ylim=(0, None), ylabel="Mean probability mismatch", title="Distance to the one-hot input")
    for metric, label, color in (("element_jacobian_median", "Median atom slot", "#126773"),
                                 ("element_jacobian_max", "Most sensitive atom slot", "#ac5119")):
        right.plot(temps, values(metric), marker="o", color=color, label=label)
    right.set(yscale="log", ylabel="Element softmax Jacobian norm", title="Sensitivity to changes in atom logits")
    for ax in (left, right):
        ax.set(xlabel="Decoder temperature", xticks=temps, xlim=(1.03, .17))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, loc="best")
    fig.suptitle("Cooling 33 saved latents from three BRD4 optimization runs", fontsize=14)
    fig.savefig(output / "cooling-inputs.png", dpi=180)
    plt.close(fig)


def summarize_fork(root, output):
    fork = json.loads((root / "screen.json").read_bytes())[0]
    contract = json.loads((root / "contract.json").read_bytes())
    finished = json.loads((root / "finished.json").read_bytes())
    summaries = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for method, ax in zip(("hessian", "gradient"), axes):
        for policy, color in (("fixed", "#777676"), ("cooled", "#126773")):
            path = root / f"{method}-{policy}"
            rows = [json.loads(p.read_bytes()) for p in sorted(path.glob("step-*.json"))]
            if [r["step"] for r in rows] != list(range(1, contract["updates_per_arm"] + 1)):
                raise ValueError(f"Incomplete trajectory at {path}")
            valid = [r for r in rows if r["valid"]]
            best = min([dict(fork, step=0), *valid], key=lambda r: r["hard_contact"])
            keys = {r["hard_graph_sha256"] for r in valid}
            endpoint = rows[-1]
            summaries.append(dict(method=method, policy=policy, accepted=sum(r["accepted"] for r in rows),
                valid_updates=len(valid), distinct_valid_including_fork=len(keys | {fork["hard_graph_sha256"]}),
                best_valid_argmax=best["hard_contact"], best_valid_update=best["step"],
                endpoint_valid=endpoint["valid"], endpoint_argmax=endpoint["hard_contact"],
                endpoint_relaxed=endpoint["scheduled_contact"], endpoint_warm=endpoint["warm_contact"],
                endpoint_gap=endpoint["gap"], median_gradient_norm=median(r["gradient_norm"] for r in rows),
                backtracked_updates=sum(len(r["trials"]) > 1 for r in rows),
                clipped_updates=sum(r["clipped"] for r in rows)))
            for key, style, score in (("scheduled_contact", "--", "relaxed"), ("hard_contact", "-", "argmax")):
                ax.plot(range(len(rows)+1), [fork[key], *(r[key] for r in rows)], style, color=color,
                        label=f"{policy.capitalize()} {score}")
            invalid = [r for r in rows if not r["valid"]]
            ax.scatter([r["step"] for r in invalid], [r["hard_contact"] for r in invalid],
                       marker="x", s=18, color=color)
        ax.set(title="Rank-16 Newton" if method == "hessian" else "SGD", xlabel="Updates after fork")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Protenix contact loss")
    fig.suptitle("Seed 17 from archived update 10  ·  × marks an invalid argmax")
    fig.savefig(output / "cooling-optimization.png", dpi=180)
    plt.close(fig)
    with (output / "cooling-optimization.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(dict(completed=finished, arms=summaries), indent=2))


def summarize_native(root, output):
    finished = json.loads((root / "finished.json").read_bytes())
    rows = [json.loads(p.read_bytes()) for p in sorted(root.glob("seed-*-step-*.json"))]
    if len(rows) != finished["native_batches"]:
        raise ValueError("Missing scored states")
    data = [dict(seed=r["seed"], step=r["step"], valid=r["valid"], hard=r["hard"], policy=key, **r[key])
            for r in rows for key in ("warm", "cold", "mixed")]
    with (output / "cooling-native.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.1), layout="constrained")
    for seed, color in zip(sorted({r["seed"] for r in rows}), ("#126773", "#ac5119", "#6a5490")):
        subset = [r for r in rows if r["seed"] == seed]
        left.scatter([abs(r["warm"]["gap"]) for r in subset], [abs(r["cold"]["gap"]) for r in subset],
                     color=color, alpha=.8, s=24, label=f"Seed {seed}")
        aligned = [r for r in subset if r["cold"]["cosine_to_warm"] is not None]
        right.scatter([r["cold"]["gradient_norm"] / r["warm"]["gradient_norm"] for r in aligned],
                      [r["cold"]["cosine_to_warm"] for r in aligned], color=color, alpha=.8, s=24)
    upper = max(abs(r[k]["gap"]) for r in rows for k in ("warm", "cold")) * 1.05
    left.plot([0, upper], [0, upper], "--", color="#777", linewidth=1)
    left.set(xlabel="Absolute score gap at T=1", ylabel="Absolute score gap at T=0.35",
             title="Relaxed versus one-hot contact loss", xlim=(-.008, upper), ylim=(-.008, upper))
    left.legend(frameon=False)
    right.axvline(1, color="#888", linestyle="--", linewidth=1)
    right.axhline(0, color="#888", linewidth=1)
    right.set(xscale="log", xlabel="Cooled / warm latent gradient norm", ylabel="Cosine to warm gradient",
              title="Effect on the Protenix latent gradient", ylim=(-1.05, 1.05))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "cooling-native.png", dpi=180)
    plt.close(fig)
    for key in ("warm", "cold", "mixed"):
        print(key, dict(median_abs_gap=median(abs(r[key]["gap"]) for r in rows),
                        narrower_than_warm=sum(abs(r[key]["gap"]) < abs(r["warm"]["gap"]) for r in rows),
                        median_cosine=median(r[key]["cosine_to_warm"] for r in rows if r[key]["cosine_to_warm"] is not None)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    input_figure(json.loads(args.archive.read_bytes())["rows"], args.output)
    if args.fork:
        summarize_fork(args.fork, args.output)
    if args.native:
        summarize_native(args.native, args.output)
