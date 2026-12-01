"""Build the VAE methods figures from an analytical null and saved run evidence.

Run with Python, Matplotlib and NumPy. Use --dbmol to refresh the compact
evidence JSON from the original saved experiment outputs. No models are run.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#192F38", "#465C66", "#D3DCDE"
TEAL, VIOLET, BLUE, RUST = "#006B65", "#704492", "#305F8B", "#995019"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def write(fig, name):
    directory = HERE / "figures"
    directory.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{ext}", dpi=210, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def log10_bound(n):
    """Connected and max degree <=6 imply n-1 <= present edges <= 3n."""
    pairs = math.comb(n, 2)
    terms = [math.log(math.comb(pairs, m)) + m * math.log(4) - pairs * math.log(5)
             for m in range(n - 1, min(3 * n, pairs) + 1)]
    peak = max(terms)
    return (peak + math.log(sum(math.exp(x - peak) for x in terms))) / math.log(10)


def search_space():
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 2.85), layout="constrained")
    n = np.arange(2, 51)
    left.plot(n, n * np.log10(20), color=TEAL, lw=2, label="Protein sequence")
    left.plot(n, n * np.log10(6) + n * (n - 1) / 2 * np.log10(5), color=VIOLET, lw=2,
              label="Neutral molecular graph")
    left.axvline(25, color=GRID, lw=1)
    left.scatter([25, 25], [25 * np.log10(20), 25 * np.log10(6) + 300 * np.log10(5)],
                 color=[TEAL, VIOLET], zorder=3)
    left.set(xlabel="Residues or heavy atoms", ylabel="log₁₀ of labeled assignments")
    left.legend(frameon=False, loc="upper left", fontsize=9)
    right.plot(n, [log10_bound(int(i)) for i in n], color=RUST, lw=2)
    right.scatter([25], [log10_bound(25)], color=RUST, zorder=3)
    right.annotate(r"$N=25$  ·  $3.1\times10^{-93}$", (25, log10_bound(25)),
                   xytext=(29, -46), arrowprops={"arrowstyle": "-", "color": MUTED},
                   color=RUST, fontsize=9)
    right.set(xlabel="Heavy atoms", ylabel="log₁₀ upper bound on validity")
    for ax, panel in [(left, "A   Discrete assignments"), (right, "B   Uniform graph draws")]:
        ax.set_title(panel, loc="left", fontweight="bold")
        ax.grid(axis="y", color=GRID, alpha=.75)
        ax.set_axisbelow(True)
    write(fig, "search_space")


def canvas(size, ylim):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=.014, right=.986, top=.984, bottom=.02)
    ax.set(xlim=(0, 100), ylim=ylim)
    ax.axis("off")
    return fig, ax


def tint(color, weight):
    return tuple(1 - weight * (1 - v) for v in to_rgb(color))


def label(ax, x, y, line, color=INK, size=10, bold=False, align="center"):
    ax.text(x, y, line, ha=align, va="center", color=color, fontsize=size,
            fontweight="bold" if bold else "normal")


def arrow(ax, a, b, color=MUTED, both=False, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<->" if both else "-|>",
                                mutation_scale=11, lw=1.25, color=color,
                                linestyle="--" if dashed else "-", shrinkA=1, shrinkB=1))


def prism(ax, x, y, width, height, color, depth=1.25):
    dy = depth * .6
    ax.add_patch(Rectangle((x, y), width, height, fc=tint(color, .18), ec=color, lw=1))
    ax.add_patch(Polygon([(x, y+height), (x+depth, y+height+dy),
                          (x+width+depth, y+height+dy), (x+width, y+height)],
                         fc=tint(color, .32), ec=color, lw=1))
    ax.add_patch(Polygon([(x+width, y), (x+width+depth, y+dy),
                          (x+width+depth, y+height+dy), (x+width, y+height)],
                         fc=tint(color, .70), ec=color, lw=1))
    for dy in np.linspace(0, height, 5)[1:-1]:
        ax.plot([x, x+width], [y+dy, y+dy], color=color, alpha=.32, lw=.55)


def stack(ax, start, y, count, width, height, color, gap=3.2):
    for j in range(count):
        prism(ax, start + gap * j, y, width, height, color)


def architecture():
    fig, ax = canvas((10.2, 4.2), (0, 41))
    label(ax, 1, 39.1, "ENCODER", TEAL, 11, True, "left")
    label(ax, 1, 22.1, "DECODER", BLUE, 11, True, "left")
    for y in (37.45, 20.45):
        ax.plot([1, 99], [y, y], color=GRID, lw=.85)
    for x, name, subtitle in [
        (8, "Canonical graph", "Atoms, charges, bonds"),
        (25.5, "4 message layers", "50 × 96 states"),
        (45, "3 attention blocks", "10 heads × 24"),
        (64.2, "Flatten + dense", "4,800 → 320 → 320 → 320"),
        (82.1, "Posterior heads", "320 → 256 each"),
        (95, "Latent z", "256 values"),
    ]:
        label(ax, x, 35.4, name, size=10, bold=True)
        label(ax, x, 26.6, subtitle, MUTED, size=8.3)
    prism(ax, 5.1, 28.6, 4, 3.85, TEAL)
    stack(ax, 19.5, 28.6, 4, 1.65, 4.5, TEAL)
    stack(ax, 40, 28.6, 3, 2.1, 4.5, BLUE)
    stack(ax, 59.1, 28.9, 3, 2.15, 3.8, RUST)
    prism(ax, 79.5, 28.0, 3, 2.1, VIOLET)
    prism(ax, 79.5, 31.1, 3, 2.1, VIOLET)
    label(ax, 86, 32, "μ", VIOLET, 9)
    label(ax, 86.5, 28.8, "log σ²", VIOLET, 8.5)
    prism(ax, 92, 29.5, 4.7, 2.4, VIOLET)
    for x0, x1 in [(10.6, 19), (32.7, 39.4), (50.4, 58.6), (70, 78.5), (89.4, 91.6)]:
        arrow(ax, (x0, 30.7), (x1, 30.7))

    labels = [(13, "Slot + pair init", BLUE), (35, "4 coupled rounds", BLUE),
              (59, "3 gated message rounds", RUST), (78, "2 bond-attention blocks", VIOLET),
              (95, "Output logits", INK)]
    for x, name, color in labels:
        label(ax, x, 18.4, name, color, 9.4, True)
    label(ax, 2, 13.6, "z", VIOLET, 13, True)
    arrow(ax, (3.7, 13.4), (9, 13.4), VIOLET)
    for y, hue in [(11.5, BLUE), (4.4, VIOLET)]:
        prism(ax, 10, y, 3.5, 4.1, hue)
        stack(ax, 28.4, y, 4, 1.65, 4.1, hue, 3.25)
        stack(ax, 53.5, y, 3, 1.85, 4.1, RUST, 3.7)
        for x0, x1 in [(15.1, 27.6), (41.5, 52.9)]:
            arrow(ax, (x0, y+1.95), (x1, y+1.95), hue)
    for x in (30.3, 33.55, 36.8, 40.05, 55.3, 59, 62.7):
        arrow(ax, (x, 9.2), (x, 11.1), BLUE if x < 45 else RUST, both=True)
    arrow(ax, (64.5, 6.35), (73.3, 6.35), VIOLET)
    stack(ax, 74.3, 4.4, 2, 2.4, 4.1, VIOLET, 4.9)
    arrow(ax, (83.5, 6.35), (86.4, 6.35), VIOLET)
    arrow(ax, (64.5, 13.45), (87, 14.5), BLUE)
    arrow(ax, (82.7, 14.26), (87, 11.7), TEAL)
    label(ax, 99, 14.5, "Atoms   50 × 10", BLUE, 8.7, align="right")
    label(ax, 99, 11.7, "Charges   50 × 5", TEAL, 8.7, align="right")
    label(ax, 99, 6.35, "Bonds   50 × 50 × 5", VIOLET, 8.6, align="right")
    label(ax, 14.9, 1.9, "50 × 96 atoms  /  50 × 50 × 48 pairs", MUTED, 7.9)
    label(ax, 41, 1.9, "Triangle pair updates in all 7 refinement rounds", MUTED, 8.2)
    label(ax, 79.5, 1.9, "Incident pairs share an endpoint", MUTED, 8.2)
    write(fig, "architecture")


def flow_box(ax, x, y, w, h, items, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.22,rounding_size=.7",
                                fc=tint(color, .075), ec=tint(color, .52), lw=.9))
    label(ax, x+w/2, y+h*.68, items[0], color, 10, True)
    label(ax, x+w/2, y+h*.30, items[1], MUTED, 8.4)


def gradient_path():
    fig, ax = canvas((9.6, 2.35), (0, 25))
    args = [(1, 14, ("Latent z", "256 coordinates"), VIOLET),
            (20, 16, ("Frozen decoder", "Atom and pair logits"), BLUE),
            (41, 19, ("Relaxed molecule", "Softmax + slot policy"), TEAL),
            (66, 16, ("Frozen scorer", "Contact or DBMol"), RUST),
            (88, 11, ("Loss L", "Scalar"), RUST)]
    for x, w, items, color in args:
        flow_box(ax, x, 16, w, 7, items, color)
    for a, b in zip(args, args[1:]):
        arrow(ax, (a[0]+a[1]+.5, 19.5), (b[0]-.65, 19.5))
    arrow(ax, (93.5, 15.7), (93.5, 10.1), VIOLET, dashed=True)
    arrow(ax, (93.5, 9.7), (8, 9.7), VIOLET, dashed=True)
    arrow(ax, (8, 9.7), (8, 15.7), VIOLET, dashed=True)
    label(ax, 30, 11.55, "Backpropagate to the latent", VIOLET, 9)
    flow_box(ax, 32, .8, 37, 5.5, ("Discrete evaluation", "Argmax or sample → validate → fresh score"), TEAL)
    arrow(ax, (51, 15.65), (51, 6.65), TEAL)
    write(fig, "latent_gradient")


def read_evidence(root):
    records = root / "outputs" / "hpc-results"
    metrics = records / "ipsae-20261111-a02" / "baseline" / "arms" / "latent" / "metrics.jsonl"
    rows = [json.loads(row) for row in metrics.read_text(encoding="utf-8").splitlines()]
    pooled = records / "protenix-latent-landscape-20261104a" / "native-pooled-readouts.json"
    return {
        "boltz_source": metrics.relative_to(root).as_posix(),
        "boltz_rows": [[r["step"], r["score"]["binding_loss"]] for r in rows],
        "protenix_source": pooled.relative_to(root).as_posix(),
        "protenix_rows": json.loads(pooled.read_text(encoding="utf-8")),
    }


def scorer_evidence(evidence):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 2.87), layout="constrained")
    x, y = np.array(evidence["boltz_rows"]).T
    left.plot(x, y, color=BLUE, lw=.95)
    left.scatter([0, 500], [y[0], y[-1]], s=18, color=BLUE, zorder=5)
    left.set(xlabel="Latent updates", ylabel="Relaxed DBMol loss")
    rows = sorted([r for r in evidence["protenix_rows"] if r["radius"] == .1],
                  key=lambda row: row["temperature"])
    temperatures = [str(r["temperature"]) for r in rows]
    outcomes = [("Lower relaxed loss", "improves", TEAL),
                ("Changed fixed-slot graph", "fixed_changes", BLUE),
                ("Valid fixed-slot output", "fixed_valid", RUST)]
    for j, (name, key, color) in enumerate(outcomes):
        offsets = np.arange(len(rows)) + .245 * (j-1)
        counts = [r[key] for r in rows]
        right.bar(offsets, counts, width=.22, color=color, label=name)
        right.bar_label(right.containers[-1], fontsize=8, padding=2)
    right.set(xlabel="Decoder temperature",
              ylabel="Starts out of 5", xticks=range(3), xticklabels=temperatures, ylim=(0, 5.85),
              yticks=range(6))
    right.legend(frameon=False, fontsize=8, loc="upper center",
                 bbox_to_anchor=(.5, -.26), ncols=2, columnspacing=1.)
    for ax, title in [(left, "A   Boltz-2  ·  fixed-pose composite"),
                      (right, "B   Protenix-Tiny  ·  one descent step")]:
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color=GRID, alpha=.65)
        ax.set_axisbelow(True)
    write(fig, "scorer_evidence")


def motifs():
    fig, ax = canvas((9.4, 1.85), (0, 19))
    center = np.array([13., 9.])
    angles = np.linspace(0, 2*np.pi, 7) + np.pi/6
    ring = center + np.column_stack((np.cos(angles), np.sin(angles))) * 6.6
    ax.plot(*ring.T, color=TEAL, lw=1.6)
    ax.add_patch(plt.Circle(center, 3.1, fill=False, ec=TEAL, lw=1.1))
    label(ax, 25, 11, "Aromatic ring", TEAL, 12, True, "left")
    label(ax, 25, 7, "Coordinated decisions around a cycle", MUTED, 8.8, align="left")
    ax.plot([55, 61, 66], [6, 9, 6], color=RUST, lw=1.6)
    ax.plot([60.5, 60.5], [9.2, 13.9], color=RUST, lw=1.25)
    ax.plot([61.7, 61.7], [9.2, 13.9], color=RUST, lw=1.25)
    label(ax, 61.15, 16.3, "O", RUST, 11, True)
    label(ax, 68.0, 5.5, "N", RUST, 11, True)
    label(ax, 75, 11, "Amide", RUST, 12, True, "left")
    label(ax, 75, 7, "Coupled atom and bond labels", MUTED, 8.8, align="left")
    write(fig, "motifs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbmol", type=Path, help="DBMol Exploratory checkout with saved results")
    args = parser.parse_args()
    path = HERE / "figure_evidence.json"
    if args.dbmol:
        path.write_text(json.dumps(read_evidence(args.dbmol), separators=(",", ":")) + "\n", encoding="utf-8")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    search_space()
    architecture()
    gradient_path()
    motifs()
    scorer_evidence(evidence)
    print(f"25 atoms: P(valid) <= {10 ** log10_bound(25):.5g} under the declared null")


if __name__ == "__main__":
    main()
