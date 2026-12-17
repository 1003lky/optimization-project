"""Rebuild the paper's figures from archived or freshly generated DDPM runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


NAMES = {"sgd": "SGD", "rmsprop": "RMSprop", "adam": "Adam", "sam": "SAM"}
COLORS = {"sgd": "#196b66", "rmsprop": "#6e5497", "adam": "#2459a5", "sam": "#b34421"}
MARKERS = {"sgd": "o", "rmsprop": "s", "adam": "^", "sam": "D"}
INK = "#142d40"
STEPS = [10, 20, 30, 40, 50]


def format_axis(ax, title):
    ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=9)
    ax.set_xticks(STEPS)
    ax.set_xlim(8, 52)
    ax.set_xlabel("Updates (thousands)", labelpad=5, fontsize=9)
    ax.grid(axis="y", color="#dce5e9", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=8.5)
    for edge in ["top", "right", "left"]:
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#b8c9d2")


def plot_lines(axis, method, values):
    axis.plot(STEPS, values, color=COLORS[method], lw=1.9, marker=MARKERS[method],
              markersize=4.8, markeredgewidth=0.5, markeredgecolor="white", label=NAMES[method])


def trajectories(metrics, out, quality):
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.12))
    fig.subplots_adjust(left=.078, right=.98, bottom=.27, top=.89, wspace=.32)
    if quality:
        format_axis(axes[0], "A    Validation noise MSE")
        format_axis(axes[1], "B    Generation FID (log scale)")
        axes[0].set_yticks([.032, .036, .040, .044, .048])
        axes[0].set_ylim(.031, .0485)
        axes[1].set_yscale("log")
        axes[1].set_yticks([5, 10, 20, 50, 100, 200], labels=["5", "10", "20", "50", "100", "200"])
        axes[1].set_ylim(4.8, 220)
        axes[1].minorticks_off()
    else:
        format_axis(axes[0], "A    Batches with a conflict")
        format_axis(axes[1], "B    Mean |cosine| among conflicts")
        axes[0].set_ylim(0, 100)
        axes[0].set_yticks([0, 25, 50, 75, 100])
        axes[0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        axes[1].set_ylim(0, .17)
        axes[1].set_yticks([0, .04, .08, .12, .16])
    for method in NAMES:
        rows = metrics["methods"][method]["windows"]
        if quality:
            left = [row["loss_mean"] for row in rows]
            right = [row["fid_mean"] for row in rows]
        else:
            left = [row["training"]["any_pct"] for row in rows]
            right = [row["training"]["mean_abs_negative_cosine"] for row in rows]
        plot_lines(axes[0], method, left)
        plot_lines(axes[1], method, right)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False,
               ncol=4, fontsize=9, handletextpad=.45, columnspacing=2.5, borderaxespad=.12)
    fig.savefig(out, dpi=320, facecolor="white")
    plt.close(fig)


def samples(folder, out):
    with np.load(folder / "sample_panels.npz") as images:
        fig, axes = plt.subplots(4, 1, figsize=(7.15, 1.68))
        fig.subplots_adjust(left=.128, right=.997, bottom=.005, top=.995, hspace=.095)
        for ax, method in zip(axes, NAMES):
            # Positions 0, 1 and 2 cycle through the three training seeds.
            panel = images[f"{method}_50000"][:17]
            ax.imshow(np.concatenate(panel, axis=1), cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest", aspect="equal")
            ax.text(-.018, .5, NAMES[method], va="center", ha="right", weight="bold",
                    color=COLORS[method], fontsize=9.3, transform=ax.transAxes)
            ax.set_axis_off()
        fig.savefig(out, dpi=320, facecolor="white")
        plt.close(fig)


def pair_map(folder, out):
    with (folder / "checkpoints.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if int(r["iteration"]) == 50000]
    pairs = ["AB", "AC", "AD", "BC", "BD", "CD"]
    rates = np.array([[sum(int(r["train_" + p]) for r in rows if r["optimizer"] == m)
                       / 300 for p in pairs] for m in NAMES])
    fig, ax = plt.subplots(figsize=(7.15, 1.85))
    fig.subplots_adjust(left=.137, right=.997, bottom=.03, top=.81)
    ax.imshow(rates, vmin=0, vmax=50, aspect="auto", cmap="GnBu")
    ax.set_xticks(range(6), labels=pairs, weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(4), labels=list(NAMES.values()))
    ax.tick_params(length=0, pad=6, labelsize=9.5)
    for i in range(4):
        for j in range(6):
            value = rates[i, j]
            ax.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=9.5,
                    color="white" if value > 33 else INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(out, dpi=320, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.audit.open(encoding="utf-8-sig") as f:
        metrics = json.load(f)
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    samples(args.results, args.output / "samples.png")
    trajectories(metrics, args.output / "geometry.png", False)
    trajectories(metrics, args.output / "quality.png", True)
    pair_map(args.results, args.output / "pairs.png")


if __name__ == "__main__":
    main()
