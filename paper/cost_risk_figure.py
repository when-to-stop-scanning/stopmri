"""Acquisition cost against held-out violation on every split (cost-risk figure of the appendix).

    python paper/decision_rules.py results/central --out results/decision_rules.csv
    python paper/cost_risk_figure.py results/decision_rules.csv results/cost_risk.pdf

One panel per dataset. Small markers are the splits and large markers their means, for sequential
stopping, the one-shot decision, the level-wise cascade and the optimized fixed protocol. The dashed
line marks alpha.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patheffects

from stopmri import config

DATASETS = {"fastmri": "fastMRI", "m4raw": "M4Raw"}
FIXED = "Optimized fixed mixture"
# Marker, color, and the offset in points of the label from the split mean.
SERIES = {
    "Sequential stopping": ("o", "#2a78d6", (8, -3)),
    "One-shot after first increment": ("s", "#eb6834", (8, 5)),
    "Level-wise cascade": ("^", "#1baf7a", (9, -9)),
    FIXED: ("D", "#898781", (8, 7)),
}
# The M4Raw means lie close together, so three of its labels are placed by hand.
M4RAW_LABELS = {
    "Sequential stopping": ((-9, -3), "right"),
    "One-shot after first increment": ((11, -7), "left"),
    FIXED: ((8, 12), "left"),
}
INK, MUTED, RULE, GRID = "#52514e", "#898781", "#c3c2b7", "#e1e0d9"


def split_points(results):
    """Violation in percent and cost on every split, for each series of the figure."""
    # Every rule is compared with the same fixed protocol, so one rule's rows hold it.
    fixed = results[results.rule == "Sequential stopping"]
    fixed = fixed.assign(rule=FIXED, violation=fixed.fixed_violation, cost=fixed.fixed_cost)
    points = pd.concat([results[results.rule.isin(SERIES)], fixed])
    return points.assign(violation=100 * points.violation)[["dataset", "rule", "violation", "cost"]]


def draw(points, alpha=config.ALPHA):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.8, 2.45))
    for ax, (dataset, title) in zip(axes, DATASETS.items()):
        for name, (marker, color, offset) in SERIES.items():
            splits = points[(points.dataset == dataset) & (points.rule == name)]
            mean = splits.violation.mean(), splits.cost.mean()
            ax.scatter(splits.violation, splits.cost, s=9, marker=marker, color=color, alpha=0.28,
                       linewidths=0, zorder=2)
            ax.scatter(*mean, s=64, marker=marker, color=color, edgecolor="white", linewidths=1.2,
                       zorder=4, label=name)
            side = "left"
            if dataset == "m4raw" and name in M4RAW_LABELS:
                offset, side = M4RAW_LABELS[name]
            ax.annotate(name, mean, xytext=offset, textcoords="offset points", ha=side, fontsize=7.5,
                        color=INK, zorder=5,
                        path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")])
        ax.axvline(100 * alpha, color=RULE, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(100 * alpha, ax.get_ylim()[1], f" target {100 * alpha:g}%", fontsize=7.5, color=MUTED,
                va="top", ha="left")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Held-out violation (%)", fontsize=9)
        ax.set_xlim(left=0)
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(RULE)
        ax.tick_params(colors=INK, labelsize=8)
    axes[0].set_ylabel("Mean cost (full acquisitions)", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(SERIES), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path, help="CSV file written by decision_rules.py --out")
    p.add_argument("figure", type=Path, help="output file, for example results/cost_risk.pdf")
    p.add_argument("--alpha", type=float, default=config.ALPHA, help="alpha of the decision rules")
    args = p.parse_args(argv)

    fig = draw(split_points(pd.read_csv(args.results)), args.alpha)
    fig.savefig(args.figure, bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
