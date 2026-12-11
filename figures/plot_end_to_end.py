"""End-to-end comparison figure (report Section 5.4).

Reads results/ivf_refresh/automated/end_to_end.csv (original results with IVF rerun
using the cluster-grouped kernel) and writes e2e_combined.png/.pdf next to this script:
  (a) mining latency of the four final implementations, (b) speedup over PyTorch.
Implementations on the x-axis, one bar per dataset (dataset colours from style.py),
like the optimization-progression figure.

Usage: python figures/plot_end_to_end.py
"""
import csv
from pathlib import Path

import style
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "results" / "ivf_refresh" / "automated" / "end_to_end.csv"

LABELS = {"pytorch": "PyTorch", "tiled_fused": "Tiled\nFused", "ivf": "IVF",
          "ivf_quantized": "Quantized\nPruning"}
VERSIONS = [v for v, _ in style.VERSIONS]
BAR_W = 0.26
GAP = 0.015  # white gap between neighbouring bars, in axis units


def load():
    with open(CSV) as f:
        return {(r["dataset"], r["version"]): float(r["latency_ms"]) for r in csv.DictReader(f)}


def bar_x(i, j):
    """x position of dataset j's bar in group i."""
    return i + (j - 1) * (BAR_W + GAP)


def finish(ax, versions):
    style.clean(ax)
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels([LABELS[v] for v in versions])
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlim(-0.6, len(versions) - 0.4)


def draw_latency(ax, data):
    for j, (ds, name) in enumerate(style.DATASETS):
        ax.bar([bar_x(i, j) for i in range(len(VERSIONS))], [data[(ds, v)] for v in VERSIONS],
               width=BAR_W, color=style.DATASET_COLORS[ds], edgecolor="white", linewidth=0.8,
               label=name)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 20)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_ylabel("Mining latency (ms)")
    finish(ax, VERSIONS)


def draw_speedup(ax, data):
    versions = VERSIONS[1:]
    for j, (ds, name) in enumerate(style.DATASETS):
        xs = [bar_x(i, j) for i in range(len(versions))]
        ys = [data[(ds, "pytorch")] / data[(ds, v)] for v in versions]
        # bars grow from the 1x line: up = faster than PyTorch, down = slower
        ax.bar(xs, [y - 1 for y in ys], bottom=1, width=BAR_W, color=style.DATASET_COLORS[ds],
               edgecolor="white", linewidth=0.8, label=name)
        for x, y in zip(xs, ys):
            above = y >= 1
            # short labels so neighbouring bars don't collide; 2 digits for slowdowns (0.18)
            ax.text(x, y * (1.08 if above else 0.92), f"{y:.1f}" if above else f"{y:.2f}",
                    ha="center", va="bottom" if above else "top", fontsize=6.5)
    ax.axhline(1, color="black", linewidth=0.8, linestyle="--")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 25)
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}$\\times$" for t in ticks])
    ax.set_ylabel("Speedup over PyTorch")
    finish(ax, versions)


def main():
    style.apply()
    data = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.WIDTH, 2.4),
                               gridspec_kw={"width_ratios": [0.85, 1.15]})
    draw_latency(a, data)  # latencies are already in the report's table: no value labels
    draw_speedup(b, data)
    for ax, tag in ((a, "(a)"), (b, "(b)")):
        ax.set_title(tag, loc="left", pad=4)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               handlelength=1.6, columnspacing=2.0, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.0)
    style.save(fig, HERE, "e2e_combined")


if __name__ == "__main__":
    main()
