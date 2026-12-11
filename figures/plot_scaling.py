"""Scalability figure (report Section 5.5).

Reads results/ivf_refresh/automated/{N,k,B}_scaling.csv (IVF rerun with the cluster-grouped kernel)
and figures/B_scaling_ghc27.csv (the other versions' B sweep), and
writes scaling.png/.pdf next to this script:
  row 1: latency vs. candidate count N      (one panel per dataset)
  row 2: latency vs. negatives per query k  (one panel per dataset)
  row 3: latency and per-query time vs. B   (Random only; run separately on ghc27)
Implementation colours / line styles from style.py.

Usage: python figures/plot_scaling.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import style
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
AUTO = HERE.parent / "results" / "ivf_refresh" / "automated"
OVERFLOW = style.IMPL_COLORS["ivf_quantized"]


def load(name, xcol):
    """{(dataset, version): [(x, latency_ms, overflowed_queries), ...]} for successful runs."""
    out = defaultdict(list)
    with open(AUTO / name) as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue  # e.g. IVF at N >= 500K on Random: largest cluster exceeds shared memory
            ovf = int(float(r["overflow_count"])) if r["overflow_count"] else 0
            out[(r["dataset"], r["version"])].append((int(r[xcol]), float(r["latency_ms"]), ovf))
    return {key: sorted(v) for key, v in out.items()}


def load_B():
    """PyTorch / Tiled Fused / Quantized from our ghc27 B sweep; IVF from the refreshed harness run."""
    out = defaultdict(list)
    with open(HERE / "B_scaling_ghc27.csv") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            if r["version"] != "ivf":
                out[r["version"]].append((int(r["B"]), float(r["latency_ms"])))
    with open(AUTO / "B_scaling.csv") as f:
        for r in csv.DictReader(f):
            if r["version"] == "ivf" and r["dataset"] == "random" and r["status"] == "ok":
                out["ivf"].append((int(r["B"]), float(r["latency_ms"])))
    return {v: sorted(pts) for v, pts in out.items()}


def log_axes(ax, xticks, xlabels, yticks, ylabels, ylim):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(xlabels)
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(ylabels)
    ax.set_ylim(*ylim)
    style.clean(ax, grid="both")


LAT_TICKS = ([0.1, 1, 10], ["0.1", "1", "10"], (0.04, 60))


def draw_row(axes, series, xticks, xlabels, xlabel):
    for ax, (ds, dname) in zip(axes, style.DATASETS):
        for v, vname in style.VERSIONS:
            pts = series.get((ds, v), [])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=vname, marker="o",
                    markersize=2.6, **style.line_style(v))
            # quantized runs where some queries overflowed the survivor buffer
            for x, y, ovf in pts:
                if ovf:
                    ax.plot([x], [y], marker="o", markersize=6.5, markerfacecolor="white",
                            markeredgecolor=OVERFLOW, markeredgewidth=1.1, zorder=5)
        log_axes(ax, xticks, xlabels, *LAT_TICKS)
        ax.set_title(dname, loc="left")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[1].set_xlabel(xlabel)
    axes[0].set_ylabel("Mining latency (ms)")


def draw_B_row(axes):
    data = load_B()
    lat, per_query, legend_slot = axes
    bs = [1, 8, 32, 128, 512]
    for v, vname in style.VERSIONS:
        pts = data.get(v, [])
        lat.plot([b for b, _ in pts], [t for _, t in pts], marker="o", markersize=2.6,
                 label=vname, **style.line_style(v))
        per_query.plot([b for b, _ in pts], [1000 * t / b for b, t in pts], marker="o",
                       markersize=2.6, label=vname, **style.line_style(v))
    log_axes(lat, bs, [str(b) for b in bs], [0.1, 1, 10, 100], ["0.1", "1", "10", "100"], (0.04, 120))
    log_axes(per_query, bs, [str(b) for b in bs], [1, 10, 100], ["1", "10", "100"], (1, 700))
    for ax in (lat, per_query):
        ax.axvline(32, color="#bbbbbb", linewidth=0.8, linestyle=":", zorder=0)
        ax.set_xlabel("Queries per batch $B$")
    lat.set_ylabel("Mining latency (ms)")
    lat.set_title("Random", loc="left")
    per_query.set_ylabel("Time per query ($\\mu$s)", labelpad=2)
    per_query.set_title("Random, per query", loc="left")
    legend_slot.axis("off")


def main():
    style.apply()
    fig, axes = plt.subplots(3, 3, figsize=(style.WIDTH, 6.0))
    # tested N = 10K, 50K, 100K, 250K, 500K, 1M (markers); only decades labelled to avoid overlap
    draw_row(axes[0], load("N_scaling.csv", "N"), [1e4, 1e5, 1e6], ["10K", "100K", "1M"],
             "Candidates $N$")
    draw_row(axes[1], load("k_scaling.csv", "k"), [1, 5, 10, 20, 50, 100],
             ["1", "5", "10", "20", "50", "100"], "Negatives per query $k$")
    draw_B_row(axes[2])

    # legend goes in the empty bottom-right slot
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=6.5,
                              markerfacecolor="white", markeredgecolor=OVERFLOW,
                              markeredgewidth=1.1))
    labels.append("Buffer overflow")
    axes[2][2].legend(handles, labels, loc="center", frameon=False, handlelength=2.4,
                      labelspacing=0.9)
    fig.tight_layout(h_pad=1.3, w_pad=1.0)
    style.save(fig, HERE, "scaling")


if __name__ == "__main__":
    main()
