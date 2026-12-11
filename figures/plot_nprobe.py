"""IVF parameter-sweep figures (report Section 5.3).

Reads results/ivf_refresh/automated/sweep.csv and selected.json (IVF rerun with the
cluster-grouped kernel) and writes, next to this script:
  ivfrecallnprobe.png/.pdf   Recall@10 vs. nprobe, one line per cluster count C
  ivflatencynprobe.png/.pdf  mining latency vs. nprobe, one line per cluster count C
One panel per dataset.

Usage: python figures/plot_nprobe.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import style
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
AUTO = HERE.parent / "results" / "ivf_refresh" / "automated"
PROBES = [1, 2, 4, 8, 16, 32, 64, 128]
MARKERS = ["o", "s", "^", "D"]


def load():
    data = defaultdict(list)  # (dataset, C) -> [(nprobe, latency, recall)]
    with open(AUTO / "sweep.csv") as f:
        for r in csv.DictReader(f):
            if r["version"] == "ivf" and r["status"] == "ok":
                data[(r["dataset"], int(r["C"]))].append(
                    (int(r["nprobe"]), float(r["latency_ms"]), float(r["recall"])))
    selected = {r["dataset"]: (int(r["C"]), int(r["nprobe"]))
                for r in json.loads((AUTO / "selected.json").read_text()) if r["version"] == "ivf"}
    return {key: sorted(v) for key, v in data.items()}, selected


def figure(data, selected, metric):
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH, 2.35), sharey=True)
    col = 2 if metric == "recall" else 1
    for ax, (ds, dname) in zip(axes, style.DATASETS):
        clusters = sorted(C for d, C in data if d == ds)
        for i, C in enumerate(clusters):
            pts = data[(ds, C)]
            ax.plot([p[0] for p in pts], [p[col] for p in pts], color=style.PALETTE[i],
                    marker=MARKERS[i], markersize=3.2, linewidth=1.4, label=f"$C$ = {C}")
        if metric == "recall":
            ax.axhline(0.95, color="black", linewidth=0.8, linestyle="--", zorder=0)
            ax.set_ylim(0, 1.04)
        else:
            ax.set_yscale("log")
            ax.set_ylim(0.05, 40)
            ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticklabels(["0.1", "1", "10"])
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(PROBES))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(p) for p in PROBES])
        ax.set_title(dname, loc="left")
        # recall legends go where each panel is empty (Random's curves rise late, so top left)
        legend_loc = "upper left" if metric == "latency" or ds == "random" else "lower right"
        anchor = (0, 0.9) if metric == "recall" and ds == "random" else None  # below the 0.95 line
        ax.legend(loc=legend_loc, bbox_to_anchor=anchor, frameon=False,
                  fontsize=7, handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
        style.clean(ax, grid="both")
    axes[1].set_xlabel("Clusters searched per query (nprobe)")
    axes[0].set_ylabel("Recall@10" if metric == "recall" else "Mining latency (ms)")
    fig.tight_layout(w_pad=1.0)
    return fig


def main():
    style.apply()
    data, selected = load()
    style.save(figure(data, selected, "recall"), HERE, "ivfrecallnprobe")
    style.save(figure(data, selected, "latency"), HERE, "ivflatencynprobe")


if __name__ == "__main__":
    main()
