"""Profiling figures for the report.

Reads results/ivf_refresh/profiling/*.csv and writes, next to this script:
  breakdown.png/.pdf     share of mining time per stage (Section 5.6)
  memory.png/.pdf        GPU memory per allocation type (Section 5.7)
  amortization.png/.pdf  amortized cost per query vs. queries served (Section 5.8, optional)

Colours from style.py (blue, orange, green, red in order).
Usage: python figures/plot_profiling.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import style
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
PROF = HERE.parent / "results" / "ivf_refresh" / "profiling"  # original results, IVF rows rerun (grouped kernel)
C = style.IMPL_COLORS


def read(name):
    with open(PROF / name) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 5.6 execution breakdown
# ---------------------------------------------------------------------------

# Each implementation's profiled stages, grouped into at most four segments:
# (label, profiler stage names); coloured blue, orange, green, red in order.
# "comparison_rebuild" is the final top-k merge.
STAGE_GROUPS = {
    "pytorch": [
        ("Similarity (matmul)", ["similarity"]),
        ("Label masking", ["label_masking"]),
        ("Top-$k$", ["topk"]),
    ],
    "tiled_fused": [
        ("Fused similarity + local top-$k$", ["fused_similarity_topk"]),
        ("Merge", ["comparison_rebuild"]),
    ],
    "ivf": [
        ("Selection + grouping", ["cluster_selection", "query_grouping"]),
        ("Cluster scan", ["cluster_scan"]),
        ("Merge", ["comparison_rebuild"]),
    ],
    "ivf_quantized": [
        ("IVF threshold", ["cluster_selection", "query_grouping", "cluster_scan",
                                 "ivf_comparison_rebuild", "threshold_extraction"]),
        ("INT8 screening", ["int8_screening"]),
        ("FP32 verify", ["fp32_verification", "sparse_topk"]),  # includes final top-k
        ("Other", ["query_quantization", "overflow_fallback"]),
    ],
}


def breakdown_figure():
    ms = defaultdict(float)
    for r in read("execution_breakdown.csv"):
        ms[(r["dataset"], r["version"], r["stage"])] = float(r["stage_ms"])

    fig, axes = plt.subplots(2, 2, figsize=(style.WIDTH, 3.2))
    for ax, (v, vname) in zip(axes.flat, style.VERSIONS):
        groups = STAGE_GROUPS[v]
        ys = list(range(len(style.DATASETS)))[::-1]  # Random on top
        for y, (ds, _) in zip(ys, style.DATASETS):
            vals = [sum(max(ms[(ds, v, s)], 0.0) for s in stages) for _, stages in groups]
            total = sum(vals)
            left = 0.0
            for (label, _), val, color in zip(groups, vals, style.BLOCKS):
                pct = 100 * val / total
                ax.barh(y, pct, left=left, height=0.62, color=color, edgecolor="white",
                        linewidth=0.8, label=label if y == ys[0] else None)
                if pct >= 9:
                    ax.text(left + pct / 2, y, f"{pct:.0f}%", ha="center", va="center",
                            fontsize=7, color="white" if style.is_dark(color) else "black")
                left += pct
        ax.set_yticks(ys)
        ax.set_yticklabels([name for _, name in style.DATASETS])
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.tick_params(axis="y", length=0)
        ax.set_title(vname, loc="left", pad=15)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(groups), frameon=False,
                  fontsize=6.5, handlelength=0.9, handletextpad=0.3, columnspacing=0.7,
                  borderaxespad=0.1)
        style.clean(ax, grid="x")
    fig.supxlabel("Share of mining time", fontsize=9)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    return fig


# ---------------------------------------------------------------------------
# 5.7 memory
# ---------------------------------------------------------------------------

MEM_KINDS = [  # (label, colour)
    ("FP32 candidate embeddings", style.SHARED),
    ("Similarity matrix + mask (PyTorch)", style.tint(C["pytorch"])),
    ("INT8 copy (Quantized)", style.tint(C["ivf_quantized"])),
    ("Other", "#8c8c8c"),
]


def memory_kind(alloc):
    a = alloc.lower()
    if "quant" in a or "scales" in a or "errors" in a:
        return MEM_KINDS[2][0]
    if a in ("similarity_matrix", "label_mask"):
        return MEM_KINDS[1][0]
    if a.endswith("candidates"):
        return MEM_KINDS[0][0]
    return MEM_KINDS[3][0]


def memory_figure():
    mib = defaultdict(float)
    for r in read("memory_breakdown.csv"):
        mib[(r["dataset"], r["version"], memory_kind(r["allocation"]))] += float(r["MiB"])

    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH, 2.2), sharey=True)
    for ax, (ds, dname) in zip(axes, style.DATASETS):
        ys = list(range(len(style.VERSIONS)))[::-1]
        totals = []
        for y, (v, _) in zip(ys, style.VERSIONS):
            left = 0.0
            for kind, color in MEM_KINDS:
                val = mib[(ds, v, kind)]
                ax.barh(y, val, left=left, height=0.62, color=color, edgecolor="white",
                        linewidth=0.8)
                left += val
            totals.append((y, left))
        top = max(t for _, t in totals)
        for y, t in totals:
            ax.text(t + top * 0.02, y, f"{t:.0f}", va="center", fontsize=7)
        ax.set_xlim(0, top * 1.18)
        ax.set_yticks(ys)
        ax.set_yticklabels([name for _, name in style.VERSIONS])
        ax.tick_params(axis="y", length=0)
        ax.set_title(dname, loc="left")
        style.clean(ax, grid="x")
    axes[1].set_xlabel("GPU memory allocated (MiB)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in MEM_KINDS]
    fig.legend(handles, [k for k, _ in MEM_KINDS], loc="upper center", ncol=4, frameon=False,
               fontsize=7.5, handlelength=1.0, columnspacing=1.2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.0)
    return fig


# ---------------------------------------------------------------------------
# 5.8 amortization (optional)
# ---------------------------------------------------------------------------

def amortization_figure():
    series = defaultdict(list)
    for r in read("amortization.csv"):
        series[(r["dataset"], r["version"])].append(
            (int(r["queries_processed"]), float(r["amortized_ms_per_query"])))
    breakeven = {r["dataset"]: int(r["break_even_queries"]) for r in read("break_even.csv")
                 if r["version"] == "ivf_quantized" and r["compared_against"] == "pytorch"}

    red = C["ivf_quantized"]
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH, 2.4), sharey=True)
    for ax, (ds, dname) in zip(axes, style.DATASETS):
        for v, vname in style.VERSIONS:
            pts = sorted(series[(ds, v)])
            ax.plot([q for q, _ in pts], [t for _, t in pts], label=vname, **style.line_style(v))
        q = breakeven[ds]
        t = min(series[(ds, "pytorch")], key=lambda p: abs(p[0] - q))[1]
        ax.plot([q], [t], marker="o", markersize=4.5, color=red, markeredgecolor="white",
                markeredgewidth=0.8, zorder=5)
        ax.annotate(f"{q / 1000:.0f}K", (q, t), xytext=(-5, -5), textcoords="offset points",
                    ha="right", va="top", fontsize=7, color=red)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(32, 4.2e6)
        ax.xaxis.set_major_locator(FixedLocator([1e2, 1e3, 1e4, 1e5, 1e6]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([1e-2, 1e-1, 1, 10, 100, 1000]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(dname, loc="left")
        style.clean(ax, grid="both")
    axes[0].set_ylabel("Amortized time per query (ms)")
    axes[1].set_xlabel("Queries served before rebuilding the index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, handlelength=2.2,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.0)
    return fig


def main():
    style.apply()
    style.save(breakdown_figure(), HERE, "breakdown")
    style.save(memory_figure(), HERE, "memory")
    style.save(amortization_figure(), HERE, "amortization")


if __name__ == "__main__":
    main()
