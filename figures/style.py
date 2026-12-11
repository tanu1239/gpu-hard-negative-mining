"""Shared look for every report figure, so colours mean the same thing everywhere.

One colour scheme everywhere (matches the optimization-progression figure):
PALETTE = blue, orange, green, red, used in that order for whatever a figure distinguishes:
  datasets         Random blue, GloVe orange, SIFT green
  implementations  PyTorch blue, Tiled Fused orange, IVF green, Quantized Pruning red
  stages / memory  1st blue, 2nd orange, 3rd green, 4th red

Figures are 6.5 in wide (the report's \\linewidth), so fonts come out at their real size
when the PNG is included at width=\\linewidth.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

WIDTH = 6.5  # inches = \linewidth with 1 in margins on letter paper

DATASETS = [("random", "Random"), ("glove", "GloVe"), ("sift", "SIFT")]
PALETTE = ["#3b75af", "#ef8636", "#519e3e", "#c53a32"]  # blue, orange, green, red
DATASET_COLORS = {"random": PALETTE[0], "glove": PALETTE[1], "sift": PALETTE[2]}

VERSIONS = [
    ("pytorch", "PyTorch"),
    ("tiled_fused", "Tiled Fused"),
    ("ivf", "IVF"),
    ("ivf_quantized", "Quantized Pruning"),
]
IMPL_COLORS = {v: PALETTE[i] for i, (v, _) in enumerate(VERSIONS)}
# line styles double the colour encoding (print / colour-blind readers)
IMPL_LINES = {
    "pytorch": dict(linestyle="-", linewidth=1.3),
    "tiled_fused": dict(linestyle=(0, (4, 2)), linewidth=1.5),
    "ivf": dict(linestyle=(0, (1.2, 1.6)), linewidth=1.8),
    "ivf_quantized": dict(linestyle="-", linewidth=1.9),
}
GRID = "#e6e6e6"


def line_style(version):
    return dict(color=IMPL_COLORS[version], **IMPL_LINES[version])


def tint(color, amount=0.7):
    """Mix colour with white (amount=1 -> colour itself). Big stacked blocks use tints so they
    aren't as loud as the full-strength line / bar colours."""
    r, g, b = to_rgb(color)
    return (1 - amount + amount * r, 1 - amount + amount * g, 1 - amount + amount * b)


BLOCKS = [tint(c) for c in PALETTE]  # stacked-bar segment colours, same hue order
SHARED = "#d9d9d9"  # memory every implementation holds (FP32 candidates)


def is_dark(rgb):
    r, g, b = to_rgb(rgb)
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.55


def apply():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def clean(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, here, name):
    for ext in ("png", "pdf"):
        fig.savefig(here / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    # flatten to plain RGB: an alpha channel adds a soft mask to the PDF that some viewers
    # (e.g. Overleaf's preview) render slowly or not at all
    from PIL import Image
    png = here / f"{name}.png"
    Image.open(png).convert("RGB").save(png, dpi=(300, 300))
    print("wrote", here / f"{name}.png")
