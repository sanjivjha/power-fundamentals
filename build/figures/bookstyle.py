"""Shared Matplotlib style for book figures. See docs/figure-style-guide.md.

Usage in a notebook or images/chNN/src/*.py:
    from bookstyle import apply, save, COLORS, FULL, HALF
    apply()
    fig, ax = plt.subplots(figsize=FULL)
    ...
    save(fig, "fig_05_03", chapter=5)
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

DARK, ACCENT, MID, GRAY1, GRAY2, FILL = "#1F3864", "#C00000", "#5B7DB1", "#7F7F7F", "#BFBFBF", "#F2F2F2"
COLORS = {"dark": DARK, "accent": ACCENT, "mid": MID, "gray1": GRAY1, "gray2": GRAY2, "fill": FILL}
FULL = (6.0, 3.6)        # inches, full text width
HALF = (2.9, 2.4)        # inches, half width
DPI = 300
REPO = Path(__file__).resolve().parents[2]


def apply():
    """Apply the book style. Series cycle through color and line style so charts read in grayscale."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"], "font.weight": "normal",
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": GRAY1, "axes.linewidth": 0.6, "axes.grid": True,
        "grid.color": GRAY2, "grid.linewidth": 0.4, "grid.alpha": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=[DARK, MID, GRAY1, DARK]) + cycler(linestyle=["-", "--", ":", "-."]),
        "lines.linewidth": 1.4, "legend.frameon": False,
        "savefig.dpi": DPI, "figure.constrained_layout.use": True,
        "svg.fonttype": "none",
    })


def save(fig, fig_id, chapter):
    """Write fig_CC_NN.png (300 DPI) and .svg into images/chCC/."""
    out = REPO / "images" / f"ch{chapter:02d}"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{fig_id}.png", dpi=DPI)
    fig.savefig(out / f"{fig_id}.svg")
    plt.close(fig)
    return out / f"{fig_id}.png"
