"""A shared vertical timeline for the "State of the art and practice" sections.

Each event is (year, label, kind), where kind is "research", "field", "standard" (a standard or
industry guideline, drawn as an open circle), or "patent". Events run
top to bottom in time, one row each, so that events in the same year never collide.
"""
import matplotlib.pyplot as plt
from bookstyle import apply, save, COLORS, FULL

KIND_COLOR = {"research": COLORS["dark"], "field": COLORS["mid"], "standard": COLORS["dark"], "patent": COLORS["gray1"]}
KIND_LABEL = {"research": "Research", "field": "Field result", "standard": "Standard or guideline", "patent": "Patent"}
KIND_FACE = {"standard": "white"}


def timeline(events, fig_id, chapter, row_in=0.2):
    apply()
    events = sorted(events, key=lambda e: e[0])
    n = len(events)
    fig, ax = plt.subplots(figsize=(FULL[0], 0.45 + row_in * n), layout="constrained")
    ax.plot([0.9, 0.9], [-0.5, n - 0.5], color=COLORS["gray2"], lw=1.2, zorder=0)
    last = None
    for i, (year, label, kind) in enumerate(events):
        y = n - 1 - i
        if year != last:
            ax.text(0.75, y, str(year), ha="right", va="center", fontsize=7, color=COLORS["gray1"],
                    fontweight="bold")
            last = year
        ax.scatter([0.9], [y], s=26, facecolors=KIND_FACE.get(kind, KIND_COLOR[kind]), edgecolors=KIND_COLOR[kind],
                   linewidths=1.0, zorder=3)
        ax.text(1.05, y, label, ha="left", va="center", fontsize=7, color=COLORS["dark"])
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.7, n - 0.3)
    ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=KIND_COLOR[k], markerfacecolor=KIND_FACE.get(k, KIND_COLOR[k]),
                          label=KIND_LABEL[k])
               for k in KIND_COLOR if any(e[2] == k for e in events)]
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, frameon=False)
    save(fig, fig_id, chapter)
