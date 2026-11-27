# -*- coding: utf-8 -*-
"""Redraw the four-stage inquiry framework (Fig. 3 of the revised manuscript).

The original card graphic had the stage number overlapping the stage title
and text that became small when reduced.  This version gives each card a
fixed number badge, a title, and two lines of evidence, at a size that is
legible when the figure is included at 0.86 textwidth.

Outputs: fig1_learning_path.pdf (overwrites the original file name).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")

CARDS = [
    ("01", "Stability", "#d6e6f2", "#5b8db8",
     [r"$a$-$q$ map", "stable operation"]),
    ("02", "Structure", "#dcecd8", "#6a9e5f",
     ["CCD crystals", r"anisotropy $\alpha$"]),
    ("03", "Cooling", "#f7e6bf", "#c49a3a",
     [r"$T_{\rm sec}(t)$", "Doppler scale"]),
    ("04", "Components", "#f2d3d0", "#b46a63",
     ["directional temperatures", "RF micromotion"]),
]


def main():
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h = 0.94, 0.86
    for i, (num, title, face, edge, lines) in enumerate(CARDS):
        x0 = i + (1 - w) / 2
        ax.add_patch(FancyBboxPatch(
            (x0, 0.07), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.05",
            facecolor=face, edgecolor=edge, linewidth=1.2, zorder=1))
        ax.add_patch(Circle((x0 + 0.13, 0.77), 0.070,
                            facecolor="white", edgecolor=edge,
                            linewidth=1.0, zorder=2))
        ax.text(x0 + 0.13, 0.77, num, ha="center", va="center",
                fontsize=8.0, color=edge, fontweight="bold", zorder=3)
        ax.text(x0 + 0.24, 0.77, title, ha="left", va="center",
                fontsize=9.8, color="#222222", fontweight="bold", zorder=3)
        ax.plot([x0 + 0.08, x0 + w - 0.08], [0.58, 0.58],
                color=edge, lw=0.8, zorder=2)
        ax.text(x0 + w / 2, 0.37, lines[0], ha="center", va="center",
                fontsize=9.0, color="#222222")
        ax.text(x0 + w / 2, 0.18, lines[1], ha="center", va="center",
                fontsize=8.4, color="#444444")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    for ext in ("pdf", "png"):
        path = os.path.join(OUT, f"fig1_learning_path.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.01,
                    facecolor="white")
        print("wrote", os.path.abspath(path))
    plt.close(fig)


if __name__ == "__main__":
    main()


