# -*- coding: utf-8 -*-
"""Draw Fig. 1: a segmented linear Paul trap in the style of the CAD reference.

(a) 3D perspective of the four segmented rods. The two diagonal pairs are
    coloured cyan and gold to indicate the two RF phases; the upper row shows
    the gold rod behind the cyan rod, the lower row the cyan rod behind the
    gold rod, as in the reference rendering.
(b) Cross-section with the rods numbered 1--4, the aperture radius r_0, the
    rod diameter d, the square side D, and the two RF phases.

Geometry (mm): outer segments 20 each, central 2 z_0 = 20.7,
rod diameter d = 8 (radius 4), rod centres on a square D = 10.6,
axis-to-surface r_0 = sqrt(2) D/2 - d/2 = 3.495.

Outputs: fig_trap_schematic.pdf and .png.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")

CY = "#4fb3cc"
GD = "#c9a25e"
PLUS = "#1f6f8b"
MINUS = "#8a6428"


def panel_3d(ax):
    a = 5.3
    r = 4.0
    xs = [(-30.35, -10.35), (-10.0, 10.0), (10.35, 30.35)]
    rods = [((a, a), GD), ((-a, a), CY), ((a, -a), CY), ((-a, -a), GD)]

    th = np.linspace(0, 2 * np.pi, 160)
    rr = np.linspace(0, r, 8)
    for (y, z), col in rods:
        for x0, x1 in xs:
            xx = np.linspace(x0, x1, 2)
            T, X = np.meshgrid(th, xx)
            Y = y + r * np.cos(T)
            Z = z + r * np.sin(T)
            ax.plot_surface(X, Y, Z, color=col, shade=True,
                            linewidth=0, edgecolor="none",
                            antialiased=False)
            T2, R2 = np.meshgrid(th, rr)
            for xc in (x0, x1):
                Yc = y + R2 * np.cos(T2)
                Zc = z + R2 * np.sin(T2)
                Xc = np.full_like(Yc, xc)
                ax.plot_surface(Xc, Yc, Zc, color=col, shade=True,
                                linewidth=0, edgecolor="none",
                                antialiased=False)

    ax.view_init(elev=12, azim=-78)
    ax.set_box_aspect((2.2, 1.0, 1.0), zoom=1.22)
    ax.set_axis_off()
    ax.set_xlim(-38, 38)
    ax.set_ylim(-10, 10)
    ax.set_zlim(-10, 10)


def panel_cross(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-15.5, 15.5)
    ax.set_ylim(-15.0, 14.0)
    ax.axis("off")

    D = 10.6
    d_rod = 8.0
    c = D / 2.0
    re = d_rod / 2.0
    rods = [((c, c), "1", CY), ((-c, c), "2", GD),
            ((-c, -c), "3", CY), ((c, -c), "4", GD)]
    for (x, y), num, col in rods:
        ax.add_patch(Circle((x, y), re, facecolor="#e8e8e8", edgecolor=col,
                            lw=2.4, zorder=4))
        tx = x - 1.8 if num == "4" else x
        ax.text(tx, y, num, ha="center", va="center", fontsize=12,
                color="#111111", zorder=5)

    ax.plot([-c, c], [-c, c], color=CY, lw=0.9, ls=(0, (2, 2)),
            alpha=0.65, zorder=1)
    ax.plot([-c, c], [c, -c], color=GD, lw=0.9, ls=(0, (2, 2)),
            alpha=0.75, zorder=1)

    ax.annotate("", xy=(3.2, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9,
                                mutation_scale=7), zorder=6)
    ax.annotate("", xy=(0, 3.2), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9,
                                mutation_scale=7), zorder=6)
    ax.text(2.0, 0.55, r"$x$", fontsize=9.5)
    ax.text(0.25, 3.45, r"$y$", fontsize=9.5)
    ax.plot(0, 0, "o", ms=3.6, color="#6c3483", zorder=7)
    ax.text(-3.0, -1.2, r"$z$ (out of page)", fontsize=8.2, color="#333333", ha="right")

    r0 = c * np.sqrt(2) - re
    ang = np.deg2rad(45)
    ax.annotate("", xy=(r0 * np.cos(ang), r0 * np.sin(ang)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="<->", color="#6c3483", lw=1.2),
                zorder=7)
    ax.annotate(r"$r_0=3.5$ mm",
                xy=(0.0, 0.0),
                xytext=(0.0, -13.8), fontsize=9.6, color="#6c3483",
                ha="center",
                arrowprops=dict(arrowstyle="-", color="#6c3483", lw=0.7))

    ax.annotate("", xy=(c, -c - re - 0.4), xytext=(c, -c + re + 0.4),
                arrowprops=dict(arrowstyle="<->", color="#222222", lw=1.0),
                zorder=6)
    ax.plot([c - 0.25, c + 0.25], [-c - re - 0.4, -c - re - 0.4],
            color="#222222", lw=0.8)
    ax.plot([c - 0.25, c + 0.25], [-c + re + 0.4, -c + re + 0.4],
            color="#222222", lw=0.8)
    ax.text(c + 1.3, -c, r"$d=8$ mm", fontsize=9.4, ha="center", va="center", rotation=90, zorder=6)

    yy = c + re + 0.9
    ax.annotate("", xy=(c, yy), xytext=(-c, yy),
                arrowprops=dict(arrowstyle="<->", color="#1f4e79", lw=1.0),
                zorder=6)
    for x in (-c, c):
        ax.plot([x, x], [c, yy], color="#1f4e79", lw=0.7, ls=(0, (2, 2)))
    ax.text(0, yy + 0.30, r"$D=10.6$ mm", fontsize=9.6, color="#1f4e79",
            ha="center", va="bottom")


    ax.text(-12.8, 13.2, "(b) cross-section", fontsize=10.5, ha="left",
            va="center")


def render_3d():
    fig = plt.figure(figsize=(7.2, 3.0))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    panel_3d(ax)
    raw = os.path.join(OUT, "_trap_3d_raw.png")
    fig.savefig(raw, dpi=600, facecolor="white")
    plt.close(fig)

    from PIL import Image
    im = Image.open(raw).convert("RGB")
    arr = np.asarray(im)
    mask = np.any(arr < 245, axis=2)
    ys, xs = np.where(mask)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    pad = 8
    box = (max(0, x0 - pad), max(0, y0 - pad),
           min(im.width, x1 + pad), min(im.height, y1 + pad))
    crop = im.crop(box)
    path = os.path.join(OUT, "_trap_3d_crop.png")
    crop.save(path)
    os.remove(raw)
    return path


def main():
    img_path = render_3d()
    img = plt.imread(img_path)

    fig = plt.figure(figsize=(7.2, 4.3))
    ax1 = fig.add_axes([0.005, 0.10, 0.57, 0.86])
    ax1.imshow(img, aspect="equal")
    ax1.set_axis_off()
    ax1.set_title("(a) perspective view", fontsize=10.5, pad=2)

    ax2 = fig.add_axes([0.585, 0.01, 0.41, 0.98])
    panel_cross(ax2)

    for ext in ("pdf", "png"):
        path = os.path.join(OUT, f"fig_trap_schematic.{ext}")
        fig.savefig(path, dpi=300, facecolor="white")
        print("wrote", os.path.abspath(path))
    plt.close(fig)


if __name__ == "__main__":
    main()

