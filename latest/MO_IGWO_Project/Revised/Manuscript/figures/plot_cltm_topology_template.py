#!/usr/bin/env python3
"""Publication multiplex template: isometric slabs, pentagon rings, distinct directed layers."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon

for _face in ("times.ttf", "timesi.ttf", "timesbd.ttf", "timesbi.ttf"):
    _path = Path(r"C:\Windows\Fonts") / _face
    if _path.is_file():
        font_manager.fontManager.addfont(str(_path))

FONT = font_manager.FontProperties(family="Times New Roman", size=12)
FONT_ITALIC = font_manager.FontProperties(family="Times New Roman", size=12, style="italic")

OUT = Path(__file__).resolve().parent / "cltm_topology_template"

FIG_W_IN = 150.0 / 25.4
FIG_H_IN = 128.0 / 25.4

COL = {
    "bg": "#FFFFFF",
    "ink": "#111111",
    "slab": "#D9E8F4",
    "slab_hi": "#EAF3F9",
    "slab_side": "#B7CBDA",
    "slab_edge": "#6E8799",
    "edge": "#2C3E50",
    "dash": "#8EA0B0",
    "shadow": "#000000",
}

mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 12,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
)

LABELS = ["A", "B", "C", "D", "E"]
LAYER_NAMES = ["Layer 1", "Layer 2", "Layer 3"]

# Pentagon indices: A=0 top, then clockwise B, C, D, E.
# Distinct directed topologies (paper: shared V, different E_l).
# Story: S_P={A}, S_N={B}; C contested at T=1 (A→C vs B→C); D from C at T=2; E later via D→E.
EDGES = {
    # Layer 1: directed pentagon + chord A→C
    0: [
        (0, 1, "out"),
        (1, 2, "out"),
        (2, 3, "out"),
        (3, 4, "out"),
        (4, 0, "out"),
        (0, 2, "in"),
    ],
    # Layer 2: in-hub at C, then C→D→E
    1: [
        (0, 2, "in"),
        (1, 2, "in"),
        (4, 2, "in"),
        (2, 3, "out"),
        (3, 4, "out"),
        (1, 0, "out"),
    ],
    # Layer 3: no B→C; A feeds B and C, then C→D→E→A
    2: [
        (0, 1, "out"),
        (0, 2, "in"),
        (2, 3, "out"),
        (3, 4, "out"),
        (4, 0, "out"),
    ],
}

NODE_PT = 12.5
HIGHLIGHT_PT = 3.6


def pentagon_uv(radius=0.31):
    """A at top, clockwise B, C, D, E in slab (u, v)."""
    angs = np.deg2rad(90.0 - np.arange(5) * 72.0)
    u = 0.50 + radius * np.cos(angs)
    v = 0.50 + radius * np.sin(angs)
    return np.column_stack([u, v])


def bilinear(corners, u, v):
    bl, br, tr, tl = [np.asarray(c, float) for c in corners]
    bottom = (1 - u) * bl + u * br
    top = (1 - u) * tl + u * tr
    return (1 - v) * bottom + v * top


def slab_corners(origin, w=0.86, h=0.252, skew=0.095):
    ox, oy = origin
    bl = np.array([ox, oy])
    br = np.array([ox + w, oy])
    tr = np.array([ox + w + skew, oy + h])
    tl = np.array([ox + skew, oy + h])
    return bl, br, tr, tl


def draw_slab(ax, corners, zorder):
    bl, br, tr, tl = corners
    thick = np.array([0.012, -0.028])
    south = [bl, br, br + thick, bl + thick]
    east = [br, tr, tr + thick, br + thick]
    ax.add_patch(
        Polygon(south, closed=True, facecolor=COL["slab_side"], edgecolor=COL["slab_edge"],
                linewidth=0.55, zorder=zorder)
    )
    ax.add_patch(
        Polygon(east, closed=True, facecolor="#A9BFD0", edgecolor=COL["slab_edge"],
                linewidth=0.55, zorder=zorder)
    )
    ax.add_patch(
        Polygon([bl, br, tr, tl], closed=True, facecolor=COL["slab"], edgecolor=COL["slab_edge"],
                linewidth=0.8, zorder=zorder + 0.2)
    )
    ax.plot([tl[0], tr[0]], [tl[1], tr[1]], color=COL["slab_hi"], linewidth=1.1,
            solid_capstyle="round", zorder=zorder + 0.3)


def rad_for(kind: str, p0, p1, center) -> float:
    mid = 0.5 * (np.asarray(p0) + np.asarray(p1))
    outward = mid - center
    edge = np.asarray(p1) - np.asarray(p0)
    cross = edge[0] * outward[1] - edge[1] * outward[0]
    sign = 1.0 if cross > 0 else -1.0
    if kind == "out":
        return 0.18 * sign
    return 0.28 * (-sign)


def shorten(p0, p1, rx, ry, extra=0.012):
    x0, y0 = np.asarray(p0, float)
    x1, y1 = np.asarray(p1, float)
    dx, dy = x1 - x0, y1 - y0
    n = np.hypot(dx, dy)
    if n < 1e-9:
        return p0, p1
    ux, uy = dx / n, dy / n
    denom = np.hypot(ux / max(rx, 1e-6), uy / max(ry, 1e-6))
    d = 1.0 / max(denom, 1e-9) + extra
    return (x0 + ux * d, y0 + uy * d), (x1 - ux * d, y1 - uy * d)


def radius_xy(ax):
    bbox = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = 0.5 * (NODE_PT / 72.0) / max(bbox.width, 1e-6) * (x1 - x0)
    ry = 0.5 * (NODE_PT / 72.0) / max(bbox.height, 1e-6) * (y1 - y0)
    return rx, ry


def draw_node(ax, xy, label, rx, ry, zorder):
    x, y = xy
    ax.add_patch(
        Ellipse(
            (x + 0.35 * rx, y - 0.45 * ry),
            2.15 * rx,
            1.55 * ry,
            facecolor=COL["shadow"],
            edgecolor="none",
            alpha=0.14,
            zorder=zorder,
        )
    )
    ax.scatter(
        [x],
        [y],
        s=NODE_PT**2,
        facecolors="#FFFFFF",
        edgecolors=COL["ink"],
        linewidths=1.05,
        zorder=zorder + 1,
        clip_on=False,
    )
    ax.scatter(
        [x - 0.22 * rx],
        [y + 0.22 * ry],
        s=HIGHLIGHT_PT**2,
        facecolors="#FFFFFF",
        edgecolors="none",
        alpha=0.70,
        zorder=zorder + 2,
        clip_on=False,
    )
    ax.text(
        x,
        y - 0.04 * ry,
        label,
        ha="center",
        va="center",
        color=COL["ink"],
        fontproperties=FONT,
        zorder=zorder + 3,
        clip_on=False,
    )


def draw_stack(ax):
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.04, 1.08)
    ax.axis("off")
    ax.set_facecolor(COL["bg"])
    rx, ry = radius_xy(ax)

    origins = [(0.06, 0.72), (0.03, 0.38), (0.00, 0.04)]  # Layer 1, 2, 3
    uv = pentagon_uv()
    corners_all = [slab_corners(o) for o in origins]
    layer_xy = [
        [tuple(bilinear(c, u, v)) for u, v in uv] for c in corners_all
    ]

    for li in (2, 1, 0):
        draw_slab(ax, corners_all[li], zorder=1 + (2 - li) * 5)

    for j in range(5):
        for li in range(2):
            x0, y0 = layer_xy[li][j]
            x1, y1 = layer_xy[li + 1][j]
            ax.plot(
                [x0, x1],
                [y0, y1],
                color=COL["dash"],
                linewidth=0.8,
                linestyle=(0, (2.3, 1.7)),
                zorder=6,
                solid_capstyle="round",
            )

    for li in (2, 1, 0):
        pts = layer_xy[li]
        center = np.mean(np.asarray(pts), axis=0)
        z_e = 8 + (2 - li) * 4
        for i, j, kind in EDGES[li]:
            p0, p1 = shorten(pts[i], pts[j], rx, ry, extra=0.010)
            rad = rad_for(kind, pts[i], pts[j], center)
            ax.add_patch(
                FancyArrowPatch(
                    p0,
                    p1,
                    arrowstyle="-|>",
                    mutation_scale=8.5,
                    linewidth=1.15,
                    color=COL["edge"],
                    connectionstyle=f"arc3,rad={rad}",
                    zorder=z_e,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
        for xy, lab in zip(pts, LABELS):
            draw_node(ax, xy, lab, rx, ry, zorder=z_e + 2)

    return [np.mean(np.asarray(p), axis=0)[1] for p in layer_xy]


def main():
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), facecolor=COL["bg"])
    gs = fig.add_gridspec(
        1, 3, left=0.115, right=0.955, top=0.98, bottom=0.11, wspace=0.08
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    fig.canvas.draw()
    ys = None
    for ax in axes:
        ys = draw_stack(ax)

    for y, name in zip(ys, LAYER_NAMES):
        disp = axes[0].transData.transform((0.0, y))
        _, fy = fig.transFigure.inverted().transform(disp)
        fig.text(0.012, fy, name, ha="left", va="center", color=COL["ink"], fontproperties=FONT)

    for ax, lab in zip(axes, ["T = 0", "T = 1", "T = 2"]):
        ax.text(
            0.50,
            -0.07,
            lab,
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=COL["ink"],
            fontproperties=FONT_ITALIC,
        )

    fig.text(0.978, 0.11, "...", ha="center", va="bottom", color=COL["ink"], fontproperties=FONT)

    fig.savefig(OUT.with_suffix(".pdf"), facecolor=COL["bg"])
    fig.savefig(OUT.with_suffix(".png"), dpi=450, facecolor=COL["bg"])
    fig.savefig(OUT.with_suffix(".svg"), facecolor=COL["bg"])
    plt.close(fig)
    print(f"Saved {OUT}.pdf / .png / .svg")


if __name__ == "__main__":
    main()
