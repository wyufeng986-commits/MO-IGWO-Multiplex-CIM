#!/usr/bin/env python3
"""Publication-quality CLTM concept figure (Nature/CNS style)."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Palette — cool scientific, no purple-gradient cliché
# ---------------------------------------------------------------------------
COL = {
    "bg": "#FAFBFC",
    "ink": "#1E293B",           # deep slate
    "ink_soft": "#475569",
    "ink_muted": "#64748B",
    "layer1": "#E8F4FC",        # ice-blue mist
    "layer2": "#D4E8F7",
    "layer3": "#C5D9E8",
    "layer_edge": "#94A3B8",
    "edge": "#64748B",
    "coupling": "#94A3B8",
    "pos": "#E8954A",           # coral/amber +1
    "pos_dark": "#C96F2A",
    "neg": "#9B2335",           # deep crimson −1
    "neg_dark": "#7A1C2A",
    "neutral": "#FFFFFF",
    "neutral_edge": "#CBD5E1",
    "box_bg": "#F1F5F9",
    "box_edge": "#CBD5E1",
    "rule_bg": "#F8FAFC",
}

OUT_DIR = Path(__file__).resolve().parent
OUT_STEM = OUT_DIR / "fig_cltm_concept"

# Figure width: 180 mm double-column ≈ 7.09 in
FIG_W_IN = 180 / 25.4
FIG_H_IN = 3.35

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.5,
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.6,
})


def save_pub(fig: plt.Figure, stem: Path, dpi: int = 600) -> None:
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor=COL["bg"])
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor=COL["bg"])
    fig.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor=COL["bg"])


def panel_label(ax, letter: str) -> None:
    ax.text(
        0.012, 0.97, f"({letter})",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=COL["ink"],
        va="top",
        ha="left",
    )


def draw_node(ax, xy, label="", state="inactive", r=0.055, zorder=5):
    """Draw a circular node. state: inactive | pos | neg | faded_neg."""
    if state == "pos":
        face, edge, lw, alpha = COL["pos"], COL["pos_dark"], 0.9, 1.0
        tc = COL["ink"]
    elif state == "neg":
        face, edge, lw, alpha = COL["neg"], COL["neg_dark"], 0.9, 1.0
        tc = "#FFFFFF"
    elif state == "faded_neg":
        face, edge, lw, alpha = COL["neg"], COL["neg_dark"], 0.6, 0.35
        tc = COL["ink_muted"]
    else:
        face, edge, lw, alpha = COL["neutral"], COL["neutral_edge"], 0.7, 1.0
        tc = COL["ink"]

    circ = plt.Circle(xy, r, facecolor=face, edgecolor=edge, linewidth=lw,
                      alpha=alpha, zorder=zorder)
    ax.add_patch(circ)
    if label:
        ax.text(xy[0], xy[1], label, ha="center", va="center",
                fontsize=7.5, fontweight="medium", color=tc, zorder=zorder + 1)
    return circ


def draw_directed_edge(ax, p0, p1, color=COL["edge"], lw=0.65, rad=0.0, zorder=2):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>",
        mutation_scale=7,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_isometric_plane(ax, corners, facecolor, edgecolor, alpha=0.92, zorder=0):
    poly = Polygon(corners, closed=True, facecolor=facecolor,
                   edgecolor=edgecolor, linewidth=0.55, alpha=alpha, zorder=zorder)
    ax.add_patch(poly)
    return poly


def panel_a_multilayer(ax):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.08, 1.02)
    ax.axis("off")
    panel_label(ax, "a")

    # Isometric offsets per layer (bottom → top)
    iso_dx, iso_dy = 0.07, 0.11
    node_x = np.linspace(0.12, 0.88, 5)
    node_y_base = 0.18
    labels = ["A", "B", "C", "D", "E"]
    layer_colors = [COL["layer1"], COL["layer2"], COL["layer3"]]
    layer_names = ["Layer 1", "Layer 2", "Layer 3"]

    all_positions = []  # list of [(x,y), ...] per layer

    for li in range(3):
        ox = li * iso_dx
        oy = li * iso_dy
        xs = node_x + ox
        ys = np.full(5, node_y_base + oy)
        all_positions.append(list(zip(xs, ys)))

        # Plane parallelogram behind nodes
        pad_x, pad_y = 0.06, 0.09
        bl = (xs[0] - pad_x, ys[0] - pad_y)
        br = (xs[-1] + pad_x, ys[0] - pad_y)
        tr = (xs[-1] + pad_x + iso_dx * 0.15, ys[0] + pad_y + iso_dy * 0.15)
        tl = (xs[0] - pad_x + iso_dx * 0.15, ys[0] + pad_y + iso_dy * 0.15)
        draw_isometric_plane(ax, [bl, br, tr, tl],
                             facecolor=layer_colors[li],
                             edgecolor=COL["layer_edge"],
                             alpha=0.88 - li * 0.04,
                             zorder=li)
        # Subtle top-edge highlight for depth
        ax.plot([tl[0], tr[0]], [tl[1], tr[1]], color="#FFFFFF",
                linewidth=0.8, alpha=0.55, zorder=li + 0.5, solid_capstyle="round")

        # Layer tag
        ax.text(xs[0] - 0.04, ys[0] + 0.11, layer_names[li],
                fontsize=6.5, color=COL["ink_soft"], style="italic", zorder=10)

        # Intra-layer directed edges A→B→C→D→E
        for j in range(4):
            p0 = (xs[j] + 0.045, ys[j])
            p1 = (xs[j + 1] - 0.045, ys[j + 1])
            draw_directed_edge(ax, p0, p1, zorder=li + 3)

        # Nodes
        for x, y, lab in zip(xs, ys, labels):
            draw_node(ax, (x, y), lab, state="inactive", r=0.038, zorder=li + 6)

    # Inter-layer dashed coupling (same node across layers)
    for j in range(5):
        for li in range(2):
            x0, y0 = all_positions[li][j]
            x1, y1 = all_positions[li + 1][j]
            arr = FancyArrowPatch(
                (x0, y0 + 0.012), (x1, y1 - 0.012),
                arrowstyle="<|-|>",
                mutation_scale=5,
                linewidth=0.55,
                color=COL["coupling"],
                linestyle=(0, (3, 2)),
                zorder=4,
            )
            ax.add_patch(arr)

    # Annotations
    ax.text(0.5, 0.02,
            r"$w_\ell \propto \sqrt{|E_\ell|},\;\sum_\ell w_\ell = 1$",
            ha="center", va="bottom", fontsize=7.5, color=COL["ink"])
    ax.text(0.5, -0.055,
            r"Adjacency $\mathbf{A}^{(\ell)}$ column-normalized per layer",
            ha="center", va="top", fontsize=6.8, color=COL["ink_muted"])


def panel_b_propagation(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "b")

    ax.text(0.5, 0.96, "Competitive LT propagation",
            ha="center", va="top", fontsize=8.2, fontweight="semibold", color=COL["ink"])

    # --- t=0 subgraph (left) ---
    cx0, cy0 = 0.22, 0.52
    ax.text(cx0, 0.78, r"$t=0$", ha="center", fontsize=8, color=COL["ink_soft"])

    # Neighbor positions around v
    neighbors_t0 = {
        "S_P": (cx0 - 0.13, cy0 + 0.08, "pos"),
        "S_N": (cx0 + 0.13, cy0 - 0.06, "neg"),
        "n1": (cx0 - 0.10, cy0 - 0.10, "inactive"),
        "n2": (cx0 + 0.08, cy0 + 0.12, "inactive"),
    }
    v_pos = (cx0, cy0)

    for key, (nx, ny, st) in neighbors_t0.items():
        lab = key if key.startswith("S") else ""
        draw_node(ax, (nx, ny), lab, state=st, r=0.048)
        draw_directed_edge(ax, (nx + 0.02, ny - 0.01), (cx0 - 0.03, cy0 + 0.01),
                           color=COL["edge"], lw=0.5)

    draw_node(ax, v_pos, "v", state="inactive", r=0.052)

    # Influence arrows (curved, colored)
    arr_ip = FancyArrowPatch(
        (cx0 - 0.09, cy0 + 0.05), (cx0 - 0.02, cy0 + 0.02),
        arrowstyle="-|>", mutation_scale=9, linewidth=1.0,
        color=COL["pos_dark"], connectionstyle="arc3,rad=0.15", zorder=8,
    )
    arr_in = FancyArrowPatch(
        (cx0 + 0.09, cy0 - 0.03), (cx0 + 0.02, cy0 - 0.01),
        arrowstyle="-|>", mutation_scale=9, linewidth=1.0,
        color=COL["neg"], connectionstyle="arc3,rad=-0.15", zorder=8,
    )
    ax.add_patch(arr_ip)
    ax.add_patch(arr_in)
    ax.text(cx0 - 0.06, cy0 + 0.16, r"$I_P(v)$", fontsize=7.5, color=COL["pos_dark"],
            fontweight="semibold")
    ax.text(cx0 + 0.06, cy0 - 0.14, r"$I_N(v)$", fontsize=7.5, color=COL["neg"],
            fontweight="semibold")
    ax.text(cx0 - 0.17, cy0 + 0.14, r"$+1$", fontsize=6.5, color=COL["pos_dark"])
    ax.text(cx0 + 0.17, cy0 - 0.12, r"$-1$", fontsize=6.5, color=COL["neg"])

    # Transition arrow
    trans = FancyArrowPatch(
        (0.38, 0.52), (0.48, 0.52),
        arrowstyle="-|>", mutation_scale=12, linewidth=1.2,
        color=COL["ink_muted"], zorder=3,
    )
    ax.add_patch(trans)

    # --- t=1 subgraph (right) ---
    cx1, cy1 = 0.68, 0.52
    ax.text(cx1, 0.78, r"$t=1$", ha="center", fontsize=8, color=COL["ink_soft"])

    neighbors_t1 = {
        "S_P": (cx1 - 0.13, cy1 + 0.08, "pos"),
        "S_N": (cx1 + 0.13, cy1 - 0.06, "faded_neg"),
        "n1": (cx1 - 0.10, cy1 - 0.10, "inactive"),
        "n2": (cx1 + 0.08, cy1 + 0.12, "inactive"),
    }
    for key, (nx, ny, st) in neighbors_t1.items():
        lab = key if key.startswith("S") else ""
        draw_node(ax, (nx, ny), lab, state=st, r=0.048)
        draw_directed_edge(ax, (nx + 0.02, ny - 0.01), (cx1 - 0.03, cy1 + 0.01),
                           color=COL["edge"], lw=0.5)

    draw_node(ax, (cx1, cy1), "v", state="pos", r=0.052)
    ax.text(cx1 + 0.06, cy1 + 0.06, r"$+1$", fontsize=7, color=COL["pos_dark"],
            fontweight="semibold")

    # Winner-takes-most rules box
    box = FancyBboxPatch(
        (0.06, 0.04), 0.88, 0.22,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=COL["rule_bg"], edgecolor=COL["box_edge"],
        linewidth=0.65, zorder=1,
    )
    ax.add_patch(box)
    ax.text(0.10, 0.22, "Winner-takes-most rules",
            fontsize=7.2, fontweight="semibold", color=COL["ink"], va="top")
    rules = [
        r"If $I_P \geq \theta_v > I_N \;\Rightarrow\; +1$",
        r"If $I_N \geq \theta_v > I_P \;\Rightarrow\; -1$",
        r"If both $\geq \theta_v \;\Rightarrow\; \mathrm{argmax}(I_P, I_N)$; random tie-break",
    ]
    for i, rule in enumerate(rules):
        ax.text(0.10, 0.165 - i * 0.048, rule, fontsize=6.8, color=COL["ink_soft"],
                va="top")

    ax.text(0.5, 0.005,
            "Iterate until quiescence (async update in experiments)",
            ha="center", va="bottom", fontsize=6.5, color=COL["ink_muted"], style="italic")


def panel_c_formulas(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "c")

    ax.text(0.06, 0.93, "Key formulas",
            fontsize=8.2, fontweight="semibold", color=COL["ink"], va="top")

    # Subtle container
    container = FancyBboxPatch(
        (0.04, 0.06), 0.92, 0.84,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=COL["box_bg"], edgecolor=COL["box_edge"],
        linewidth=0.55, zorder=0,
    )
    ax.add_patch(container)

    formulas = [
        (0.08, 0.84,
         r"$I_P(v;t) = \sum_{\ell=1}^{L} w_\ell "
         r"\sum_{u \in N_{\mathrm{in}}^{(\ell)}(v)} "
         r"A_{uv}^{(\ell)} \cdot \mathbf{1}[\mathrm{state}(u)=+1]$"),
        (0.08, 0.68,
         r"$I_N(v;t) = \sum_{\ell=1}^{L} w_\ell "
         r"\sum_{u \in N_{\mathrm{in}}^{(\ell)}(v)} "
         r"A_{uv}^{(\ell)} \cdot \mathbf{1}[\mathrm{state}(u)=-1]$"),
        (0.08, 0.52,
         r"$\theta_v \sim \mathrm{Uniform}(0,1)$  (per node, per MC run)"),
        (0.08, 0.36,
         r"$\sigma_P = \dfrac{1}{R}\sum_{r=1}^{R}"
         r"\left|\{v : \mathrm{state}_r(v)=+1\}\right|$"),
        (0.08, 0.18,
         r"$g_2(S_P) = \sum_{v \in S_P} d_v^{\mathrm{out}}$"),
    ]

    for x, y, eq in formulas:
        ax.text(x, y, eq, fontsize=7.8, color=COL["ink"], va="top", ha="left",
                linespacing=1.35)

    # Thin dividers between formula groups
    for ydiv in [0.60, 0.44, 0.28]:
        ax.plot([0.08, 0.94], [ydiv, ydiv], color=COL["box_edge"],
                linewidth=0.35, zorder=1)


def build_figure() -> plt.Figure:
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), facecolor=COL["bg"])
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 0.95],
                          left=0.02, right=0.98, top=0.94, bottom=0.06, wspace=0.08)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    panel_a_multilayer(ax_a)
    panel_b_propagation(ax_b)
    panel_c_formulas(ax_c)

    # Main title
    fig.suptitle(
        "Competitive Linear Threshold Model (CLTM) on multiplex networks",
        fontsize=9.5, fontweight="semibold", color=COL["ink"], y=0.995,
    )

    # Vertical hairline separators between panels
    for xpos in [0.355, 0.655]:
        fig.add_artist(Line2D([xpos, xpos], [0.07, 0.91], transform=fig.transFigure,
                              color=COL["box_edge"], linewidth=0.4, zorder=0))

    return fig


def main() -> None:
    fig = build_figure()
    save_pub(fig, OUT_STEM, dpi=600)
    plt.close(fig)
    print(f"Saved: {OUT_STEM}.svg / .pdf / .png")


if __name__ == "__main__":
    main()
