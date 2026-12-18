"""Generate 1:1 true-size pure-vector framework.pdf, framework.svg, and 300-DPI PNG.

Designed specifically for main.tex (elsarticle, 12pt, margin=3cm -> textwidth=6.14 in,
textheight=8.64 in) so it embeds at 100% scale (width=\\textwidth) with ZERO downscaling.
Every text and math glyph uses pure Times New Roman (10-12 pt; zero text < 10 pt).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.cal": "Times New Roman:italic",
    "mathtext.default": "it",
    "font.size": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

# Palette
NAVY = "#1F4E79"
NAVY_DARK = "#122B45"
NAVY_BG = "#F6FAFE"
ORANGE = "#D55E00"
ORANGE_BORDER = "#C55A11"
ORANGE_FILL = "#FF7F11"
ORANGE_BG = "#FFFBF6"
RED = "#D90429"
RED_DARK = "#8D021B"
GREEN = "#375623"
GREEN_BG = "#F5FAF3"
GREEN_CARD = "#E2F0D9"
GREY_DOT = "#8D99AE"
GREY_DASH = "#7B8FA1"
BLUE_PLANE = "#CFE9FB"
BLUE_PLANE_EDGE = "#8CB9DC"
BLUE_ISO = "#3B7DDD"
TEXT_DARK = "#1A1A1A"

# 1:1 print dimensions in inches (1 data unit = 0.1 inch)
W_IN, H_IN = 6.14, 7.95
W, H = W_IN * 10.0, H_IN * 10.0

fig, ax = plt.subplots(figsize=(W_IN, H_IN), facecolor="white")
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)


def rbox(x, y, w, h, fc="white", ec=NAVY, lw=1.1, r=0.75, z=1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(p0, p1, color=NAVY, lw=0.95, ms=7.0, rad=0.0, shrinkA=0, shrinkB=0, z=5, style="-|>"):
    a = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        zorder=z,
    )
    ax.add_patch(a)
    return a


def block_arrow(x0, y0, x1, y1, color="#2E6CA4", z=10, tw=3.6, hw=9.5, hl=6.5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"Simple,tail_width={tw},head_width={hw},head_length={hl}",
        color=color, linewidth=0.25, zorder=z,
    )
    ax.add_patch(a)
    return a


def node(cx, cy, r=0.85, fc="white", ec=NAVY_DARK, lw=0.9, z=6, label=None, lsize=10.5, lcolor=NAVY_DARK):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(c)
    if label:
        ax.text(cx, cy - 0.04, label, ha="center", va="center",
                fontsize=lsize, fontstyle="italic", color=lcolor, fontweight="bold", zorder=z + 1)
    return c


# ==============================================================================
# ROW 1: Inputs & adversarial setting  (y: 60.0 .. 79.0, h = 19.0 = 1.90 in)
# ==============================================================================
rbox(0.5, 60.0, W - 1.0, 19.0, fc=NAVY_BG, ec=NAVY, lw=1.25, r=0.85, z=1)
ax.text(W / 2, 77.2, "Inputs & adversarial setting", ha="center", va="center",
        fontsize=12.0, fontweight="bold", color=NAVY_DARK, zorder=3)

# 2x2 sub-boxes (each w = 29.0, gap = 1.2)
bxL, bxR, bw = 1.2, 31.2, 29.0
# Top row: h = 8.4 (y = 67.2 .. 75.6)
rbox(bxL, 67.2, bw, 8.4, fc="white", ec=NAVY, lw=0.9, r=0.6, z=2)
rbox(bxR, 67.2, bw, 8.4, fc="white", ec=NAVY, lw=0.9, r=0.6, z=2)
# Bottom row: h = 5.6 (y = 60.8 .. 66.4)
rbox(bxL, 60.8, bw, 5.6, fc="white", ec=NAVY, lw=0.9, r=0.6, z=2)
rbox(bxR, 60.8, bw, 5.6, fc="white", ec=NAVY, lw=0.9, r=0.6, z=2)

# --- 1A. Multi-layer network (5 shared nodes, 3 distinct directed layers) ---
ax.text(bxL + bw / 2, 74.2, "Multi-layer network", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=NAVY_DARK, zorder=3)

y_layers = [71.95, 70.05, 68.15]
node_rel = [(-5.4, -0.35), (-4.0, 0.35), (0.0, 0.05), (4.0, -0.35), (5.4, 0.35)]
layer_edges = [
    [(0, 1), (1, 2), (2, 4), (3, 2), (0, 3)],  # Layer 1
    [(0, 2), (2, 1), (1, 4), (4, 3), (3, 0)],  # Layer 2
    [(1, 0), (2, 0), (2, 3), (3, 4), (4, 1)],  # Layer 3
]
cx_ml = 11.4
for (dx, dy) in node_rel:
    ax.plot([cx_ml + dx, cx_ml + dx], [y_layers[0] + dy, y_layers[-1] + dy],
            ls=(0, (2.0, 1.8)), lw=0.55, color=GREY_DASH, zorder=3)

for li, yc in enumerate(y_layers):
    poly = Polygon([
        (cx_ml - 7.8, yc - 0.65),
        (cx_ml + 6.4, yc - 0.65),
        (cx_ml + 8.0, yc + 0.65),
        (cx_ml - 6.2, yc + 0.65),
    ], closed=True, facecolor=BLUE_PLANE, edgecolor=BLUE_PLANE_EDGE, linewidth=0.65, alpha=0.88, zorder=4)
    ax.add_patch(poly)
    pts = [(cx_ml + dx, yc + dy) for dx, dy in node_rel]
    for u, v in layer_edges[li]:
        arrow(pts[u], pts[v], color=NAVY_DARK, lw=0.65, ms=4.2, shrinkA=2.3, shrinkB=2.5, z=5)
    for px, py in pts:
        node(px, py, r=0.40, fc="white", ec=NAVY_DARK, lw=0.65, z=6)
    ax.text(cx_ml + 8.8, yc, f"Layer {li + 1}", ha="left", va="center",
            fontsize=10.0, color=NAVY_DARK, zorder=6)

# --- 1B. Seeds ---
ax.text(bxR + bw / 2, 74.2, "Seeds", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=NAVY_DARK, zorder=3)
node(36.0, 71.5, r=0.95, fc=ORANGE_FILL, ec=ORANGE, lw=0.9)
ax.text(38.2, 71.5, r"$S_P$", ha="left", va="center", fontsize=11.0, color=ORANGE, fontweight="bold")
ax.text(41.2, 71.5, "to be selected", ha="left", va="center", fontsize=11.0, color=TEXT_DARK)
node(36.0, 68.9, r=0.95, fc=RED, ec=RED_DARK, lw=0.9)
ax.text(38.2, 68.9, r"$S_N$", ha="left", va="center", fontsize=11.0, color=RED, fontweight="bold")
ax.text(41.2, 68.9, "fixed (negative)", ha="left", va="center", fontsize=11.0, color=TEXT_DARK)

# --- 1C. Budgets ---
ax.text(bxL + bw / 2, 65.05, "Budgets & cost", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=NAVY_DARK, zorder=3)
ax.text(10.8, 63.3, r"$|S_P| = k_P,$", ha="center", va="center", fontsize=10.5, color=ORANGE)
ax.text(20.4, 63.3, r"$|S_N| = k_N$", ha="center", va="center", fontsize=10.5, color=RED)
ax.text(bxL + bw / 2, 61.75, "Cost = multiplex out-degree", ha="center", va="center",
        fontsize=10.0, color=TEXT_DARK)

# --- 1D. Constraints ---
ax.text(bxR + bw / 2, 65.05, "Constraints", ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=NAVY_DARK, zorder=3)
ax.text(bxR + bw / 2, 63.3, r"Disjoint seeds: $S_P \cap S_N = \emptyset$", ha="center", va="center",
        fontsize=10.5, color=TEXT_DARK)
ax.text(bxR + bw / 2, 61.75, r"Shared nodes across layers", ha="center", va="center",
        fontsize=10.0, color=TEXT_DARK)

# Down arrow: Row 1 -> Row 2
block_arrow(W / 2, 59.8, W / 2, 57.7, color="#2E6CA4")


# ==============================================================================
# ROW 2: CLTM Evaluation  (y: 41.2 .. 57.5, h = 16.3 = 1.63 in)
# ==============================================================================
rbox(0.5, 41.2, W - 1.0, 16.3, fc=NAVY_BG, ec=NAVY, lw=1.25, r=0.85, z=1)
ax.text(W / 2, 55.7, "Competitive Linear Threshold Model (CLTM) Evaluation", ha="center", va="center",
        fontsize=12.0, fontweight="bold", color=NAVY_DARK, zorder=3)

# 3 sub-boxes: w = 18.6, 19.6, 18.8 (total 57.0 + 2*1.0 = 59.0)
c1x, c1w = 1.2, 18.6
c2x, c2w = 20.8, 19.6
c3x, c3w = 41.4, 18.8
for cx, cw in [(c1x, c1w), (c2x, c2w), (c3x, c3w)]:
    rbox(cx, 42.0, cw, 12.2, fc="white", ec=NAVY, lw=0.9, r=0.6, z=2)

# --- 2A. Cross-layer influence ---
ax.text(c1x + c1w / 2, 52.8, "Cross-layer influence", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=NAVY_DARK)
vc = (10.5, 47.0)
p_tl = (6.8, 50.0)
p_tr = (14.2, 50.0)
p_l = (4.8, 47.0)
p_r = (16.2, 47.0)
p_b = (10.5, 43.7)
node(*vc, r=1.05, fc="white", ec=NAVY_DARK, lw=1.0, label="v", lsize=10.5)
node(*p_tl, r=0.95, fc=ORANGE_FILL, ec=ORANGE, lw=0.9)
node(*p_tr, r=0.95, fc="white", ec=NAVY_DARK, lw=0.9)
node(*p_l, r=0.95, fc="white", ec=NAVY_DARK, lw=0.9)
node(*p_r, r=0.95, fc="white", ec=NAVY_DARK, lw=0.9)
node(*p_b, r=0.95, fc=RED, ec=RED_DARK, lw=0.9)

arrow(p_tl, vc, color=ORANGE, lw=1.35, ms=7.0, shrinkA=7.0, shrinkB=7.8)
arrow(p_tr, vc, color=NAVY_DARK, lw=1.0, ms=6.0, shrinkA=7.0, shrinkB=7.8)
arrow(p_l, vc, color=NAVY_DARK, lw=1.0, ms=6.0, shrinkA=7.0, shrinkB=7.8)
arrow(vc, p_r, color=NAVY_DARK, lw=1.0, ms=6.0, shrinkA=7.8, shrinkB=7.0)
arrow(p_b, vc, color=RED, lw=1.35, ms=7.0, shrinkA=7.0, shrinkB=7.8)

ax.text(4.4, 50.0, r"$I_P$", ha="center", va="center", fontsize=11.0, color=ORANGE)
ax.text(13.0, 43.7, r"$I_N$", ha="center", va="center", fontsize=11.0, color=RED)

# --- 2B. Activation ---
ax.text(c2x + c2w / 2, 52.8, "Activation rule", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=NAVY_DARK)
bullets = [
    (50.0, "Random threshold\n" + r"$\theta_v \in (0, 1)$ per node."),
    (46.6, "If both exceed " + r"$\theta_v$," + "\nlarger influence wins."),
    (43.5, "Ties broken at random."),
]
for by, txt in bullets:
    ax.text(c2x + 1.1, by, "•", ha="left", va="center", fontsize=11.0, color=NAVY_DARK)
    ax.text(c2x + 2.4, by, txt, ha="left", va="center", fontsize=10.0, color=TEXT_DARK, linespacing=1.18)

# --- 2C. Monte Carlo ---
ax.text(c3x + c3w / 2, 52.8, "Monte Carlo", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=NAVY_DARK)
ax.text(45.8, 51.35, r"$t$", ha="center", va="center", fontsize=10.5, color=NAVY_DARK)
ax.text(55.4, 51.35, r"$t + 1$", ha="center", va="center", fontsize=10.5, color=NAVY_DARK)


def draw_mc_frame(cx, cy, center_fc="white", center_ec=NAVY_DARK):
    ctr = (cx, cy)
    tl, tr = (cx - 2.3, cy + 1.35), (cx + 2.3, cy + 1.35)
    bl, br = (cx - 2.3, cy - 1.35), (cx + 2.3, cy - 1.35)
    node(*ctr, r=0.68, fc=center_fc, ec=center_ec, lw=0.85)
    node(*tl, r=0.62, fc=ORANGE_FILL, ec=ORANGE, lw=0.8)
    node(*tr, r=0.62, fc="white", ec=NAVY_DARK, lw=0.8)
    node(*bl, r=0.62, fc=RED, ec=RED_DARK, lw=0.8)
    node(*br, r=0.62, fc="white", ec=NAVY_DARK, lw=0.8)
    arrow(tl, ctr, color=NAVY_DARK, lw=0.75, ms=4.5, shrinkA=4.8, shrinkB=5.2)
    arrow(bl, ctr, color=NAVY_DARK, lw=0.75, ms=4.5, shrinkA=4.8, shrinkB=5.2)
    arrow(ctr, tr, color=NAVY_DARK, lw=0.75, ms=4.5, shrinkA=5.2, shrinkB=4.8)
    arrow(ctr, br, color=NAVY_DARK, lw=0.75, ms=4.5, shrinkA=5.2, shrinkB=4.8)


draw_mc_frame(45.8, 48.75, center_fc="white", center_ec=NAVY_DARK)
draw_mc_frame(55.4, 48.75, center_fc=ORANGE_FILL, center_ec=ORANGE)
arrow((49.1, 48.75), (52.1, 48.75), color=GREY_DASH, lw=1.0, ms=5.8)

ax.text(c3x + c3w / 2, 44.1, "Async updates (CRN +\ncaching); extract\ncascade trace.",
        ha="center", va="center", fontsize=10.0, color=TEXT_DARK, linespacing=1.15)

# Bidirectional loop between Row 2 and Row 3 (y: 38.0 .. 41.2)
block_arrow(20.5, 41.0, 20.5, 38.2, color="#2E6CA4")
ax.text(19.3, 39.6, "Spread & trace", ha="right", va="center", fontsize=10.0, color=NAVY_DARK)
block_arrow(40.9, 38.2, 40.9, 41.0, color=ORANGE)
ax.text(42.1, 39.6, "Optimization loop", ha="left", va="center", fontsize=10.0, fontweight="bold", color=ORANGE_BORDER)


# ==============================================================================
# ROW 3: MO-IGWO Search Engine  (y: 18.2 .. 38.0, h = 19.8 = 1.98 in)
# ==============================================================================
rbox(0.5, 18.2, W - 1.0, 19.8, fc=ORANGE_BG, ec=ORANGE_BORDER, lw=1.25, r=0.85, z=1)
ax.text(W / 2, 36.3, "MO-IGWO Search Engine", ha="center", va="center",
        fontsize=12.0, fontweight="bold", color=ORANGE_BORDER, zorder=3)

# 2x2 sub-boxes (w = 29.0) + bottom strip (w = 59.0)
rbox(bxL, 29.0, bw, 5.8, fc="white", ec=ORANGE_BORDER, lw=0.9, r=0.55, z=2)
rbox(bxR, 29.0, bw, 5.8, fc="white", ec=ORANGE_BORDER, lw=0.9, r=0.55, z=2)
rbox(bxL, 22.3, bw, 6.0, fc="white", ec=ORANGE_BORDER, lw=0.9, r=0.55, z=2)
rbox(bxR, 22.3, bw, 6.0, fc="white", ec=ORANGE_BORDER, lw=0.9, r=0.55, z=2)
rbox(bxL, 19.0, 59.0, 2.7, fc="white", ec=ORANGE_BORDER, lw=0.9, r=0.5, z=2)

# --- 3A. Discrete representation ---
ax.text(bxL + bw / 2, 33.65, "Discrete representation", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=ORANGE_BORDER)
ax.text(bxL + bw / 2, 32.2, r"Subset $S_P \subseteq V \setminus S_N$; stratified init.",
        ha="center", va="center", fontsize=10.0, color=TEXT_DARK)
for ix in np.linspace(5.5, 25.9, 5):
    node(ix, 30.2, r=0.72, fc=ORANGE_FILL, ec=ORANGE, lw=0.8)

# --- 3B. Objective ---
ax.text(bxR + bw / 2, 33.65, "Bi-objective trade-off", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=ORANGE_BORDER)
ax.text(bxR + bw / 2, 32.2, r"Min $g_1 = -\sigma_P$ (spread)  $\leftrightarrow$  Min $g_2$ (cost)",
        ha="center", va="center", fontsize=10.0, color=TEXT_DARK)


def mini_graph(cx, cy, filled=True):
    ang = np.linspace(0, 2 * np.pi, 5, endpoint=False) + 0.3
    pts = [(cx + 1.65 * np.cos(a), cy + 0.68 * np.sin(a)) for a in ang]
    for i in range(5):
        for j in [(i + 1) % 5, (i + 2) % 5]:
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                    color=NAVY_DARK, lw=0.6, zorder=4)
    for px, py in pts:
        node(px, py, r=0.33,
             fc=(ORANGE_FILL if filled else "white"),
             ec=(ORANGE if filled else NAVY_DARK), lw=0.65, z=5)


mini_graph(37.6, 30.1, filled=True)
mini_graph(53.8, 30.1, filled=False)
arrow((40.4, 30.1), (51.0, 30.1), color=NAVY_DARK, lw=0.95, ms=6.0, style="<|-|>")

# --- 3C. Leader selection ---
ax.text(bxL + bw / 2, 27.1, "Leader selection", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=ORANGE_BORDER)
ox0, oy0, ow, oh = 3.2, 23.0, 9.2, 3.3
arrow((ox0, oy0), (ox0 + ow, oy0), color=NAVY_DARK, lw=0.75, ms=4.5)
arrow((ox0, oy0), (ox0, oy0 + oh), color=NAVY_DARK, lw=0.75, ms=4.5)
fx = np.array([3.9, 5.2, 6.7, 8.3, 9.9, 11.4])
fy = np.array([25.9, 25.1, 24.4, 23.9, 23.5, 23.25])
ax.plot(fx, fy, color=ORANGE, lw=1.0, zorder=4)
for gx, gy in [(5.8, 26.0), (7.6, 25.5), (9.3, 25.7), (10.7, 24.8), (11.6, 24.4)]:
    node(gx, gy, r=0.19, fc=GREY_DOT, ec=GREY_DOT, lw=0.2, z=4)
for x0, y0 in zip(fx, fy):
    node(x0, y0, r=0.22, fc=NAVY_DARK, ec=NAVY_DARK, lw=0.2, z=5)
for lx, ly, lab, (dx, dy) in [
    (5.2, 25.1, r"$\alpha$", (0.85, 0.55)),
    (8.3, 23.9, r"$\beta$", (0.80, 0.60)),
    (11.4, 23.25, r"$\delta$", (0.75, 0.78)),
]:
    node(lx, ly, r=0.38, fc=ORANGE_FILL, ec=ORANGE, lw=0.65, z=6)
    ax.text(lx + dx, ly + dy, lab, ha="center", va="center", fontsize=10.0, color=NAVY_DARK, zorder=7)

ax.text(21.4, 24.75, "HV-gap three-leader\nselection (" + r"$\alpha, \beta, \delta$" + ").",
        ha="center", va="center", fontsize=10.0, color=TEXT_DARK, linespacing=1.2)

# --- 3D. Trace-guided update ---
ax.text(bxR + bw / 2, 27.1, "Trace-guided update", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=ORANGE_BORDER)
rbox(34.0, 24.8, 8.6, 1.5, fc="white", ec=GREY_DASH, lw=0.8, r=0.35, z=3)
rbox(48.8, 24.8, 8.6, 1.5, fc="white", ec=GREY_DASH, lw=0.8, r=0.35, z=3)
for cx, filled in [(35.8, True), (38.3, False), (40.8, True),
                   (50.6, False), (53.1, True), (55.6, False)]:
    node(cx, 25.55, r=0.50,
         fc=(ORANGE_FILL if filled else "white"),
         ec=(ORANGE if filled else NAVY_DARK), lw=0.75, z=5)
arrow((43.3, 25.55), (48.1, 25.55), color=NAVY_DARK, lw=0.95, ms=5.8, style="<|-|>")
ax.text(bxR + bw / 2, 23.45, "Trace recombination + swap", ha="center", va="center",
        fontsize=10.0, color=TEXT_DARK)

# --- 3E. Archive update strip ---
ax.text(2.4, 20.35, "Archive update:", ha="left", va="center",
        fontsize=10.0, fontweight="bold", color=ORANGE_BORDER)
ax.text(17.8, 20.35, "new", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)
for cx, cy in [(20.4, 20.55), (21.3, 20.2), (20.9, 19.9)]:
    node(cx, cy, r=0.28, fc=ORANGE_FILL, ec=ORANGE, lw=0.4)
arrow((22.2, 20.35), (25.2, 20.35), color=NAVY_DARK, lw=0.85, ms=5.2)
ax.text(32.5, 20.35, "drop dominated", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)
arrow((39.8, 20.35), (42.8, 20.35), color=NAVY_DARK, lw=0.85, ms=5.2)
ax.text(51.4, 20.35, "deduplicated archive", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)

# Down arrow: Row 3 -> Row 4
block_arrow(W / 2, 18.0, W / 2, 15.9, color="#2E6CA4")


# ==============================================================================
# ROW 4: Outputs & decision support  (y: 0.6 .. 15.7, h = 15.1 = 1.51 in)
# ==============================================================================
rbox(0.5, 0.6, W - 1.0, 15.1, fc=GREEN_BG, ec=GREEN, lw=1.25, r=0.85, z=1)

# 3 sub-boxes: w = 21.0, 15.2, 20.8 (total 57.0 + 2*1.0 = 59.0)
o1x, o1w = 1.2, 21.0
o2x, o2w = 23.2, 15.2
o3x, o3w = 39.4, 20.8
for ox, ow_ in [(o1x, o1w), (o2x, o2w), (o3x, o3w)]:
    rbox(ox, 1.4, ow_, 13.5, fc="white", ec=GREEN, lw=0.9, r=0.6, z=2)

# --- 4A. Pareto archive & quality ---
ax.text(o1x + o1w / 2, 13.5, "Pareto archive & quality", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=GREEN)
ax0, ay0, aw, ah = 4.6, 3.8, 12.2, 7.6
arrow((ax0, ay0), (ax0 + aw, ay0), color=NAVY_DARK, lw=0.85, ms=5.0)
arrow((ax0, ay0), (ax0, ay0 + ah), color=NAVY_DARK, lw=0.85, ms=5.0)
ax.text(ax0 - 1.7, ay0 + ah / 2, r"$g_1$", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)
ax.text(ax0 + aw / 2, ay0 - 1.35, r"Cost $g_2$ (min)", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)

px = np.array([5.1, 6.2, 7.5, 9.0, 10.6, 12.3, 14.0])
py = np.array([10.5, 9.8, 8.8, 7.6, 6.4, 5.2, 4.35])
ax.plot(px, py, color=ORANGE, lw=1.2, zorder=4)
for x0, y0 in zip(px, py):
    node(x0, y0, r=0.28, fc=ORANGE_FILL, ec=ORANGE, lw=0.5, z=6)
for gx, gy in [(8.4, 9.9), (9.9, 9.5), (11.5, 9.2), (10.3, 8.2), (12.1, 8.0),
               (13.6, 7.8), (12.7, 6.8), (14.4, 6.5), (14.9, 5.4)]:
    node(gx, gy, r=0.23, fc=GREY_DOT, ec=GREY_DOT, lw=0.2, z=4)
ax.text(11.3, 11.1, "Pareto front", ha="center", va="center", fontsize=10.0, fontweight="bold", color=ORANGE)
ax.text(19.3, 9.0, "HV " + r"$\uparrow$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)
ax.text(19.3, 6.6, "IGD " + r"$\downarrow$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)

# --- 4B. Recommended seed ---
ax.text(o2x + o2w / 2, 13.5, "Recommended seed", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=GREEN)
rbox(o2x + 1.4, 6.2, o2w - 2.8, 4.4, fc=GREEN_CARD, ec=GREEN, lw=0.75, r=0.5, z=3)
ax.text(o2x + o2w / 2, 8.4, "Best spread on\nthe archive", ha="center", va="center",
        fontsize=10.0, color=TEXT_DARK, linespacing=1.2)
ax.text(o2x + o2w / 2, 3.8, "(non-dominated)", ha="center", va="center",
        fontsize=10.0, color=TEXT_DARK)

# --- 4C. Stakeholder decision ---
ax.text(o3x + o3w / 2, 13.5, "Stakeholder decision", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=GREEN)
sx0, sy0, sw, sh = 42.8, 3.8, 12.2, 7.6
arrow((sx0, sy0), (sx0 + sw, sy0), color=NAVY_DARK, lw=0.85, ms=5.0)
arrow((sx0, sy0), (sx0, sy0 + sh), color=NAVY_DARK, lw=0.85, ms=5.0)
ax.text(sx0 - 1.7, sy0 + sh / 2, r"$g_1$", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)
ax.text(sx0 + sw / 2, sy0 - 1.35, r"Cost $g_2$ (min)", ha="center", va="center", fontsize=10.0, color=TEXT_DARK)

spx = np.array([43.3, 44.7, 46.2, 47.9, 49.7, 51.6])
spy = np.array([10.5, 9.2, 7.9, 6.6, 5.4, 4.35])
ax.plot(spx, spy, color=ORANGE, lw=1.2, zorder=4)
for x0, y0 in zip(spx, spy):
    node(x0, y0, r=0.28, fc=ORANGE_FILL, ec=ORANGE, lw=0.5, z=6)

t_iso = np.linspace(0.0, 1.0, 40)
for shift_x, shift_y in [(1.4, 0.9), (2.7, 1.9), (4.0, 2.9)]:
    ix = 44.0 + shift_x + (7.2 - 0.5 * shift_x) * t_iso
    iy = 10.6 - 5.1 * (t_iso ** 0.72) + shift_y * (t_iso ** 0.5)
    mask = (ix <= sx0 + sw - 0.5) & (iy <= sy0 + sh - 0.2)
    ax.plot(ix[mask], iy[mask], ls=(0, (3.2, 1.8)), lw=0.95, color=BLUE_ISO, zorder=5)

ax.text(54.2, 10.8, "Iso-preference", ha="center", va="center", fontsize=10.0, color=BLUE_ISO)
ax.text(57.2, 7.0, "Budget\ntrade-offs", ha="center", va="center", fontsize=10.0, color=TEXT_DARK, linespacing=1.15)


# ==============================================================================
# Export pure vector PDF, SVG, and 300-DPI PNG preview
# ==============================================================================
pdf_path = OUT_DIR / "framework.pdf"
svg_path = OUT_DIR / "framework.svg"
png_path = OUT_DIR / "framework.png"

fig.savefig(pdf_path, format="pdf")
fig.savefig(svg_path, format="svg")
fig.savefig(png_path, format="png", dpi=300)
plt.close(fig)

for p in (pdf_path, svg_path, png_path):
    print(f"Saved {p} ({p.stat().st_size / 1024:.1f} KB)")
