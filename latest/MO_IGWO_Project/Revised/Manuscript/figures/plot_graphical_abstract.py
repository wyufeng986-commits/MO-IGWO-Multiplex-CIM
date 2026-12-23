"""Elsevier graphical abstract for the revised MO-IGWO manuscript.

The canvas is 13.28 in by 5.31 in, matching the 13 cm by 5 cm display ratio.
Text is sized so that it remains readable when the image is reduced to
13 cm in width, a scale of about 0.385. PNG output at 300 dpi is
3984 by 1593 pixels, above the 1328 by 531 pixel minimum.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.default": "it",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
})

NAVY = "#1F4E79"
ORANGE = "#E87722"
RED = "#C8102E"
GREEN = "#375623"
GREY = "#8D99AE"
TEXT = "#1A1A1A"

W_IN, H_IN = 13.28, 5.31
fig, ax = plt.subplots(figsize=(W_IN, H_IN), facecolor="white")
ax.set_xlim(0, 132.8)
ax.set_ylim(0, 53.1)
ax.set_aspect("equal")
ax.axis("off")
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)


def box(x, y, w, h, fc, ec, lw=1.8):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1,
    ))


def arrow(p0, p1, color=NAVY, lw=2.0, ms=18, z=6):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color,
        linewidth=lw, zorder=z, shrinkA=0, shrinkB=0,
    ))


def node(x, y, fc="white", ec=NAVY, r=1.2, z=4):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=z))


ax.text(
    66.4, 49.2,
    "Competitive influence maximization on directed multiplex networks",
    ha="center", va="center", fontsize=23, fontweight="bold", color=NAVY,
)

pw, py, ph = 30.4, 9.2, 35.6
panels = [
    (1.2, "Directed multiplex", "#F4F8FC", NAVY),
    (34.6, "Two objectives", "#FFF8F1", "#C55A11"),
    (68.0, "MO-IGWO", "#FFF8F1", "#C55A11"),
    (101.2, "Pareto archive", "#F4F9F1", GREEN),
]
for x, title, fc, ec in panels:
    box(x, py, pw, ph, fc, ec)
    ax.text(x + pw / 2, py + ph - 3.4, title, ha="center", va="center",
            fontsize=20, fontweight="bold", color=ec)

# Panel 1
x0 = 1.2
layer_cols = ["#D6E6F5", "#E7F0F8", "#F4F8FC"]
positions = [(13.0, 0.3), (17.5, 1.5), (21.6, 0.1), (25.6, 1.6)]
for li, base in enumerate([29.5, 23.0, 16.5]):
    pts = [(x0 + 2.4, base - 1.3), (x0 + 27.6, base - 1.3),
           (x0 + 28.8, base + 2.3), (x0 + 3.6, base + 2.3)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=layer_cols[li],
                         edgecolor="#8CB9DC", linewidth=1.2, zorder=2))
    ax.text(x0 + 3.6, base + 0.5, f"Layer {li + 1}", ha="left", va="center",
            fontsize=15, color=NAVY, zorder=5)
    coords = [(x0 + px, base + pyy) for px, pyy in positions]
    for a, b in [(0, 1), (1, 2), (3, 2), (0, 2)]:
        if li == 1 and (a, b) == (0, 2):
            continue
        if li == 2 and (a, b) == (3, 2):
            continue
        # Stop at the node rims so that the arrowheads stay visible.
        pa, pb = np.array(coords[a]), np.array(coords[b])
        u = (pb - pa) / np.linalg.norm(pb - pa)
        arrow(pa + 1.0 * u, pb - 1.05 * u, color="#4A6781", lw=1.2, ms=10, z=3)
    for j, (cx, cy) in enumerate(coords):
        fc = "white"
        if j == 1:
            fc = ORANGE
        if j == 3:
            fc = RED
        node(cx, cy, fc=fc, r=0.95)

node(x0 + 4.2, 12.0, fc=ORANGE, r=0.9)
ax.text(x0 + 5.8, 12.0, "positive", ha="left", va="center", fontsize=15, color=TEXT)
node(x0 + 16.4, 12.0, fc=RED, r=0.9)
ax.text(x0 + 18.0, 12.0, "negative", ha="left", va="center", fontsize=15, color=TEXT)

# Panel 2
x1 = 34.6
box(x1 + 1.6, 24.0, 27.2, 11.4, "white", ORANGE, lw=1.3)
ax.text(x1 + pw / 2, 32.0, r"Maximize spread $\sigma_P$",
        ha="center", va="center", fontsize=17, color=TEXT)
ax.text(x1 + pw / 2, 27.2, "under competition",
        ha="center", va="center", fontsize=16, color=TEXT)

box(x1 + 1.6, 11.2, 27.2, 11.0, "white", ORANGE, lw=1.3)
ax.text(x1 + pw / 2, 18.8, r"Minimize cost $g_2$",
        ha="center", va="center", fontsize=17, color=TEXT)
ax.text(x1 + pw / 2, 14.2, "arcs on all layers",
        ha="center", va="center", fontsize=16, color=TEXT)

# Panel 3
x2 = 68.0
items = [
    (32.4, "Fixed-size seed sets"),
    (26.4, "Discrete search"),
    (20.4, "Root-seed attribution"),
    (14.4, "Cascade-frontier exposure\nfrequency"),
]
for yy, label in items:
    box(x2 + 1.4, yy - 2.45, 27.6, 4.9, "white", "#E0A060", lw=1.2)
    ax.text(x2 + pw / 2, yy, label, ha="center", va="center", fontsize=16.5, color=TEXT,
            linespacing=0.95)

# Panel 4
x3 = 101.2
ox, oy = x3 + 7.0, 19.0
arrow((ox, oy), (ox + 18.5, oy), color=TEXT, lw=1.4, ms=12)
arrow((ox, oy), (ox, oy + 15.0), color=TEXT, lw=1.4, ms=12)
ax.text(ox + 9.2, oy - 2.8, r"Cost $g_2$", ha="center", va="center", fontsize=16)
ax.text(ox - 2.7, oy + 7.5, r"$\sigma_P$", ha="center", va="center", fontsize=18, rotation=90)

rng = np.random.default_rng(7)
dom_x = rng.uniform(ox + 1.5, ox + 16.5, 18)
dom_y = rng.uniform(oy + 1.2, oy + 8.8, 18)
ax.scatter(dom_x, dom_y, s=30, color=GREY, zorder=3)
fx = np.array([1.0, 3.2, 5.8, 8.6, 11.6, 14.4, 16.6])
fy = np.array([2.4, 5.8, 8.3, 10.2, 11.6, 12.6, 13.2])
ax.plot(ox + fx, oy + fy, color=ORANGE, linewidth=2.6, marker="o", markersize=7, zorder=4)
ax.text(x3 + pw / 2, 12.2, "Trade-off solutions", ha="center", va="center",
        fontsize=16, color=GREEN)

for xa in [31.6, 65.0, 98.4]:
    arrow((xa, 27.0), (xa + 3.0, 27.0), lw=2.4, ms=22)

ax.text(
    66.4, 4.6,
    "Higher hypervolume than continuous baselines on all ten networks",
    ha="center", va="center", fontsize=18, color=TEXT,
)

for ext in ("pdf", "svg"):
    fig.savefig(OUT / f"graphical_abstract.{ext}", facecolor="white")
fig.savefig(OUT / "graphical_abstract.png", dpi=300, facecolor=fig.get_facecolor())
fig.savefig(OUT / "graphical_abstract.tiff", dpi=300, facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)
print("wrote graphical abstract")
