#!/usr/bin/env python3
"""Figure 1: writes CLTM_vector.pdf, CLTM_vector.svg and the raster copy CLTM.png.

Coordinates were measured on the original 1024 x 859 raster. One data unit equals
one pixel of the raster and one PDF point, so line widths and font sizes are in
the same units as the geometry. Panel coordinates are written as read from the
magnified crops and converted by P().
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath

HERE = Path(__file__).resolve().parent
OUT = HERE / "CLTM_vector"
W, H = 1024, 859

for face in ("times.ttf", "timesi.ttf", "timesbd.ttf", "timesbi.ttf"):
    font_manager.fontManager.addfont(str(Path(r"C:\Windows\Fonts") / face))

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
})

REG = FontProperties(family="Times New Roman")
ITA = FontProperties(family="Times New Roman", style="italic")
BLD = FontProperties(family="Times New Roman", weight="bold")
BIT = FontProperties(family="Times New Roman", weight="bold", style="italic")


def rgb(r, g, b):
    return (r / 255, g / 255, b / 255)


TOP = rgb(223, 234, 244)
SOUTH = rgb(199, 214, 229)
EAST = rgb(176, 196, 221)
EDGE = rgb(150, 172, 194)
EDGE_LIGHT = rgb(196, 213, 231)
DASH = rgb(163, 181, 201)

NAVY = rgb(29, 54, 78)
ORANGE = rgb(238, 109, 10)
RED = rgb(172, 34, 36)

FILL = {"W": rgb(251, 251, 251), "P": rgb(240, 108, 6), "N": rgb(192, 40, 36), "p": rgb(251, 209, 176)}
RING = {"W": rgb(20, 22, 26), "P": rgb(150, 70, 14), "N": rgb(120, 20, 20), "p": rgb(196, 104, 42)}
RIM = {"W": rgb(12, 14, 18), "P": rgb(52, 24, 8), "N": rgb(58, 8, 8), "p": rgb(96, 50, 20)}
INK = {"W": rgb(10, 10, 12), "P": rgb(255, 244, 232), "N": rgb(255, 238, 236), "p": rgb(140, 105, 80)}

# Panel origins and magnification of the measurement crops.
ORIGIN = {
    (r, c): (x0, y0, k)
    for r, y0 in enumerate((30, 290, 525))
    for c, (x0, k) in enumerate(((105, 4.0), (398, 1024 / 262), (688, 1024 / 260)))
}


def P(panel, X, Y):
    x0, y0, k = ORIGIN[panel]
    return np.array([x0 + X / k, y0 + Y / k])


# Slab corners: TL, TR, BR, BL, BL', BR', outer top-right.
SLABS = {
    (0, 0): [(163, 155), (1026, 155), (926, 857), (48, 860), (60, 938), (941, 938), (1044, 225)],
    (0, 1): [(161, 150), (989, 152), (889, 838), (46, 840), (60, 915), (904, 915), (1005, 225)],
    (0, 2): [(150, 150), (1002, 152), (896, 845), (35, 845), (48, 922), (912, 922), (1019, 225)],
    (1, 0): [(161, 58), (1016, 58), (914, 762), (42, 765), (52, 842), (930, 842), (1032, 128)],
    (1, 1): [(161, 57), (979, 57), (880, 742), (46, 742), (57, 822), (895, 822), (996, 132)],
    (1, 2): [(143, 57), (987, 57), (880, 749), (27, 752), (37, 828), (896, 828), (1004, 135)],
    (2, 0): [(163, 78), (1022, 78), (915, 793), (45, 795), (57, 874), (930, 874), (1036, 150)],
    (2, 1): [(155, 76), (980, 77), (878, 773), (41, 773), (52, 853), (895, 853), (997, 155)],
    (2, 2): [(150, 78), (998, 80), (890, 780), (33, 782), (47, 860), (906, 860), (1015, 155)],
}

# Node centres (measured in image pixels) and state: W inactive, P positive seed,
# N negative seed, p later positive activation.
NODES = {
    (0, 0): {"A": (242.2, 95.6, "P"), "B": (312.3, 135.1, "N"), "C": (275.8, 206.8, "W"),
             "D": (187.6, 206.8, "W"), "E": (170.8, 135.8, "W")},
    (0, 1): {"A": (537.1, 95.6, "P"), "B": (603.9, 135.3, "N"), "C": (568.4, 205.9, "p"),
             "D": (481.2, 206.0, "W"), "E": (463.8, 134.9, "W")},
    (0, 2): {"A": (824.9, 95.6, "P"), "B": (893.5, 135.2, "N"), "C": (857.5, 206.0, "p"),
             "D": (768.8, 206.0, "p"), "E": (751.7, 135.1, "W")},
    (1, 0): {"A": (241.1, 334.8, "P"), "B": (308.4, 371.4, "N"), "C": (273.8, 444.5, "W"),
             "D": (183.5, 446.3, "W"), "E": (168.8, 371.0, "W")},
    (1, 1): {"A": (535.3, 334.9, "P"), "B": (601.8, 371.2, "N"), "C": (566.6, 443.7, "p"),
             "D": (475.5, 445.6, "W"), "E": (463.5, 370.9, "W")},
    (1, 2): {"A": (821.6, 334.9, "P"), "B": (888.1, 371.3, "N"), "C": (853.0, 443.9, "p"),
             "D": (762.3, 445.5, "p"), "E": (749.5, 371.0, "W")},
    (2, 0): {"A": (243.0, 573.1, "P"), "B": (308.8, 611.3, "N"), "C": (273.8, 685.0, "W"),
             "D": (187.3, 685.0, "W"), "E": (170.5, 611.3, "W")},
    (2, 1): {"A": (534.8, 573.1, "P"), "B": (600.5, 611.0, "N"), "C": (565.1, 684.2, "p"),
             "D": (476.0, 685.0, "W"), "E": (462.0, 611.2, "W")},
    (2, 2): {"A": (824.2, 573.1, "P"), "B": (890.4, 611.2, "N"), "C": (854.0, 684.3, "p"),
             "D": (767.6, 684.7, "p"), "E": (751.2, 611.2, "W")},
}

# Arcs: colour code and Bezier points from start to arrow tip.
ARCS = {
    (0, 0): [("k", (325, 396), (420, 380), (487, 312)), ("k", (617, 310), (678, 362), (752, 394)),
             ("k", (567, 352), (622, 432), (660, 522), (672, 624)), ("k", (798, 499), (764, 560), (726, 628)),
             ("k", (609, 709), (515, 682), (408, 708)), ("k", (305, 634), (287, 560), (268, 502))],
    (0, 1): [("k", (320, 386), (410, 374), (482, 305)), ("k", (607, 304), (662, 350), (737, 385)),
             ("o", (561, 344), (615, 428), (646, 505), (655, 610)), ("r", (775, 486), (746, 546), (706, 614)),
             ("k", (595, 690), (502, 667), (396, 690)), ("k", (299, 618), (282, 545), (263, 491))],
    (0, 2): [("k", (313, 388), (404, 374), (476, 308)), ("k", (604, 306), (662, 352), (736, 388)),
             ("o", (559, 346), (615, 430), (649, 505), (656, 615)), ("r", (779, 491), (750, 548), (710, 618)),
             ("o", (594, 693), (503, 670), (396, 694)), ("k", (293, 623), (277, 550), (257, 495))],
    (1, 0): [("k", (745, 300), (680, 282), (612, 230)), ("k", (562, 266), (612, 332), (649, 422), (663, 534)),
             ("k", (789, 401), (757, 470), (716, 545)), ("k", (601, 624), (505, 605), (390, 624)),
             ("k", (291, 548), (277, 480), (257, 408)), ("k", (320, 385), (400, 462), (500, 522), (606, 577))],
    (1, 1): [("k", (728, 293), (662, 275), (600, 225)), ("o", (553, 258), (610, 340), (642, 422), (648, 525)),
             ("r", (769, 392), (740, 450), (700, 528)), ("k", (589, 608), (492, 592), (377, 608)),
             ("k", (286, 533), (274, 470), (257, 397)), ("k", (313, 376), (390, 450), (500, 516), (598, 562))],
    (1, 2): [("k", (719, 294), (655, 275), (591, 225)), ("o", (542, 261), (600, 345), (632, 427), (640, 528)),
             ("r", (762, 396), (734, 455), (691, 533)), ("o", (576, 613), (486, 597), (371, 611)),
             ("k", (273, 541), (261, 478), (241, 399)), ("k", (302, 380), (380, 456), (480, 522), (586, 567))],
    (2, 0): [("k", (330, 322), (420, 305), (488, 240)), ("k", (619, 240), (680, 290), (743, 320)),
             ("k", (570, 285), (626, 355), (664, 432), (667, 562)), ("k", (601, 643), (510, 620), (402, 640)),
             ("k", (303, 567), (284, 490), (270, 428))],
    (2, 1): [("k", (316, 314), (406, 300), (473, 233)), ("k", (601, 234), (660, 284), (722, 310)),
             ("o", (550, 275), (606, 350), (642, 432), (646, 548)), ("k", (582, 630), (494, 603), (377, 628)),
             ("k", (283, 552), (267, 480), (253, 415))],
    (2, 2): [("k", (316, 317), (406, 303), (473, 235)), ("k", (602, 236), (662, 286), (724, 312)),
             ("o", (554, 277), (611, 355), (646, 432), (648, 550)), ("o", (585, 634), (497, 610), (388, 630)),
             ("k", (292, 557), (276, 490), (255, 420))],
}

# Dashed identity segments: x positions per column for the two inter-layer gaps.
DASH_X = {
    0: ([173.0, 193.0, 242.6, 276.0, 311.0], [172.3, 193.0, 242.6, 276.0, 309.4]),
    1: ([466.2, 486.5, 535.3, 567.2, 600.3], [465.0, 485.0, 534.5, 566.0, 600.0]),
    2: ([754.0, 774.2, 824.3, 857.5, 890.8], [753.5, 773.5, 823.5, 856.0, 889.8]),
}


def bezier(pts, n=200):
    t = np.linspace(0, 1, n)[:, None]
    p = [np.asarray(q, float) for q in pts]
    if len(p) == 3:
        return (1 - t) ** 2 * p[0] + 2 * (1 - t) * t * p[1] + t ** 2 * p[2]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


def poly(ax, pts, face, edge="none", lw=0.0, z=1, alpha=None):
    ax.add_patch(Polygon(pts, closed=True, facecolor=face, edgecolor=edge, linewidth=lw,
                         joinstyle="round", zorder=z, alpha=alpha))


def line(ax, pts, color, lw, z, cap="round", dashes=None):
    pts = np.asarray(pts)
    kw = {"color": color, "linewidth": lw, "zorder": z, "solid_capstyle": cap}
    if dashes:
        kw.update(linestyle=(0, dashes), dash_capstyle="butt")
    ax.plot(pts[:, 0], pts[:, 1], **kw)


def draw_slab(ax, panel):
    TL, TR, BR, BL, BL2, BR2, E = [P(panel, *q) for q in SLABS[panel]]
    poly(ax, [TR, E, BR2, BR], EAST, EDGE, 1.2, z=1)
    poly(ax, [BL, BR, BR2, BL2], SOUTH, EDGE, 1.2, z=1.1)
    poly(ax, [TL, TR, BR, BL], TOP, z=1.2)
    line(ax, [TL, TR], EDGE_LIGHT, 1.2, 1.3)
    line(ax, [TL, BL], EDGE, 1.3, 1.3)
    line(ax, [TR, BR], EDGE, 1.0, 1.3)
    line(ax, [BL, BR], EDGE, 1.5, 1.4)


def arrow_head(ax, tip, direction, length, half, color, z):
    d = direction / np.linalg.norm(direction)
    n = np.array([-d[1], d[0]])
    base = tip - d * length
    poly(ax, [tip, base + n * half, base - n * half], color, color, 0.6, z=z)


def draw_arc(ax, panel, spec):
    code, *pts = spec
    color = {"k": NAVY, "o": ORANGE, "r": RED}[code]
    lw = {"k": 2.2, "o": 1.9, "r": 1.9}[code]
    length, half = (12.0, 5.3) if code == "k" else (11.5, 4.7)
    curve = bezier([P(panel, *q) for q in pts])
    tip = curve[-1]
    dist = np.linalg.norm(curve - tip, axis=1)
    cut = np.nonzero(dist > length * 0.85)[0][-1]
    line(ax, curve[: cut + 1], color, lw, z=3)
    back = curve[np.nonzero(dist > length)[0][-1]]
    arrow_head(ax, tip, tip - back, length, half, color, z=3.1)


def draw_node(ax, x, y, state, label):
    r = 14.6
    for grow, a in ((5.0, 0.030), (3.4, 0.040), (2.0, 0.050), (0.8, 0.060)):
        ax.add_patch(Circle((x + 3.0, y + 3.2), r + grow, facecolor=rgb(40, 60, 90),
                            edgecolor="none", alpha=a, zorder=4))
    ax.add_patch(Circle((x + 0.7, y + 0.8), r + 0.1, facecolor=RIM[state], edgecolor="none", zorder=5))
    lw = 1.5 if state == "W" else 1.0
    ax.add_patch(Circle((x - 0.1, y - 0.15), r - lw / 2, facecolor=FILL[state],
                        edgecolor=RING[state], linewidth=lw, zorder=5.1))
    em = 23.6
    ink = TextPath((0, 0), label, size=em, prop=REG).get_extents()
    ax.text(x - (ink.x0 + ink.x1) / 2, y + (ink.y0 + ink.y1) / 2, label, fontproperties=REG,
            fontsize=em, color=INK[state], ha="left", va="baseline", zorder=6)


def fit_text(ax, segments, box, color, z=7):
    """Place text segments so that their ink fills box = (x0, y0, x1, y1) in width.

    Each segment is (string, font, relative size, baseline drop in em, leading gap in em).
    """
    x, lo, hi, left, right, placed = 0.0, [], [], None, None, []
    for text, font, size, drop, gap in segments:
        x += gap
        tp = TextPath((x, -drop), text, size=size, prop=font)
        ext = tp.get_extents()
        lo.append(ext.y0)
        hi.append(ext.y1)
        left = ext.x0 if left is None else min(left, ext.x0)
        right = ext.x1 if right is None else max(right, ext.x1)
        placed.append((text, font, size, drop, x))
        x += TextPath((0, 0), text + "l", size=size, prop=font).get_extents().x1 \
            - TextPath((0, 0), "l", size=size, prop=font).get_extents().x1
    bx0, by0, bx1, by1 = box
    s = (bx1 - bx0) / (right - left)
    mid_y = (min(lo) + max(hi)) / 2
    for text, font, size, drop, pos in placed:
        ax.text(bx0 + (pos - left) * s, (by0 + by1) / 2 + (mid_y + drop) * s, text,
                fontproperties=font, fontsize=size * s, color=color,
                ha="left", va="baseline", zorder=z)
    return s


def draw_labels(ax):
    ink = rgb(8, 8, 10)
    for name, box in (("Layer 1", (15, 144, 92, 169)), ("Layer 2", (15, 378.5, 95, 402.5)),
                      ("Layer 3", (15, 621, 94.5, 645))):
        fit_text(ax, [(name, REG, 1.0, 0.0, 0.0)], box, ink)
    # Time labels: italic T, two-bar equals sign as in the original, and the digit.
    for t_box, eq_x, digit, d_box in (
            ((207.0, 795.6, 223.0, 815.0), 228.2, "0", (253.2, 795.5, 265.8, 815.0)),
            ((497.0, 796.0, 513.0, 815.0), 517.2, "1", (545.2, 796.0, 551.8, 815.0)),
            ((786.0, 795.6, 802.0, 815.0), 806.4, "2", (832.4, 795.5, 843.9, 815.0))):
        fit_text(ax, [("T", ITA, 1.0, 0.0, 0.0)], t_box, ink)
        for y in (804.2, 810.0):
            poly(ax, [(eq_x, y), (eq_x + 17.0, y), (eq_x + 17.0, y + 1.6), (eq_x, y + 1.6)], ink, z=7)
        fit_text(ax, [(digit, REG, 1.0, 0.0, 0.0)], d_box, ink)
    for x in (986.8, 997.6, 1008.4):
        ax.add_patch(Circle((x, 783.6), 2.6, facecolor=ink, edgecolor="none", zorder=7))

    fit_text(ax, [("S", BIT, 1.0, 0.0, 0.0), ("P", BIT, 0.70, 0.17, 0.0),
                  ("(+1)", BLD, 1.0, 0.0, 0.22)], (198.3, 43, 260.0, 62), ORANGE)
    fit_text(ax, [("S", BIT, 1.0, 0.0, 0.0), ("N", BIT, 0.70, 0.17, 0.0),
                  ("(\u22121)", BLD, 1.0, 0.0, 0.22)], (288.3, 43.5, 351.0, 61.5), RED)

    panel = (0, 0)
    for start, tip, color, lw, length, half in (
            ((545.5, 148), (546, 193), ORANGE, 1.4, 7.5, 3.4),
            ((832, 150), (831.5, 346), rgb(190, 70, 72), 1.3, 10.0, 4.0)):
        a, b = P(panel, *start), P(panel, *tip)
        d = (b - a) / np.linalg.norm(b - a)
        line(ax, [a, b - d * length * 0.8], color, lw, z=3, cap="butt")
        arrow_head(ax, b, d, length, half, color if lw > 1.35 else RED, z=3.1)


def main():
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    for panel in SLABS:
        draw_slab(ax, panel)

    for col, gaps in DASH_X.items():
        for upper, xs in enumerate(gaps):
            _, _, BR, BL, *_ = [P((upper, col), *q) for q in SLABS[(upper, col)]]
            next_top = P((upper + 1, col), *SLABS[(upper + 1, col)][0])[1]
            for x in xs:
                line(ax, [(x, (BL[1] + BR[1]) / 2 + 0.8), (x, next_top - 0.5)], DASH, 1.55,
                     z=2, dashes=(4.8, 2.8))

    for panel, arcs in ARCS.items():
        for spec in arcs:
            draw_arc(ax, panel, spec)

    for panel, nodes in NODES.items():
        for label, (x, y, state) in nodes.items():
            draw_node(ax, x, y, state, label)

    draw_labels(ax)

    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    fig.savefig(OUT.with_suffix(".svg"), facecolor="white")
    # Raster copy under the old file name, so both formats always show the same figure.
    fig.savefig(HERE / "CLTM.png", dpi=288, facecolor="white")
    # Raster previews for comparison with the original, written only in the working tree.
    preview = HERE.parent / "MO_IGWO_Project/Revised/Manuscript/audit_exec_doc/fig1_vector"
    if preview.is_dir():
        fig.savefig(preview / "preview.png", dpi=72, facecolor="white")
        fig.savefig(preview / "preview_2x.png", dpi=144, facecolor="white")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
