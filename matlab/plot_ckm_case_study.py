import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_DIR = os.path.join(ROOT, "matlab", "experiment_results", "v4_rev2", "CKM_Peoria")
FIG_DIR = os.path.join(ROOT, "figures")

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
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "axes.linewidth": 0.9,
    "axes.unicode_minus": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MO_SCATTER_STYLE = {
    "MOEAD":      dict(marker="H", s=66, facecolors="none", edgecolors="#882255", linewidths=1.60, alpha=0.95, zorder=2, label="MOEA/D"),
    "MOPSO":      dict(marker="s", s=70, facecolors="none", edgecolors="#0072B2", linewidths=1.65, alpha=0.95, zorder=3, label="MOPSO"),
    "MOGWO":      dict(marker="D", s=64, facecolors="none", edgecolors="#009E73", linewidths=1.65, alpha=0.95, zorder=3, label="MOGWO"),
    "NSGA2":      dict(marker="^", s=68, facecolors="none", edgecolors="#332288", linewidths=1.60, alpha=0.95, zorder=4, label="NSGA-II"),
    "MO_IGWO_v4": dict(marker="o", s=56, c="#D55E00", edgecolors="#3D1A00", linewidths=0.65, alpha=0.95, zorder=5, label="MO-IGWO"),
}
CENT_STYLE = {
    "Degree":      dict(color="#56B4E9", marker="^", s=92, label="DC"),
    "Betweenness": dict(color="#E69F00", marker="v", s=92, label="BC"),
    "Closeness":   dict(color="#CC79A7", marker="P", s=92, label="CC"),
    "PageRank":    dict(color="#000000", marker="*", s=110, label="PageRank"),
    "KShell":      dict(color="#999999", marker="X", s=92, label="K-shell"),
}

def holm(ps):
    idx = np.argsort(ps); m = len(ps); out = np.zeros(m); mx = 0.0
    for r, i in enumerate(idx):
        mx = max(mx, min(1.0, ps[i] * (m - r))); out[i] = mx
    return out

def _lowcost_band_hi(mo_g2, mo_g1):
    g2_max, g2_min = float(max(mo_g2)), float(min(mo_g2))
    span = max(g2_max - g2_min, 1.0)
    g1_span = float(np.ptp(mo_g1)) if mo_g1 else 0.0
    if g2_max <= 15.0:
        band_hi = 6.0
    elif g2_max <= 115.0 and g1_span < 25.0:
        band_hi = 42.0
    elif g2_max <= 200.0:
        band_hi = min(120.0, max(g2_max * 1.15, 1.0))
    else:
        band_hi = float(min(160.0, max(g2_min + 0.22 * span, 80.0)))
    band_hi = max(band_hi, 1.0)
    if band_hi >= g2_max - 1e-9:
        band_hi = g2_min + 0.35 * span
    return band_hi

df = pd.read_csv(os.path.join(DS_DIR, "all_runs.csv"))
ig_df = df[df["algorithm"] == "MO_IGWO_v4"].sort_values("run").reset_index(drop=True)
n_runs = len(ig_df)
ig_hv = ig_df["hv"].to_numpy(float)

# Median HV run (closest to median, matching build_paper_v4_5alg.py)
med_val = float(np.median(ig_hv))
med_run = int(ig_df.loc[np.argmin(np.abs(ig_hv - med_val)), "run"])
print(f"=== CKM-Peoria ({n_runs} runs) | median HV = {med_val:.4f} | median run = #{med_run} ===")

bs = ["MOPSO", "MOGWO", "NSGA2", "MOEAD"]
raw_ps = [wilcoxon(ig_hv, df[df["algorithm"] == a].sort_values("run")["hv"].to_numpy(float)).pvalue for a in bs]
h_ps = dict(zip(bs, holm(raw_ps)))

for alg in ["MO_IGWO_v4"] + bs:
    s = df[df["algorithm"] == alg].sort_values("run")
    hv = s["hv"].to_numpy(float); igd = s["igd"].to_numpy(float)
    nnd = s["n_nd"].to_numpy(float)
    cav = s["cov_alg_v4"].mean(); cva = s["cov_v4_alg"].mean()
    if alg == "MO_IGWO_v4":
        print(f"  {alg:12s} | evals={s['unique_evals'].mean():6.1f} | t={s['runtime_s'].mean():5.2f}s | HV={hv.mean():.4f} +/- {hv.std(ddof=1):.4f} | IGD={igd.mean():.4f} +/- {igd.std(ddof=1):.4f} | |A_ND|={nnd.mean():.1f}")
    else:
        w = int((ig_hv > hv).sum())
        print(f"  {alg:12s} | evals={s['unique_evals'].mean():6.1f} | t={s['runtime_s'].mean():5.2f}s | HV={hv.mean():.4f} +/- {hv.std(ddof=1):.4f} | IGD={igd.mean():.4f} +/- {igd.std(ddof=1):.4f} | |A_ND|={nnd.mean():.1f} | cov={cav:.3f}/{cva:.3f} | wins={w}/{n_runs} | p_Holm={h_ps[alg]:.2e}")

# Plot median-HV Pareto front
fdir = os.path.join(DS_DIR, "fronts")
mo_g1, mo_g2 = [], []
mo_dfs = {}
for alg in ["MOEAD", "MOPSO", "MOGWO", "NSGA2", "MO_IGWO_v4"]:
    fdf = pd.read_csv(os.path.join(fdir, f"r{med_run:02d}_{alg}.csv")).sort_values("f2")
    mo_dfs[alg] = fdf
    if len(fdf) > 0:
        mo_g2.extend(fdf["f2"].to_numpy(float).tolist())
        mo_g1.extend((-fdf["f1"].to_numpy(float)).tolist())

cdf = pd.read_csv(os.path.join(DS_DIR, "centrality_singletons.csv"))
print("\n=== Centrality singletons ===")
print(cdf.to_string(index=False))
cent_rows = [r for r in cdf.itertuples() if r.method in CENT_STYLE]
cent_g2 = [float(r.f2) for r in cent_rows]
cent_g1 = [-float(r.f1) for r in cent_rows]

g2_hi = max(mo_g2)
xpad_mo = max(0.6, 0.08 * max(g2_hi, 1.0))
mo_xl = (-2.0 if g2_hi > 15.0 else -0.5, g2_hi + xpad_mo)
ypad_mo = 0.10 * max(float(np.ptp(mo_g1)), 1.0)
yl_mo = (min(mo_g1) - ypad_mo, max(mo_g1) + ypad_mo)
if cent_g2:
    xpad_c = max(0.6, 0.04 * max(max(cent_g2), 1.0))
    ypad_c = 0.08 * max(float(np.ptp(cent_g1 + list(yl_mo))), 1.0)
    mo_xl = (mo_xl[0], max(mo_xl[1], max(cent_g2) + xpad_c))
    yl_mo = (min(yl_mo[0], min(cent_g1) - ypad_c), max(yl_mo[1], max(cent_g1) + ypad_c))

fig, ax = plt.subplots(figsize=(6.0, 5.15), facecolor="white")
ax.set_facecolor("#FBFBFA")
ax.grid(False)
ax.set_axisbelow(True)

shade_right = min(_lowcost_band_hi(mo_g2, mo_g1), mo_xl[1])
ax.axvspan(mo_xl[0], shade_right, facecolor="#D55E00", alpha=0.08, zorder=0, label="Low-cost band")

for alg in ["MOPSO", "MOGWO", "NSGA2", "MOEAD", "MO_IGWO_v4"]:
    fdf = mo_dfs[alg]
    if len(fdf) > 0:
        ax.scatter(fdf["f2"].to_numpy(float), -fdf["f1"].to_numpy(float), **MO_SCATTER_STYLE[alg])

for method in ["Degree", "Betweenness", "Closeness", "PageRank", "KShell"]:
    sub = [r for r in cent_rows if r.method == method]
    if not sub:
        continue
    cst = CENT_STYLE[method]
    ax.scatter([float(r.f2) for r in sub], [-float(r.f1) for r in sub],
               s=cst["s"], c=cst["color"], marker=cst["marker"], alpha=0.95,
               edgecolors="white", linewidths=0.7, zorder=7, label=cst["label"])

ax.set_xlim(mo_xl); ax.set_ylim(yl_mo); ax.set_box_aspect(0.78)
for spine in ("top", "right"): ax.spines[spine].set_visible(False)
for spine in ("left", "bottom"):
    ax.spines[spine].set_color("#333333"); ax.spines[spine].set_linewidth(1.1)
ax.tick_params(direction="out", colors="#333333", labelsize=11)
ax.set_xlabel(r"Deployment cost $g_2$", fontsize=12)
ax.set_ylabel(r"Negated positive spread $g_1$", fontsize=12)

leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, borderaxespad=0.0,
                columnspacing=1.2, handletextpad=0.5, frameon=True, fontsize=10.0,
                framealpha=0.95, edgecolor="#CCCCCC", fancybox=False)
leg.get_frame().set_linewidth(0.8)

out_base = os.path.join(FIG_DIR, "fig04_pareto_CKM_Peoria_mo")
fig.savefig(out_base + ".pdf", bbox_inches="tight", dpi=300)
fig.savefig(out_base + ".png", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"\n[FIG] Saved {out_base}.pdf/.png")

# Top-10 frequent MO-IGWO archive nodes across all runs
cnt = Counter()
for r in range(1, n_runs + 1):
    fdf = pd.read_csv(os.path.join(fdir, f"r{r:02d}_MO_IGWO_v4.csv"))
    for s in fdf["seeds"].astype(str):
        for nid in s.split(";"):
            if nid.strip():
                cnt[int(nid.strip())] += 1
top10_mo = [nid for nid, _ in cnt.most_common(10)]
tdf = pd.read_csv(os.path.join(DS_DIR, "centrality_top10.csv"))
cmap = {}
for r in tdf.itertuples():
    cmap[r.method] = [int(x) for x in str(r.top10).split(";")[:10]]

print("\n=== Top-10 MO-IGWO nodes (node:count) ===")
print([(n, cnt[n]) for n in top10_mo])
print("\n=== LaTeX rows for tab:nodes_ckm ===")
order = ["Degree", "Betweenness", "Closeness", "PageRank", "KShell"]
for i in range(10):
    cells = [str(top10_mo[i])]
    for m in order:
        v = cmap[m][i]
        if v == top10_mo[i]:
            cells.append(f"\\sameidx{{{v}}}")
        elif v in top10_mo:
            cells.append(f"\\simidx{{{v}}}")
        else:
            cells.append(str(v))
    prefix = r"\multirow{10}{*}{CKM-Peoria} & " if i == 0 else " & "
    print(prefix + " & ".join(cells) + r" \\")
probs = [f"{100.0*len(set(cmap[m]) & set(top10_mo))/10:.1f}\\%" for m in order]
print("Probability & -- & " + " & ".join(probs) + r" \\")
