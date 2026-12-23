"""Manuscript copies of trace figures with consistent terminology and legend placement."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

rev = Path(__file__).resolve().parents[3] / "MO_IGWO_Project" / "Revised"
tab = rev / "Tables"
figdir = rev / "Manuscript" / "figures"

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
})
nets = ["CKM_Peoria", "Oryctolagus", "CElegans", "Plasmodium"]
titles = {"CKM_Peoria": "CKM-Peoria", "Oryctolagus": "Oryctolagus", "CElegans": "C. elegans", "Plasmodium": "Plasmodium"}
w = 6.138

dfC = pd.read_csv(tab / "Frontier_Exposure_Analysis.csv")
sumC = pd.read_csv(tab / "stage5C_frontier_summary.csv")
figC, axes = plt.subplots(2, 2, figsize=(w, 5.8), constrained_layout=True)
handles = None
for ax, ds in zip(axes.ravel(), nets):
    g = dfC[dfC.Network == ds]
    hi = g[g.Group == "high_frontier"]
    lo = g[g.Group == "zero_frontier"]
    ax.scatter(lo["Frontier_Exp"], lo["Add_Gain"], s=12, c="#7f7f7f", alpha=0.7, linewidths=0, label="Zero-exposure sample", zorder=3)
    ax.scatter(hi["Frontier_Exp"], hi["Add_Gain"], s=12, c="#2e7d32", alpha=0.8, linewidths=0, label="High-exposure sample", zorder=3)
    row = sumC[sumC.Network == ds].iloc[0]
    ax.set_title(titles[ds] + "\n" + rf"$\rho_s={row.spearman_rho:.3f}$, high/zero gain {row.hi_gain_mean:.2f}/{row.lo_gain_mean:.2f}", pad=6)
    ax.set_xlabel(r"Cascade-frontier exposure frequency $\phi_S(u)$")
    ax.set_ylabel(r"Addition gain $\Delta_{\mathrm{add}}(u\mid S)$")
    ax.grid(True, lw=0.3, alpha=0.5)
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
figC.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
figC.savefig(figdir / "fig_stage5C_frontier_vs_gain.pdf")
figC.savefig(figdir / "fig_stage5C_frontier_vs_gain.png", dpi=300)
plt.close(figC)

dfB = pd.read_csv(tab / "stage5B_ablation_per_run.csv")
vars_ord = ["Full", "VarA_noCredit", "VarB_noFrontier", "VarC_noTrace"]
labels = ["Full", "A: no attribution", "B: no frontier", "C: no trace"]
colors = ["#1f4e79", "#5b9bd5", "#ed7d31", "#a5a5a5"]
figB, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
for ax, ds in zip(axes.ravel(), nets):
    data = [dfB[(dfB.dataset == ds) & (dfB.variant == v)]["hv_fixed"].to_numpy() for v in vars_ord]
    bp = ax.boxplot(data, patch_artist=True, widths=0.62,
                    medianprops=dict(color="black", lw=0.9),
                    whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                    flierprops=dict(marker="o", ms=3, lw=0.4))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_linewidth(0.6)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_title(titles[ds])
    ax.set_ylabel("Fixed-reference HV")
    ax.grid(True, axis="y", lw=0.3, alpha=0.5)
figB.savefig(figdir / "fig_stage5B_ablation_HV.pdf")
figB.savefig(figdir / "fig_stage5B_ablation_HV.png", dpi=300)
plt.close(figB)
print("figures updated")
