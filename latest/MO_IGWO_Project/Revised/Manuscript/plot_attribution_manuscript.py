from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

rev = Path(__file__).resolve().parents[3] / "MO_IGWO_Project" / "Revised"
tab = os.path.join(rev, "Tables")
fig = os.path.join(rev, "Manuscript", "figures")

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.labelsize": 11,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
})

nets = ["CKM_Peoria", "Oryctolagus", "CElegans", "Plasmodium"]
titles = {
    "CKM_Peoria": "CKM-Peoria",
    "Oryctolagus": "Oryctolagus",
    "CElegans": "C. elegans",
    "Plasmodium": "Plasmodium",
}
w = 6.138

dfA = pd.read_csv(os.path.join(tab, "Attribution_Marginal_Correlation.csv"))
sumA = pd.read_csv(os.path.join(tab, "stage5A_correlation_summary.csv"))
figA, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
for ax, ds in zip(axes.ravel(), nets):
    g = dfA[dfA.Network == ds]
    rnd = g[g.Source == "random"]
    st = g[g.Source == "stratified"]
    ax.scatter(rnd["Attribution"], rnd["Marginal_Gain"], s=12, c="#1f4e79",
               alpha=0.75, linewidths=0, label="Random sets", zorder=3)
    ax.scatter(st["Attribution"], st["Marginal_Gain"], s=12, c="#c45911",
               alpha=0.75, linewidths=0, marker="s", label="Stratified sets", zorder=3)
    lo = min(g["Attribution"].min(), g["Marginal_Gain"].min())
    hi = max(g["Attribution"].max(), g["Marginal_Gain"].max())
    pad = 0.05 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#666666",
            lw=0.7, ls="--", zorder=2)
    row = sumA[(sumA.Network == ds) & (sumA.Source == "all")].iloc[0]
    ax.set_title(titles[ds])
    ax.set_xlabel(r"Root-seed attribution $c_S(v)$")
    ax.set_ylabel(r"Marginal gain $\Delta(v\mid S)$")
    ax.text(0.04, 0.96,
            rf"Spearman correlation $= {row.spearman_rho:.3f}$" + "\n" +
            rf"95% CI [{row.ci95_lo:.3f}, {row.ci95_hi:.3f}]",
            transform=ax.transAxes, va="top", ha="left", fontsize=8)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.grid(True, lw=0.3, alpha=0.5)
axes[0, 0].legend(frameon=False, loc="lower right")
figA.savefig(os.path.join(fig, "fig_stage5A_attr_vs_marginal.pdf"))
figA.savefig(os.path.join(fig, "fig_stage5A_attr_vs_marginal.png"), dpi=300)
plt.close(figA)
print("saved attribution figure")
