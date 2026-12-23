from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

rev = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
tab = os.path.join(rev, 'Tables')
fig = os.path.join(rev, 'Figures')
os.makedirs(fig, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.6,
})

nets = ['CKM_Peoria', 'Oryctolagus', 'CElegans', 'Plasmodium']
titles = {
    'CKM_Peoria': 'CKM-Peoria',
    'Oryctolagus': 'Oryctolagus',
    'CElegans': 'C. elegans',
    'Plasmodium': 'Plasmodium',
}
w = 6.138

# --- Fig Stage5A: attribution vs marginal gain ---
dfA = pd.read_csv(os.path.join(tab, 'Attribution_Marginal_Correlation.csv'))
sumA = pd.read_csv(os.path.join(tab, 'stage5A_correlation_summary.csv'))
figA, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
for ax, ds in zip(axes.ravel(), nets):
    g = dfA[dfA.Network == ds]
    rnd = g[g.Source == 'random']
    st = g[g.Source == 'stratified']
    ax.scatter(rnd['Attribution'], rnd['Marginal_Gain'], s=12, c='#1f4e79',
               alpha=0.75, linewidths=0, label='Random sets', zorder=3)
    ax.scatter(st['Attribution'], st['Marginal_Gain'], s=12, c='#c45911',
               alpha=0.75, linewidths=0, marker='s', label='Stratified sets', zorder=3)
    lo = min(g['Attribution'].min(), g['Marginal_Gain'].min())
    hi = max(g['Attribution'].max(), g['Marginal_Gain'].max())
    pad = 0.05 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='#666666',
            lw=0.7, ls='--', zorder=2)
    row = sumA[(sumA.Network == ds) & (sumA.Source == 'all')].iloc[0]
    ax.set_title(titles[ds])
    ax.set_xlabel(r'Root-seed attribution $c_S(v)$')
    ax.set_ylabel(r'Marginal gain $\Delta(v\mid S)$')
    ax.text(0.04, 0.96,
            rf'$\rho_s={row.spearman_rho:.3f}$' + '\n' +
            rf'95% CI [{row.ci95_lo:.3f}, {row.ci95_hi:.3f}]',
            transform=ax.transAxes, va='top', ha='left', fontsize=8)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.grid(True, lw=0.3, alpha=0.5)
axes[0, 0].legend(frameon=False, loc='lower right')
figA.savefig(os.path.join(fig, 'fig_stage5A_attr_vs_marginal.pdf'))
figA.savefig(os.path.join(fig, 'fig_stage5A_attr_vs_marginal.png'), dpi=300)
plt.close(figA)

# --- Fig Stage5C: frontier vs add gain ---
dfC = pd.read_csv(os.path.join(tab, 'Frontier_Exposure_Analysis.csv'))
sumC = pd.read_csv(os.path.join(tab, 'stage5C_frontier_summary.csv'))
figC, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
for ax, ds in zip(axes.ravel(), nets):
    g = dfC[dfC.Network == ds]
    hi = g[g.Group == 'high_frontier']
    lo = g[g.Group == 'zero_frontier']
    ax.scatter(lo['Frontier_Exp'], lo['Add_Gain'], s=12, c='#7f7f7f',
               alpha=0.7, linewidths=0, label='Zero-frontier sample', zorder=3)
    ax.scatter(hi['Frontier_Exp'], hi['Add_Gain'], s=12, c='#2e7d32',
               alpha=0.8, linewidths=0, label='High-frontier sample', zorder=3)
    row = sumC[sumC.Network == ds].iloc[0]
    ax.set_title(titles[ds])
    ax.set_xlabel(r'Frontier exposure $f_S(u)$')
    ax.set_ylabel(r'Addition gain $\Delta_{\mathrm{add}}(u\mid S)$')
    ax.text(0.04, 0.96,
            rf'$\rho_s={row.spearman_rho:.3f}$' + '\n' +
            rf'high/zero gain {row.hi_gain_mean:.2f}/{row.lo_gain_mean:.2f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=8)
    ax.grid(True, lw=0.3, alpha=0.5)
axes[0, 0].legend(frameon=False, loc='lower right')
figC.savefig(os.path.join(fig, 'fig_stage5C_frontier_vs_gain.pdf'))
figC.savefig(os.path.join(fig, 'fig_stage5C_frontier_vs_gain.png'), dpi=300)
plt.close(figC)

# --- Fig Stage5B: ablation HV ---
dfB = pd.read_csv(os.path.join(tab, 'stage5B_ablation_per_run.csv'))
vars_ord = ['Full', 'VarA_noCredit', 'VarB_noFrontier', 'VarC_noTrace']
labels = ['Full', 'A: no credit', 'B: no frontier', 'C: no trace']
colors = ['#1f4e79', '#5b9bd5', '#ed7d31', '#a5a5a5']
figB, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
for ax, ds in zip(axes.ravel(), nets):
    data = [dfB[(dfB.dataset == ds) & (dfB.variant == v)]['hv_fixed'].to_numpy()
            for v in vars_ord]
    bp = ax.boxplot(data, patch_artist=True, widths=0.62,
                    medianprops=dict(color='black', lw=0.9),
                    whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                    flierprops=dict(marker='o', ms=3, lw=0.4))
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_linewidth(0.6)
    ax.set_xticklabels(labels, rotation=12, ha='right')
    ax.set_title(titles[ds])
    ax.set_ylabel(r'Fixed-reference HV')
    ax.grid(True, axis='y', lw=0.3, alpha=0.5)
figB.savefig(os.path.join(fig, 'fig_stage5B_ablation_HV.pdf'))
figB.savefig(os.path.join(fig, 'fig_stage5B_ablation_HV.png'), dpi=300)
plt.close(figB)
print('Saved Stage 5 figures to', fig)
