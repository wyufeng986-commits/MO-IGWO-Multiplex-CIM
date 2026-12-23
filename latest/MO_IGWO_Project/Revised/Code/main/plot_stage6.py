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
algs = ['MO_IGWO_v4']
labels = {
    'MO_IGWO_v4': 'MO-IGWO',
}
colors = {
    'MO_IGWO_v4': '#1f4e79',
}
w = 6.138

qpath = os.path.join(tab, 'stage6_anytime_quantiles.csv')
if os.path.isfile(qpath):
    q = pd.read_csv(qpath)
    for B, tag in [(2000, 'B2000'), (4000, 'B4000')]:
        figA, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
        for ax, ds in zip(axes.ravel(), nets):
            for alg in algs:
                g = q[(q.dataset == ds) & (q.budget == B) & (q.algorithm == alg)].sort_values('evals')
                if g.empty:
                    continue
                ax.plot(g['evals'], g['median'], color=colors[alg], lw=1.3, label=labels[alg])
                ax.fill_between(g['evals'], g['q25'], g['q75'], color=colors[alg], alpha=0.16, lw=0)
            ax.set_title(titles[ds])
            ax.set_xlabel('Unique objective evaluations')
            ax.set_ylabel('Train-time normalized HV')
            ax.grid(True, lw=0.3, alpha=0.5)
        axes[0, 0].legend(frameon=False, loc='lower right')
        figA.savefig(os.path.join(fig, f'fig_stage6_anytime_{tag}.pdf'))
        figA.savefig(os.path.join(fig, f'fig_stage6_anytime_{tag}.png'), dpi=300)
        plt.close(figA)

spath = os.path.join(tab, 'stage6_budget_summary.csv')
if os.path.isfile(spath):
    s = pd.read_csv(spath)
    figB, axes = plt.subplots(2, 2, figsize=(w, 5.4), constrained_layout=True)
    for ax, ds in zip(axes.ravel(), nets):
        for alg in algs:
            g = s[(s.dataset == ds) & (s.algorithm == alg)].sort_values('budget')
            if g.empty:
                continue
            ax.plot(g['budget'], g['hv_mean'], marker='o', ms=3.5, color=colors[alg],
                    lw=1.2, label=labels[alg])
        ax.set_title(titles[ds])
        ax.set_xlabel(r'Evaluation budget $B$')
        ax.set_ylabel('Test-time fixed-reference HV')
        ax.set_xticks([500, 1000, 2000, 4000])
        ax.grid(True, lw=0.3, alpha=0.5)
    axes[0, 0].legend(frameon=False, loc='lower right')
    figB.savefig(os.path.join(fig, 'fig_stage6_budget_HV.pdf'))
    figB.savefig(os.path.join(fig, 'fig_stage6_budget_HV.png'), dpi=300)
    plt.close(figB)
print('Stage 6 figures written to', fig)
