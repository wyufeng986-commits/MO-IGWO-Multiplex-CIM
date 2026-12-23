from pathlib import Path
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import spearmanr, pearsonr, wilcoxon, mannwhitneyu, kruskal

rev = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
tab = os.path.join(rev, 'Tables')
res = os.path.join(rev, 'Results', 'trace_ablation')
nets = ['CKM_Peoria', 'Oryctolagus', 'CElegans', 'Plasmodium']
vars_ord = ['Full', 'VarA_noCredit', 'VarB_noFrontier', 'VarC_noTrace']


def boot_spearman_ci(x, y, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[i] = spearmanr(x[idx], y[idx]).statistic
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def holm(pvals):
    pvals = np.asarray(pvals, float)
    idx = np.argsort(pvals)
    m = len(pvals)
    out = np.empty(m)
    prev = 0.0
    for r, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - r) * pvals[i]))
        out[i] = prev
    return out


def cliffs_delta(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    gt = 0
    lt = 0
    for a in x:
        gt += np.sum(a > y)
        lt += np.sum(a < y)
    n = len(x) * len(y)
    return (gt - lt) / n if n else np.nan


def cost_bin(cost, qs):
    if cost <= qs[0]:
        return 'Q1_low'
    if cost <= qs[1]:
        return 'Q2'
    if cost <= qs[2]:
        return 'Q3_high'
    return 'Q4_top'


# --- Part A ---
csvA = os.path.join(tab, 'Attribution_Marginal_Correlation.csv')
dfA = pd.read_csv(csvA)
print(f'=== PART A: Attribution vs Marginal Gain ({len(dfA)} rows, NaN={dfA.isna().sum().sum()}) ===')
rowsA = []
for ds in nets:
    g = dfA[dfA.Network == ds]
    x = g['Attribution'].to_numpy()
    y = g['Marginal_Gain'].to_numpy()
    rho, pr = spearmanr(x, y)
    r_p, pp = pearsonr(x, y)
    lo, hi = boot_spearman_ci(x, y, n_boot=2000)
    ws = []
    for _, sg in g.groupby('SeedSet_ID'):
        if sg['Attribution'].nunique() > 1 and sg['Marginal_Gain'].nunique() > 1:
            ws.append(spearmanr(sg['Attribution'], sg['Marginal_Gain']).statistic)
    for src, sg in list(g.groupby('Source')) + [('all', g)]:
        rr, ppv = spearmanr(sg['Attribution'], sg['Marginal_Gain'])
        rpp, _ = pearsonr(sg['Attribution'], sg['Marginal_Gain'])
        rowsA.append(dict(
            Network=ds, Source=src, n_pairs=len(sg), n_sets=sg['SeedSet_ID'].nunique(),
            spearman_rho=float(rr), spearman_p=float(ppv),
            pearson_r=float(rpp),
            ci95_lo=(lo if src == 'all' else np.nan),
            ci95_hi=(hi if src == 'all' else np.nan),
            within_set_rho_mean=(float(np.mean(ws)) if src == 'all' and ws else np.nan),
            within_set_rho_std=(float(np.std(ws, ddof=1)) if src == 'all' and len(ws) > 1 else np.nan),
            mean_attr=float(sg['Attribution'].mean()),
            mean_marg=float(sg['Marginal_Gain'].mean()),
            mae=float((sg['Attribution'] - sg['Marginal_Gain']).abs().mean()),
            max_conserv_err=float(g['Conserv_Err'].max()),
            n_neg_marg=int((sg['Marginal_Gain'] < 0).sum()),
        ))
sumA = pd.DataFrame(rowsA)
sumA.to_csv(os.path.join(tab, 'stage5A_correlation_summary.csv'), index=False)
# Attach network-level Spearman/p to the per-observation table required by the task spec
rho_map = {r.Network: (r.spearman_rho, r.spearman_p)
           for _, r in sumA[sumA.Source == 'all'].iterrows()}
dfA2 = dfA.copy()
dfA2['Spearman_Correlation'] = dfA2['Network'].map(lambda n: rho_map[n][0])
dfA2['P_Value'] = dfA2['Network'].map(lambda n: rho_map[n][1])
dfA2.to_csv(csvA, index=False)
print(sumA[sumA.Source == 'all'][
    ['Network', 'n_pairs', 'spearman_rho', 'ci95_lo', 'ci95_hi', 'spearman_p',
     'pearson_r', 'within_set_rho_mean', 'mae', 'max_conserv_err']
].round(4).to_string(index=False))
print('\nBy source:')
print(sumA[sumA.Source != 'all'][['Network', 'Source', 'n_pairs', 'spearman_rho', 'spearman_p']].round(4).to_string(index=False))

# --- Part C1 ---
csvC = os.path.join(tab, 'Frontier_Exposure_Analysis.csv')
dfC = pd.read_csv(csvC)
print(f'\n=== PART C1: Frontier Exposure vs Add Gain ({len(dfC)} rows, NaN={dfC.isna().sum().sum()}) ===')
rowsC = []
rowsCost = []
for ds in nets:
    g = dfC[dfC.Network == ds]
    hi = g[g.Group == 'high_frontier']['Add_Gain'].to_numpy()
    lo = g[g.Group == 'zero_frontier']['Add_Gain'].to_numpy()
    p_mw = float(mannwhitneyu(hi, lo, alternative='two-sided').pvalue) if len(hi) and len(lo) else np.nan
    rho, pr = spearmanr(g['Frontier_Exp'], g['Add_Gain'])
    rho_cost, p_cost = spearmanr(g['Node_Cost'], g['Add_Gain'])
    rowsC.append(dict(
        Network=ds, n_hi=len(hi), n_lo=len(lo),
        hi_gain_mean=float(hi.mean()) if len(hi) else np.nan,
        lo_gain_mean=float(lo.mean()) if len(lo) else np.nan,
        ratio=(float(hi.mean() / max(1e-9, lo.mean())) if len(hi) and len(lo) else np.nan),
        mw_p=p_mw, spearman_rho=float(rho), spearman_p=float(pr),
        cost_spearman=float(rho_cost), cost_p=float(p_cost),
        hi_frontier_mean=float(g[g.Group == 'high_frontier']['Frontier_Exp'].mean()) if len(hi) else np.nan,
        hi_cost_mean=float(g[g.Group == 'high_frontier']['Node_Cost'].mean()) if len(hi) else np.nan,
        lo_cost_mean=float(g[g.Group == 'zero_frontier']['Node_Cost'].mean()) if len(lo) else np.nan,
    ))
    qs = g['Node_Cost'].quantile([0.25, 0.50, 0.75]).to_numpy()
    g = g.copy()
    g['cost_bin'] = g['Node_Cost'].apply(lambda c: cost_bin(c, qs))
    for b, gb in g.groupby('cost_bin'):
        rowsCost.append(dict(
            Network=ds, cost_bin=b, n=len(gb),
            mean_add_gain=float(gb['Add_Gain'].mean()),
            mean_frontier=float(gb['Frontier_Exp'].mean()),
            hi_share=float((gb.Group == 'high_frontier').mean()),
        ))
sumC = pd.DataFrame(rowsC)
sumC.to_csv(os.path.join(tab, 'stage5C_frontier_summary.csv'), index=False)
pd.DataFrame(rowsCost).to_csv(os.path.join(tab, 'stage5C_frontier_by_cost.csv'), index=False)
print(sumC.round(4).to_string(index=False))
print('\nCost-bin mean add-gain:')
print(pd.DataFrame(rowsCost).round(4).to_string(index=False))

# --- Part B + C2 ---
rowsB = []
for ds in nets:
    d = os.path.join(res, ds)
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.mat'):
            continue
        e = sio.loadmat(os.path.join(d, fn), squeeze_me=True, struct_as_record=False)['experiment']
        rowsB.append(dict(
            dataset=ds, variant=str(e.variant), run=int(e.run_id),
            hv_fixed=float(e.HV_fixed), igd=float(e.IGD), igdp=float(e.IGDplus),
            n_nd=int(e.n_nd), unique_evals=int(e.unique_evals),
            runtime_s=float(e.runtime_s),
            swap_attempts=int(e.swapAttempts), swap_accepted=int(e.swapAccepted),
            swap_rate=float(e.swapAcceptRate), swap_fr_mean=float(e.swapFrontierMean),
        ))
dfB = pd.DataFrame(rowsB)
dfB.to_csv(os.path.join(tab, 'stage5B_ablation_per_run.csv'), index=False)
print(f'\n=== PART B + C2: 2x2 Ablation ({len(dfB)}/480 rows) ===')
print(f'NaN HV={dfB.hv_fixed.isna().sum()} IGD={dfB.igd.isna().sum()} unique_evals min/max={dfB.unique_evals.min()}/{dfB.unique_evals.max()}')
print('HV_fixed mean:')
print(dfB.groupby(['dataset', 'variant'])['hv_fixed'].mean().unstack()[vars_ord].reindex(nets).round(5).to_string())
print('IGD mean:')
print(dfB.groupby(['dataset', 'variant'])['igd'].mean().unstack()[vars_ord].reindex(nets).round(5).to_string())
print('Swap accept rate:')
print(dfB.groupby(['dataset', 'variant'])['swap_rate'].mean().unstack()[vars_ord].reindex(nets).round(4).to_string())
print('Mean added-node frontier exposure:')
print(dfB.groupby(['dataset', 'variant'])['swap_fr_mean'].mean().unstack()[vars_ord].reindex(nets).round(4).to_string())

srows = []
for ds in nets:
    for metric, higher_better in [('hv_fixed', True), ('igd', False), ('swap_rate', True)]:
        x = dfB[(dfB.dataset == ds) & (dfB.variant == 'Full')].sort_values('run')[metric].to_numpy()
        for v in vars_ord[1:]:
            y = dfB[(dfB.dataset == ds) & (dfB.variant == v)].sort_values('run')[metric].to_numpy()
            if higher_better:
                diff = x - y
            else:
                diff = y - x
            p = 1.0 if np.all(np.abs(x - y) < 1e-12) else float(
                wilcoxon(x, y, alternative='two-sided', method='exact').pvalue)
            srows.append(dict(
                dataset=ds, metric=metric, variant=v,
                mean_full=float(x.mean()), mean_var=float(y.mean()),
                gain=float(diff.mean()),
                wins=int(np.sum((x > y) if higher_better else (x < y))),
                ties=int(np.sum(np.abs(x - y) < 1e-12)),
                losses=int(np.sum((x < y) if higher_better else (x > y))),
                cliffs_delta=float(cliffs_delta(x, y) if higher_better else cliffs_delta(y, x)),
                p_raw=p,
            ))
dfs = pd.DataFrame(srows)
for metric in ['hv_fixed', 'igd', 'swap_rate']:
    m = dfs.metric == metric
    dfs.loc[m, 'p_holm'] = holm(dfs.loc[m, 'p_raw'].to_numpy())
dfs.to_csv(os.path.join(tab, 'stage5B_ablation_stats.csv'), index=False)

print('\nPaired Wilcoxon Full vs variants (Holm within each metric, m=12):')
for metric in ['hv_fixed', 'igd', 'swap_rate']:
    print(f'  [{metric}]')
    sub = dfs[dfs.metric == metric]
    for _, r in sub.iterrows():
        flag = 'WIN' if (r.p_holm < 0.05 and r.gain > 0) else (
            'LOSS' if (r.p_holm < 0.05 and r.gain < 0) else 'n.s.')
        print(f'    {r.dataset:11s} {r.variant:16s} gain={r.gain:+.5f}  {int(r.wins):2d}/{int(r.wins+r.ties+r.losses):2d}  '
              f'p={r.p_raw:.4g} holm={r.p_holm:.4g}  {flag}')

# 2x2 main-effect style: Full vs each factor-off
print('\nSummary counts (Holm<0.05, Full better):')
for metric in ['hv_fixed', 'igd']:
    sub = dfs[dfs.metric == metric]
    w = ((sub.p_holm < 0.05) & (sub.gain > 0)).sum()
    l = ((sub.p_holm < 0.05) & (sub.gain < 0)).sum()
    print(f'  {metric}: win={w}/12 loss={l}/12 tie={12-w-l}/12')

# Kruskal across 4 variants per dataset as omnibus
print('\nKruskal-Wallis HV across 4 variants:')
for ds in nets:
    samples = [dfB[(dfB.dataset == ds) & (dfB.variant == v)]['hv_fixed'].to_numpy() for v in vars_ord]
    h, p = kruskal(*samples)
    print(f'  {ds}: H={h:.3f} p={p:.4g}')
