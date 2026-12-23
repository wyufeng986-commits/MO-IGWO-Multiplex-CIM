from pathlib import Path
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import wilcoxon

rev = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
root = os.path.join(rev, 'Results', 'negative_seed_robustness')
tab = os.path.join(rev, 'Tables')

def holm(pvals):
    pvals = np.asarray(pvals, float)
    idx = np.argsort(pvals); m = len(pvals); out = np.empty(m)
    prev = 0.0
    for r, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - r) * pvals[i]))
        out[i] = prev
    return out

rows = []
for ds in ['CKM_Peoria','Oryctolagus','CElegans','Plasmodium']:
    for st in ['N1_top_outdeg','N2_random','N3_betweenness']:
        d = os.path.join(root, ds, st)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('.mat'): continue
            e = sio.loadmat(os.path.join(d, fn), squeeze_me=True, struct_as_record=False)['experiment']
            sp = np.atleast_1d(e.sigma_P).astype(float)
            sn = np.atleast_1d(e.sigma_N).astype(float)
            rows.append(dict(
                dataset=ds, strategy=st, run=int(e.run_id), algorithm=str(e.algorithm),
                hv_fixed=float(e.HV_fixed), n_nd=int(e.n_nd), unique_evals=int(e.unique_evals),
                runtime_s=float(e.runtime_s), max_sigma_P=float(sp.max()),
                sigma_N_at_maxP=float(sn[np.argmax(sp)]),
            ))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(tab, 'stage4_neg_seed_600_per_run.csv'), index=False)
print(f'Loaded {len(df)}/240 rows, NaN={df.hv_fixed.isna().sum()}')

df = df[df.algorithm.isin(['MO_IGWO_v4', 'NSGA2'])]
algs = ['MO_IGWO_v4','NSGA2']
print('\n=== HV_fixed MEAN (10 paired runs) ===')
piv = df.groupby(['dataset','strategy','algorithm'])['hv_fixed'].mean().unstack()[algs]
print(piv.round(5).to_string())

# Paired Wilcoxon signed-rank test of MO_IGWO_v4 against continuous NSGA-II
srows = []
for ds in ['CKM_Peoria','Oryctolagus','CElegans','Plasmodium']:
    for st in ['N1_top_outdeg','N2_random','N3_betweenness']:
        x = df[(df.dataset==ds)&(df.strategy==st)&(df.algorithm=='MO_IGWO_v4')].sort_values('run')['hv_fixed'].to_numpy()
        for b in algs[1:]:
            y = df[(df.dataset==ds)&(df.strategy==st)&(df.algorithm==b)].sort_values('run')['hv_fixed'].to_numpy()
            diff = x - y
            p = 1.0 if np.all(np.abs(diff) < 1e-12) else float(wilcoxon(x, y, alternative='two-sided', method='exact').pvalue)
            w = int(np.sum(diff > 1e-12)); l = int(np.sum(diff < -1e-12))
            srows.append(dict(dataset=ds, strategy=st, baseline=b, wins=w, ties=10-w-l, losses=l,
                              gain=float(diff.mean()), p_raw=p,
                              group='continuous'))
dfs = pd.DataFrame(srows)
for grp in ['continuous']:
    m = dfs.group == grp
    dfs.loc[m, 'p_holm'] = holm(dfs.loc[m, 'p_raw'].to_numpy())
    sub = dfs[m]
    ws = ((sub.p_raw < 0.05) & (sub.gain > 0)).sum()
    ls = ((sub.p_raw < 0.05) & (sub.gain < 0)).sum()
    wh = ((sub.p_holm < 0.05) & (sub.gain > 0)).sum()
    print(f'  {grp:10s}: raw_win={ws}/{len(sub)}, raw_loss={ls}/{len(sub)}, holm_win={wh}/{len(sub)}')
dfs.to_csv(os.path.join(tab, 'stage4_neg_seed_stats.csv'), index=False)

print('\n=== DETAIL (MO-IGWO wins/10, raw p<0.05 marked *) ===')
for ds in ['CKM_Peoria','Oryctolagus','CElegans','Plasmodium']:
    for st in ['N1_top_outdeg','N2_random','N3_betweenness']:
        parts = []
        for b in algs[1:]:
            r = dfs[(dfs.dataset==ds)&(dfs.strategy==st)&(dfs.baseline==b)].iloc[0]
            mk = '*' if (r.p_raw < 0.05 and r.gain > 0) else ('!' if r.p_raw < 0.05 else '=')
            parts.append(f'{b}:{r.wins:2d}/10({mk},p={r.p_raw:.3f})')
        print(f'  {ds:11s} {st:14s} | ' + ' | '.join(parts))
