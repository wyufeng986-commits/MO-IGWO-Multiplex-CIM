from pathlib import Path
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import wilcoxon

rev = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
tab = os.path.join(rev, 'Tables')
res = os.path.join(rev, 'Results', 'anytime_budget')
nets = ['CKM_Peoria', 'Oryctolagus', 'CElegans', 'Plasmodium']
algs = ['MO_IGWO_v4']
budgets = [500, 1000, 2000, 4000]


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


rows = []
any_rows = []
missing = []
for ds in nets:
    for B in budgets:
        d = os.path.join(res, ds, f'B{B:04d}')
        for r in range(1, 31):
            for alg in algs:
                fp = os.path.join(d, f'r{r:02d}_{alg}.mat')
                if not os.path.isfile(fp):
                    missing.append(fp)
                    continue
                e = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)['experiment']
                rows.append(dict(
                    dataset=ds, budget=int(e.budget), run=int(e.run_id), algorithm=str(e.algorithm),
                    hv_fixed=float(e.HV_fixed), igd=float(e.IGD), igdp=float(e.IGDplus),
                    spacing=float(e.Spacing), n_nd=int(e.n_nd), unique_evals=int(e.unique_evals),
                    runtime_s=float(e.runtime_s), max_sigma_P=float(e.max_sigma_P),
                    min_g2=float(e.min_g2), g2_at_max_sigma_P=float(e.g2_at_max_sigma_P),
                    mean_g2=float(e.mean_g2),
                ))
                ev = np.atleast_1d(e.anyEvals).astype(float)
                hv = np.atleast_1d(e.anyHV_train).astype(float)
                for t, h in zip(ev, hv):
                    any_rows.append(dict(
                        dataset=ds, budget=int(e.budget), run=int(e.run_id),
                        algorithm=str(e.algorithm), evals=int(t), hv_train=float(h),
                    ))

print(f'loaded {len(rows)} files, missing {len(missing)}')
if missing:
    print('first missing:', missing[0])
df = pd.DataFrame(rows)
dfa = pd.DataFrame(any_rows)
if df.empty:
    raise SystemExit('no Stage 6 files yet')
df.to_csv(os.path.join(tab, 'stage6_budget_per_run.csv'), index=False)
dfa.to_csv(os.path.join(tab, 'stage6_anytime_per_run.csv'), index=False)
print('NaN HV', int(df.hv_fixed.isna().sum()), 'unique_evals mismatch',
      int((df.unique_evals != df.budget).sum()))

summ = df.groupby(['dataset', 'budget', 'algorithm']).agg(
    n=('hv_fixed', 'count'),
    hv_mean=('hv_fixed', 'mean'), hv_std=('hv_fixed', 'std'),
    igd_mean=('igd', 'mean'), igd_std=('igd', 'std'),
    spacing_mean=('spacing', 'mean'),
    n_nd_mean=('n_nd', 'mean'),
    runtime_mean=('runtime_s', 'mean'),
    max_sigma_P_mean=('max_sigma_P', 'mean'),
    min_g2_mean=('min_g2', 'mean'),
    mean_g2_mean=('mean_g2', 'mean'),
).reset_index()
summ.to_csv(os.path.join(tab, 'stage6_budget_summary.csv'), index=False)

# Anytime median / IQR at B=2000 and B=4000
if not dfa.empty:
    q = dfa.groupby(['dataset', 'budget', 'algorithm', 'evals'])['hv_train'].quantile([0.25, 0.50, 0.75]).unstack()
    q.columns = ['q25', 'median', 'q75']
    q.reset_index().to_csv(os.path.join(tab, 'stage6_anytime_quantiles.csv'), index=False)

print('\nHV mean by budget:')
print(summ.pivot_table(index=['dataset', 'budget'], columns='algorithm', values='hv_mean')[algs].round(5).to_string())
print('\nIGD mean by budget:')
print(summ.pivot_table(index=['dataset', 'budget'], columns='algorithm', values='igd_mean')[algs].round(5).to_string())
