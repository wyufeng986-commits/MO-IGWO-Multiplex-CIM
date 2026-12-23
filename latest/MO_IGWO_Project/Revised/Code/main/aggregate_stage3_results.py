from pathlib import Path
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import wilcoxon

proj = Path(__file__).resolve().parents[4]
orig_res = os.path.join(proj, 'matlab', 'experiment_results')
rev = os.path.join(proj, 'MO_IGWO_Project', 'Revised')
mb_dir = os.path.join(rev, 'Results', 'main_benchmark')
tab_dir = os.path.join(rev, 'Tables')

def holm(pvals):
    pvals = np.asarray(pvals, float)
    idx = np.argsort(pvals); m = len(pvals); out = np.empty(m)
    prev = 0.0
    for r, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - r) * pvals[i]))
        out[i] = prev
    return out

def cliffs_delta(x, y):
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

# 1. Load all 1,170 new .mat records
rows = []
for ds in sorted(os.listdir(mb_dir)):
    rdir = os.path.join(mb_dir, ds, 'records')
    if not os.path.isdir(rdir): continue
    for fn in sorted(os.listdir(rdir)):
        if not fn.endswith('.mat'): continue
        d = sio.loadmat(os.path.join(rdir, fn), squeeze_me=True, struct_as_record=False)
        e = d['experiment']
        sp = np.atleast_1d(e.sigma_P).astype(float)
        g2 = np.atleast_1d(e.g2).astype(float)
        rows.append(dict(
            dataset=str(e.network), run=int(e.run_id), algorithm=str(e.algorithm),
            source='stage3_new',
            unique_evals=int(e.unique_evaluations), cache_hits=int(e.cache_hits),
            total_calls=int(e.total_calls), dup_rate=float(e.duplicate_rate),
            feas_rate=float(e.feasible_rate), runtime_s=float(e.runtime_s),
            n_nd=int(e.n_nd), hv_fixed=float(e.HV), igd_ind=float(e.IGD),
            igdp_ind=float(e.IGDplus), gd_ind=float(e.GD), spacing=float(e.Spacing),
            max_sigma_P=float(sp.max()), min_g2=float(g2.min()), max_g2=float(g2.max()),
        ))
df_new = pd.DataFrame(rows)
print(f'Loaded {len(df_new)} new Stage 3 .mat records')

# 2. Load reused CRN-paired runs on 7 loop-free datasets (already rescored on Stage 1 fixed HV & independent ref fronts)
df_rs = pd.read_csv(os.path.join(tab_dir, 'stage1_rescore_7loopfree_per_run.csv'))
# Attach runtime_s, unique_evals, total_calls from original CSVs
orig_meta = []
all9_df = pd.read_csv(os.path.join(orig_res, 'v4_full', 'main', 'main_all_datasets.csv'))
for _, r in all9_df.iterrows():
    if r.dataset in ('Dolphins','CSAarhus','WS200','ER200','BA200','NetScience'):
        orig_meta.append(dict(dataset=r.dataset, run=int(r.run), algorithm=r.algorithm,
                              unique_evals=int(r.unique_evals), total_calls=int(r.total_calls),
                              runtime_s=float(r.runtime_s)))
ckm_df = pd.read_csv(os.path.join(orig_res, 'v4_rev2', 'CKM_Peoria', 'all_runs.csv'))
for _, r in ckm_df.iterrows():
    orig_meta.append(dict(dataset='CKM_Peoria', run=int(r.run), algorithm=r.algorithm,
                          unique_evals=int(r.unique_evals), total_calls=int(r.total_calls),
                          runtime_s=float(r.runtime_s)))
df_meta = pd.DataFrame(orig_meta)
df_rs = df_rs.merge(df_meta, on=['dataset','run','algorithm'], how='left')
df_rs['cache_hits'] = df_rs['total_calls'] - df_rs['unique_evals']
df_rs['dup_rate'] = df_rs['cache_hits'] / df_rs['total_calls'].clip(lower=1)
df_rs['feas_rate'] = 1.0
df_rs['source'] = 'stage1_rescored_paired'
# Combine, keeping the five algorithms in the manuscript comparison
algs8 = ['MO_IGWO_v4','NSGA2','MOPSO','MOGWO','MOEAD']
df_all = pd.concat([df_new, df_rs[df_rs.algorithm.isin(algs8)]], ignore_index=True)
# Drop any duplicate (dataset, run, algorithm), preferring stage3_new
df_all = df_all.sort_values('source').drop_duplicates(['dataset','run','algorithm'], keep='last')
df_all = df_all.sort_values(['dataset','algorithm','run']).reset_index(drop=True)

# Integrity assertions
print(f'Combined table: {len(df_all)} rows (expected 1500)')
print(f'  NaN in HV/IGD: {df_all[["hv_fixed","igd_ind"]].isna().sum().to_dict()}')
print(f'  Max unique_evals: {df_all["unique_evals"].max()} (budget=2000)')
assert len(df_all) == 1500, f'Expected 1500 rows, got {len(df_all)}'
assert df_all[['hv_fixed','igd_ind']].isna().sum().sum() == 0

df_all.to_csv(os.path.join(tab_dir, 'stage3_main_2400_per_run.csv'), index=False)

# Also save summary table
sum_rows = []
ds_order = ['Dolphins','CSAarhus','CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium']
for ds in ds_order:
    for alg in algs8:
        g = df_all[(df_all.dataset==ds)&(df_all.algorithm==alg)]
        sum_rows.append(dict(
            dataset=ds, algorithm=alg, n=len(g), source=g['source'].iloc[0],
            hv_mean=g.hv_fixed.mean(), hv_std=g.hv_fixed.std(ddof=1),
            igd_mean=g.igd_ind.mean(), igd_std=g.igd_ind.std(ddof=1),
            igdp_mean=g.igdp_ind.mean(), gd_mean=g.gd_ind.mean(),
            spacing_mean=g.spacing.mean(), n_nd_mean=g.n_nd.mean(),
            ue_mean=g.unique_evals.mean(), dup_mean=g.dup_rate.mean(),
            rt_mean=g.runtime_s.mean(), max_sp_mean=g.max_sigma_P.mean(),
        ))
df_sum = pd.DataFrame(sum_rows)
df_sum.to_csv(os.path.join(tab_dir, 'stage3_main_summary_8alg.csv'), index=False)

# 3. Exact paired Wilcoxon signed-rank tests against the four continuous baselines
stat_rows = []
for metric, higher_better in [('hv_fixed', True), ('igd_ind', False)]:
    for ds in ds_order:
        x = df_all[(df_all.dataset==ds)&(df_all.algorithm=='MO_IGWO_v4')].sort_values('run')[metric].to_numpy()
        for b in algs8[1:]:
            y = df_all[(df_all.dataset==ds)&(df_all.algorithm==b)].sort_values('run')[metric].to_numpy()
            diff = x - y
            if np.all(np.abs(diff) < 1e-12):
                p = 1.0
            else:
                p = float(wilcoxon(x, y, alternative='two-sided', method='exact').pvalue)
            cd = cliffs_delta(x, y) if higher_better else cliffs_delta(y, x)
            wins = int(np.sum(x > y + 1e-12)) if higher_better else int(np.sum(x < y - 1e-12))
            losses = int(np.sum(y > x + 1e-12)) if higher_better else int(np.sum(y < x - 1e-12))
            ties = 30 - wins - losses
            mdiff = float(np.mean(x - y)) if higher_better else float(np.mean(y - x))
            stat_rows.append(dict(
                metric=metric, group='continuous',
                dataset=ds, baseline=b, wins=wins, ties=ties, losses=losses,
                mean_gain_moigwo=mdiff, p_raw=p, cliffs_delta=cd
            ))
df_st = pd.DataFrame(stat_rows)
for metric in ['hv_fixed','igd_ind']:
    m_all = df_st.metric == metric
    df_st.loc[m_all, 'p_holm_grp'] = holm(df_st.loc[m_all, 'p_raw'].to_numpy())
df_st.to_csv(os.path.join(tab_dir, 'stage3_stats_paired_70.csv'), index=False)

# Print compact readable tables
print('\n=== 10-DATASET FIXED-BOUNDARY HV (30-run mean) ===')
piv_hv = df_sum.pivot(index='dataset', columns='algorithm', values='hv_mean').loc[ds_order, algs8]
print(piv_hv.round(5).to_string())

print('\n=== 10-DATASET INDEPENDENT REF-FRONT IGD (30-run mean) ===')
piv_igd = df_sum.pivot(index='dataset', columns='algorithm', values='igd_mean').loc[ds_order, algs8]
print(piv_igd.round(5).to_string())

print('\n=== PAIRED WILCOXON SIGNED-RANK SUMMARY (p_holm_grp < 0.05) ===')
for grp in ['continuous']:
    for metric in ['hv_fixed','igd_ind']:
        sub = df_st[(df_st.group==grp)&(df_st.metric==metric)]
        w_sig = int(np.sum((sub.p_holm_grp < 0.05) & (sub.mean_gain_moigwo > 0)))
        l_sig = int(np.sum((sub.p_holm_grp < 0.05) & (sub.mean_gain_moigwo < 0)))
        eq = len(sub) - w_sig - l_sig
        print(f'  {grp:10s} | {metric:8s}: MO-IGWO wins={w_sig}/{len(sub)}, ties={eq}, losses={l_sig}')
