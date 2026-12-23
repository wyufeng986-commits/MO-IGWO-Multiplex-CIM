from pathlib import Path
import os
import numpy as np
import pandas as pd

proj = Path(__file__).resolve().parents[4]
orig_res = os.path.join(proj, 'matlab', 'experiment_results')
rev = os.path.join(proj, 'MO_IGWO_Project', 'Revised')
mb_dir = os.path.join(rev, 'Results', 'main_benchmark')
ref_dir = os.path.join(rev, 'Results', 'reference_fronts')
tab_dir = os.path.join(rev, 'Tables')

ref_sum = pd.read_csv(os.path.join(tab_dir, 'stage1_reference_fronts_summary.csv'))
algs8 = ['MO_IGWO_v4','NSGA2','MOPSO','MOGWO','MOEAD']
ds_list = ['Dolphins','CSAarhus','CKM_Peoria','Oryctolagus','CElegans','Plasmodium']
bio3 = {'Oryctolagus','CElegans','Plasmodium'}

def best_spread_under(sp, g2, C):
    m = g2 <= C + 1e-9
    return float(sp[m].max()) if np.any(m) else 0.0

rows = []
for ds in ds_list:
    ri = ref_sum[ref_sum.dataset == ds].iloc[0]
    cmin, cmax = int(ri.C_min), int(ri.C_max)
    rdf = pd.read_csv(os.path.join(ref_dir, f'{ds}_ref.csv'))
    ref_sp = rdf['sigma_P'].to_numpy(float); ref_g2 = rdf['g2'].to_numpy(float)
    # 5 uniform quantile caps of [C_min, C_max] (20%, 40%, 60%, 80%, 100%)
    caps = sorted(set([int(round(cmin + q*(cmax - cmin))) for q in [0.2, 0.4, 0.6, 0.8, 1.0]]))

    for C in caps:
        s_ref = best_spread_under(ref_sp, ref_g2, C)
        for alg in algs8:
            vals = []
            for r in range(1, 31):
                if ds in bio3:
                    fp = os.path.join(mb_dir, ds, 'fronts', f'r{r:02d}_{alg}.csv')
                    df = pd.read_csv(fp)
                    sp = df['sigma_P'].to_numpy(float); g2 = df['g2'].to_numpy(float)
                else:
                    orig_alg = alg
                    fdir = os.path.join(orig_res, 'v4_rev2', 'CKM_Peoria', 'fronts') if ds == 'CKM_Peoria' else os.path.join(orig_res, 'v4_full', 'main', ds, 'fronts')
                    fp = os.path.join(fdir, f'r{r:02d}_{orig_alg}.csv')
                    df = pd.read_csv(fp)
                    sp = df['f1'].to_numpy(float); g2 = df['f2'].to_numpy(float)
                vals.append(best_spread_under(sp, g2, C))
            vals = np.array(vals)
            mean_s = float(vals.mean()); std_s = float(vals.std(ddof=1))
            ci95 = 1.96 * std_s / np.sqrt(len(vals))
            reg = (s_ref - mean_s) / max(s_ref, 1e-9) if s_ref > 0 else 0.0
            rows.append(dict(
                dataset=ds, C_cap=C, C_frac=round((C-cmin)/max(1,cmax-cmin), 2),
                algorithm=alg, sigma_ref=round(s_ref, 3),
                sigma_mean=round(mean_s, 3), sigma_std=round(std_s, 3),
                ci95=round(ci95, 3), rel_regret=round(reg, 4)
            ))

out = pd.DataFrame(rows)
out_csv = os.path.join(tab_dir, 'stage4_cost_constrained_spread.csv')
out.to_csv(out_csv, index=False)
print(f'Saved {out_csv} ({len(out)} rows)')

# Print compact C=40% and C=80% preview on the 4 directed empirical multiplexes
print('\n=== COST-CONSTRAINED SPREAD sigma*(C) [mean (regret)] AT C=40% & C=80% ===')
for ds in ['CKM_Peoria','Oryctolagus','CElegans','Plasmodium']:
    sub = out[out.dataset == ds]
    for cf in [0.4, 0.8]:
        g = sub[np.isclose(sub.C_frac, cf, atol=0.05)]
        if g.empty: continue
        C_val = int(g.C_cap.iloc[0]); sr = g.sigma_ref.iloc[0]
        parts = []
        for a in ['MO_IGWO_v4','NSGA2','MOPSO','MOGWO','MOEAD']:
            r = g[g.algorithm==a].iloc[0]
            parts.append(f'{a.replace("_v4",""):8s}:{r.sigma_mean:6.2f}({r.rel_regret*100:+4.1f}%)')
        print(f'  {ds:11s} C={C_val:3d} ({int(cf*100)}%, ref={sr:6.2f}) | ' + ' | '.join(parts))
