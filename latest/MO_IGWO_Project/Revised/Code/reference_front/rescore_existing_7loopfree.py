from pathlib import Path
import os
import numpy as np
import pandas as pd

proj = Path(__file__).resolve().parents[4]
res_orig = os.path.join(proj, 'matlab', 'experiment_results')
rev = os.path.join(proj, 'MO_IGWO_Project', 'Revised')
ref_dir = os.path.join(rev, 'Results', 'reference_fronts')

def pareto_nd_2d(C):
    if len(C) == 0: return C
    ord_ = np.lexsort((C[:,0], C[:,1]))
    Cs = C[ord_]
    keep = []; best = np.inf
    for row in Cs:
        if row[0] < best - 1e-12:
            keep.append(row); best = row[0]
    return np.array(keep)

def norm_obj(F_min, N, C_min, C_max):
    if len(F_min) == 0: return F_min
    f1 = np.clip(1.0 + F_min[:,0] / N, 0.0, 1.0)
    f2 = np.clip((F_min[:,1] - C_min) / (C_max - C_min), 0.0, 1.0) if C_max > C_min else np.zeros(len(F_min))
    return np.column_stack([f1, f2])

def calc_hv(Fn, ref=(1.05, 1.05)):
    if len(Fn) == 0: return 0.0
    F = pareto_nd_2d(Fn)
    F = F[(F[:,0] <= ref[0]) & (F[:,1] <= ref[1])]
    if len(F) == 0: return 0.0
    hv = 0.0; prev2 = ref[1]
    for i in range(len(F)-1, -1, -1):
        hv += max(0.0, ref[0] - F[i,0]) * max(0.0, prev2 - F[i,1])
        prev2 = F[i,1]
    return float(hv)

def calc_igd(Fn, Rn):
    if len(Fn) == 0 or len(Rn) == 0: return np.inf
    d = np.sqrt(np.sum((Rn[:, None, :] - Fn[None, :, :])**2, axis=2))
    return float(d.min(axis=1).mean())

def calc_igdp(Fn, Rn):
    if len(Fn) == 0 or len(Rn) == 0: return np.inf
    dp = np.maximum(Fn[None, :, :] - Rn[:, None, :], 0.0)
    return float(np.sqrt(np.sum(dp**2, axis=2)).min(axis=1).mean())

def calc_gd(Fn, Rn):
    if len(Fn) == 0 or len(Rn) == 0: return np.inf
    d = np.sqrt(np.sum((Fn[:, None, :] - Rn[None, :, :])**2, axis=2))
    return float(d.min(axis=1).mean())

def calc_spacing(Fn):
    if len(Fn) < 2: return 0.0
    d = np.sum(np.abs(Fn[:, None, :] - Fn[None, :, :]), axis=2)
    np.fill_diagonal(d, np.inf)
    mn = d.min(axis=1)
    return float(np.sqrt(np.mean((mn - mn.mean())**2)))

def main():
    ref_sum = pd.read_csv(os.path.join(rev, 'Tables', 'stage1_reference_fronts_summary.csv'))
    loopfree = ['Dolphins','CSAarhus','CKM_Peoria','WS200','ER200','BA200','NetScience']
    rows = []
    for ds in loopfree:
        rinfo = ref_sum[ref_sum.dataset == ds].iloc[0]
        N, C_min, C_max = int(rinfo.N), int(rinfo.C_min), int(rinfo.C_max)
        rdf = pd.read_csv(os.path.join(ref_dir, f'{ds}_ref.csv'))
        Rn = rdf[['f1_norm','f2_norm']].to_numpy(float)
        fdir = os.path.join(res_orig, 'v4_rev2', 'CKM_Peoria', 'fronts') if ds == 'CKM_Peoria' else os.path.join(res_orig, 'v4_full', 'main', ds, 'fronts')
        algs = ['MO_IGWO_v4','MOPSO','MOGWO','NSGA2','MOEAD'] if ds == 'CKM_Peoria' else ['MO_IGWO_v4','RandomSwap','NSGA2','MOPSO','MOGWO','MOEAD']
        for r in range(1, 31):
            for alg in algs:
                fp = os.path.join(fdir, f'r{r:02d}_{alg}.csv')
                if not os.path.exists(fp): continue
                df = pd.read_csv(fp)
                F_min = np.column_stack([-df['f1'].to_numpy(float), df['f2'].to_numpy(float)])
                F_min = pareto_nd_2d(F_min)
                Fn = norm_obj(F_min, N, C_min, C_max)
                rows.append(dict(
                    dataset=ds, run=r, algorithm=alg, n_nd=len(F_min),
                    hv_fixed=calc_hv(Fn), igd_ind=calc_igd(Fn, Rn), igdp_ind=calc_igdp(Fn, Rn),
                    gd_ind=calc_gd(Fn, Rn), spacing=calc_spacing(Fn),
                    max_sigma_P=float(-F_min[:,0].min()), min_g2=float(F_min[:,1].min()), max_g2=float(F_min[:,1].max())
                ))
    out = pd.DataFrame(rows)
    out_csv = os.path.join(rev, 'Tables', 'stage1_rescore_7loopfree_per_run.csv')
    out.to_csv(out_csv, index=False)
    print(f'Saved {out_csv} ({len(out)} rows)')
    piv = out.groupby(['dataset','algorithm'])['hv_fixed'].mean().unstack()
    cols = [c for c in ['MO_IGWO_v4','RandomSwap','NSGA2','MOPSO','MOGWO','MOEAD'] if c in piv.columns]
    print('\n=== FIXED-BOUNDARY HV (7 loop-free datasets, 30-run mean) ===')
    print(piv[cols].round(5).to_string())
    piv_igd = out.groupby(['dataset','algorithm'])['igd_ind'].mean().unstack()
    print('\n=== INDEPENDENT REF-FRONT IGD (7 loop-free datasets, 30-run mean) ===')
    print(piv_igd[cols].round(5).to_string())

if __name__ == '__main__':
    main()
