from pathlib import Path
import os, pandas as pd

rev = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
ref_dir = os.path.join(rev, 'Results', 'reference_fronts')
inv = pd.read_csv(os.path.join(rev, 'Tables', 'stage0_dataset_inventory.csv'))

# Update C_min/C_max for the 3 self-loop-stripped biological networks
bounds_override = {
    'Oryctolagus': (0, 12),
    'CElegans': (64, 572),
    'Plasmodium': (0, 415),
}

rows = []
for _, r in inv.iterrows():
    ds = r.dataset
    fp = os.path.join(ref_dir, f'{ds}_ref.csv')
    if not os.path.exists(fp):
        print(f'  [PENDING] {ds}')
        continue
    df = pd.read_csv(fp)
    cmin, cmax = bounds_override.get(ds, (int(r.C_min), int(r.C_max)))
    rtype = 'exact_true_pareto_front' if ds in ('Dolphins','CSAarhus') else 'independent_empirical_reference_front'
    # compute fixed HV
    F = df[['f1_norm','f2_norm']].to_numpy(float)
    F = F[F[:,1].argsort()]
    hv = 0.0; prev2 = 1.05
    for i in range(len(F)-1, -1, -1):
        hv += max(0.0, 1.05 - F[i,0]) * max(0.0, prev2 - F[i,1])
        prev2 = F[i,1]
    rows.append(dict(dataset=ds, ref_type=rtype, N=int(r.N), kP=int(r.k), C_min=cmin, C_max=cmax,
                     ref_size=len(df), hv_fixed=round(hv, 6), max_sigma_P=round(float(df['sigma_P'].max()), 3)))
    print(f'  [DONE]    {ds:11s}: type={rtype:37s} size={len(df):3d} HV_fixed={hv:.6f} max_sigma_P={df["sigma_P"].max():.3f}')

if rows:
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(rev, 'Tables', 'stage1_reference_fronts_summary.csv'), index=False)
    print(f'\nSaved stage1_reference_fronts_summary.csv ({len(rows)}/10 complete)')
