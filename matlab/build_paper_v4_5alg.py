# -*- coding: utf-8 -*-
"""
Recompute strictly 5-algorithm metrics (MO-IGWO, MOPSO, MOGWO, NSGA-II, MOEA/D)
from v4_full/main/*/fronts/, generate statistical summaries + LaTeX tables,
and render publication-quality figures (Times New Roman, 12 pt).
"""
import os
import json
import math
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V4_DIR = os.path.join(ROOT, "matlab", "experiment_results", "v4_full")
OUT_DIR = os.path.join(V4_DIR, "summary_5alg")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

ALGS = ["MO_IGWO_v4", "MOPSO", "MOGWO", "NSGA2", "MOEAD"]
ALG_LABEL = {
    "MO_IGWO_v4": "MO-IGWO",
    "MOPSO": "MOPSO",
    "MOGWO": "MOGWO",
    "NSGA2": "NSGA-II",
    "MOEAD": "MOEA/D",
}
BASELINES = ["MOPSO", "MOGWO", "NSGA2", "MOEAD"]

DATASETS = [
    "Dolphins", "CS-Aarhus", "Oryctolagus",
    "WS200", "ER200", "BA200", "NetScience",
    "CElegans", "Plasmodium",
]
DS_DIR_NAME = {
    "Dolphins": "Dolphins",
    "CS-Aarhus": "CSAarhus",
    "Oryctolagus": "Oryctolagus",
    "WS200": "WS200",
    "ER200": "ER200",
    "BA200": "BA200",
    "NetScience": "NetScience",
    "CElegans": "CElegans",
    "Plasmodium": "Plasmodium",
}
DS_TEX = {
    "Dolphins": "Dolphins",
    "CS-Aarhus": "CS-Aarhus",
    "Oryctolagus": "Oryctolagus",
    "WS200": "WS200",
    "ER200": "ER200",
    "BA200": "BA200",
    "NetScience": "NetScience",
    "CElegans": r"\textit{C.\ elegans}",
    "Plasmodium": "Plasmodium",
}
DS_TITLE = {
    "CS-Aarhus": "CS-Aarhus",
    "Oryctolagus": "Oryctolagus",
    "CElegans": "C. elegans",
    "Plasmodium": "Plasmodium",
}
MULTIPLEXES = ["CS-Aarhus", "CElegans", "Oryctolagus", "Plasmodium"]

# Deterministic top-10 centrality shortlists (excluding competitor S_O) already verified in main.tex
CENT_TOP10 = {
    "CS-Aarhus": {
        "DC": [34, 26, 19, 21, 23, 31, 11, 13, 46, 25],
        "BC": [21, 23, 34, 13, 26, 46, 11, 19, 4, 25],
        "CC": [26, 34, 21, 13, 46, 19, 23, 31, 18, 11],
        "PageRank": [34, 26, 21, 23, 11, 13, 31, 19, 46, 25],
        "K-shell": [19, 24, 26, 28, 29, 30, 31, 32, 33, 34],
    },
    "CElegans": {
        "DC": [14, 168, 69, 169, 115, 175, 177, 67, 179, 162],
        "BC": [168, 14, 162, 169, 198, 175, 115, 3, 163, 111],
        "CC": [168, 169, 14, 175, 179, 111, 178, 1, 67, 198],
        "PageRank": [168, 14, 169, 69, 115, 175, 177, 162, 67, 179],
        "K-shell": [67, 179, 1, 2, 4, 14, 28, 45, 64, 68],
    },
    "Oryctolagus": {
        "DC": [16, 26, 3, 4, 7, 8, 9, 10, 13, 14],
        "BC": [16, 26, 1, 2, 3, 4, 5, 6, 7, 8],
        "CC": [42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
        "PageRank": [16, 26, 3, 4, 7, 8, 9, 10, 19, 20],
        "K-shell": [16, 26, 1, 2, 3, 4, 5, 6, 7, 8],
    },
    "Plasmodium": {
        "DC": [70, 17, 309, 59, 175, 200, 352, 68, 264, 333],
        "BC": [309, 70, 97, 127, 200, 269, 264, 208, 59, 90],
        "CC": [309, 127, 552, 70, 126, 264, 67, 73, 227, 208],
        "PageRank": [70, 309, 17, 200, 175, 352, 59, 414, 100, 264],
        "K-shell": [70, 73, 225, 658, 16, 17, 57, 58, 59, 67],
    },
}


def pareto_nd_2d(F: np.ndarray) -> np.ndarray:
    """Non-dominated points for 2D minimization."""
    if len(F) == 0:
        return F.reshape(0, 2)
    order = np.lexsort((F[:, 0], F[:, 1]))
    C = F[order]
    keep = np.zeros(len(C), dtype=bool)
    best1 = np.inf
    for i in range(len(C)):
        if C[i, 0] < best1 - 1e-12:
            keep[i] = True
            best1 = C[i, 0]
    return C[keep]


def calc_hv_2d(F: np.ndarray, ref=(1.05, 1.05)) -> float:
    if len(F) == 0:
        return 0.0
    mask = (F[:, 0] <= ref[0]) & (F[:, 1] <= ref[1])
    F = F[mask]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 1])]
    hv = 0.0
    prev_g2 = ref[1]
    for i in range(len(F) - 1, -1, -1):
        hv += max(0.0, ref[0] - F[i, 0]) * max(0.0, prev_g2 - F[i, 1])
        prev_g2 = F[i, 1]
    return float(hv)


def calc_igd_2d(F: np.ndarray, ref_front: np.ndarray) -> float:
    if len(F) == 0:
        return float("inf")
    diff = ref_front[:, None, :] - F[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    return float(np.mean(np.min(dists, axis=1)))


def calc_set_cov(A: np.ndarray, B: np.ndarray, tol=1e-9) -> float:
    if len(B) == 0:
        return float("nan")
    if len(A) == 0:
        return 0.0
    # fraction of B weakly dominated by at least one point in A
    dom = (A[:, None, 0] <= B[None, :, 0] + tol) & (A[:, None, 1] <= B[None, :, 1] + tol)
    return float(np.mean(np.any(dom, axis=0)))


def cliffs_delta(x, y):
    """P(x > y) - P(x < y)."""
    x = np.asarray(x)
    y = np.asarray(y)
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return float((gt - lt) / (len(x) * len(y)))


def holm_bonferroni(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = (m - rank) * pvals[i]
        running_max = max(running_max, val)
        adj[i] = min(1.0, running_max)
    return adj


def fmt_p(p):
    if p < 1e-2:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.2f}\mathrm{{e}}{{{exp}}}$"
    return f"${p:.3f}$"


def fmt_pm(mean, std, dec=4):
    return f"${mean:.{dec}f}\\pm {std:.{dec}f}$"


# ------------------------------------------------------------------
# 1. Recompute 5-algorithm main metrics from fronts/
# ------------------------------------------------------------------
# Also load original runtime / unique_evals / total_calls per dataset
rt_lookup = {}
orig_main_desc = pd.read_csv(os.path.join(V4_DIR, "summary", "main_descriptive.csv"))
for r in orig_main_desc.itertuples():
    rt_lookup[(r.dataset, r.algorithm)] = {
        "unique_evals_mean": r.unique_evals_mean,
        "unique_evals_std": r.unique_evals_std,
        "total_calls_mean": r.total_calls_mean,
        "runtime_s_mean": r.runtime_s_mean,
        "runtime_s_std": r.runtime_s_std,
    }

rows = []
for ds in DATASETS:
    ds_dir = DS_DIR_NAME[ds]
    fdir = os.path.join(V4_DIR, "main", ds_dir, "fronts")
    for run in range(1, 31):
        fronts = {}
        pooled_list = []
        for alg in ALGS:
            fp = os.path.join(fdir, f"r{run:02d}_{alg}.csv")
            df = pd.read_csv(fp)
            if len(df) == 0:
                g = np.zeros((0, 2))
            else:
                # minimization: (-f1, f2)
                g = np.column_stack([-df["f1"].to_numpy(float), df["f2"].to_numpy(float)])
            fronts[alg] = g
            if len(g) > 0:
                pooled_list.append(g)
        pooled = np.vstack(pooled_list)
        p_min = np.min(pooled, axis=0)
        p_max = np.max(pooled, axis=0)
        span = np.maximum(p_max - p_min, 1e-6)
        ref_front = pareto_nd_2d((pooled - p_min) / span)
        f_v4 = fronts["MO_IGWO_v4"]
        for alg in ALGS:
            fn = pareto_nd_2d((fronts[alg] - p_min) / span)
            hv = calc_hv_2d(fn, (1.05, 1.05))
            igd = calc_igd_2d(fn, ref_front)
            rows.append({
                "dataset": ds,
                "run": run,
                "algorithm": alg,
                "hv": hv,
                "igd": igd,
                "n_nd": len(fronts[alg]),
                "cov_alg_v4": calc_set_cov(fronts[alg], f_v4),
                "cov_v4_alg": calc_set_cov(f_v4, fronts[alg]),
            })

df_runs = pd.DataFrame(rows)
df_runs.to_csv(os.path.join(OUT_DIR, "main_5alg_per_run.csv"), index=False)

# Descriptive
desc_rows = []
for ds in DATASETS:
    ds_dir = DS_DIR_NAME[ds]
    for alg in ALGS:
        sub = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == alg)]
        rt = rt_lookup[(ds_dir, alg)]
        desc_rows.append({
            "dataset": ds,
            "algorithm": alg,
            "hv_mean": sub["hv"].mean(),
            "hv_std": sub["hv"].std(ddof=1),
            "igd_mean": sub["igd"].mean(),
            "igd_std": sub["igd"].std(ddof=1),
            "n_nd_mean": sub["n_nd"].mean(),
            "n_nd_std": sub["n_nd"].std(ddof=1),
            "cov_alg_v4_mean": sub["cov_alg_v4"].mean(),
            "cov_v4_alg_mean": sub["cov_v4_alg"].mean(),
            "unique_evals_mean": rt["unique_evals_mean"],
            "unique_evals_std": rt["unique_evals_std"],
            "runtime_s_mean": rt["runtime_s_mean"],
            "runtime_s_std": rt["runtime_s_std"],
        })
df_desc = pd.DataFrame(desc_rows)
df_desc.to_csv(os.path.join(OUT_DIR, "main_5alg_descriptive.csv"), index=False)

# Statistical tests (m = 36 per metric)
stat_rows = []
for ds in DATASETS:
    ref_hv = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == "MO_IGWO_v4")].sort_values("run")["hv"].to_numpy()
    ref_igd = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == "MO_IGWO_v4")].sort_values("run")["igd"].to_numpy()
    for alg in BASELINES:
        a_hv = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == alg)].sort_values("run")["hv"].to_numpy()
        a_igd = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == alg)].sort_values("run")["igd"].to_numpy()
        _, p_hv = stats.mannwhitneyu(ref_hv, a_hv, alternative="two-sided")
        _, p_igd = stats.mannwhitneyu(ref_igd, a_igd, alternative="two-sided")
        d_hv = cliffs_delta(ref_hv, a_hv)
        d_igd = cliffs_delta(a_igd, ref_igd)  # positive favors MO-IGWO (lower IGD)
        stat_rows.append({
            "dataset": ds, "algorithm": alg, "metric": "hv",
            "ref_mean": ref_hv.mean(), "alg_mean": a_hv.mean(),
            "gain": ref_hv.mean() - a_hv.mean(),
            "p_raw": float(p_hv), "delta": d_hv,
        })
        stat_rows.append({
            "dataset": ds, "algorithm": alg, "metric": "igd",
            "ref_mean": ref_igd.mean(), "alg_mean": a_igd.mean(),
            "gain": a_igd.mean() - ref_igd.mean(),
            "p_raw": float(p_igd), "delta": d_igd,
        })
df_stats = pd.DataFrame(stat_rows)
for m in ["hv", "igd"]:
    mask = df_stats["metric"] == m
    df_stats.loc[mask, "p_holm"] = holm_bonferroni(df_stats.loc[mask, "p_raw"].to_numpy())
df_stats.to_csv(os.path.join(OUT_DIR, "main_5alg_stats.csv"), index=False)

for m in ["hv", "igd"]:
    sub = df_stats[df_stats["metric"] == m]
    w_raw = int(((sub["p_raw"] < 0.05) & (sub["gain"] > 0)).sum())
    w_holm = int(((sub["p_holm"] < 0.05) & (sub["gain"] > 0)).sum())
    l_raw = int(((sub["p_raw"] < 0.05) & (sub["gain"] < 0)).sum())
    d_min = sub["delta"].min()
    print(f"[5-ALG MAIN] {m.upper():3s}: raw W/T/L = {w_raw}/{36-w_raw-l_raw}/{l_raw} | Holm = {w_holm}/{36-w_holm-l_raw}/{l_raw} | min delta = {d_min:.3f}")

# ------------------------------------------------------------------
# 2. Robustness (MO_IGWO_v4 vs NSGA2 only, m = 16 per metric)
# ------------------------------------------------------------------
rob_desc = pd.read_csv(os.path.join(V4_DIR, "summary", "robustness_descriptive.csv"))
rob_desc_2 = rob_desc[rob_desc["algorithm"].isin(["MO_IGWO_v4", "NSGA2"])].copy()
rob_stats = pd.read_csv(os.path.join(V4_DIR, "summary", "robustness_stats.csv"))
rob_stats_2 = rob_stats[rob_stats["algorithm"] == "NSGA2"].copy()
for m in ["hv", "igd"]:
    mask = rob_stats_2["metric"] == m
    rob_stats_2.loc[mask, "p_ranksum_holm16"] = holm_bonferroni(rob_stats_2.loc[mask, "p_ranksum"].to_numpy())
    rob_stats_2.loc[mask, "p_signed_holm16"] = holm_bonferroni(rob_stats_2.loc[mask, "p_signed"].to_numpy())
rob_stats_2.to_csv(os.path.join(OUT_DIR, "robustness_2alg_stats.csv"), index=False)
for m in ["hv", "igd"]:
    sub = rob_stats_2[rob_stats_2["metric"] == m]
    print(f"[2-ALG ROB]  {m.upper():3s}: raw RS W={(sub['p_ranksum']<0.05).sum()}/16 | Holm16 RS W={(sub['p_ranksum_holm16']<0.05).sum()}/16 | Holm16 SR W={(sub['p_signed_holm16']<0.05).sum()}/16")

# ------------------------------------------------------------------
# 3. Median-HV run & Top-10 frequent archive nodes for 4 multiplexes
# ------------------------------------------------------------------
median_runs = {}
node_lists_info = {}
for ds in MULTIPLEXES:
    sub = df_runs[(df_runs["dataset"] == ds) & (df_runs["algorithm"] == "MO_IGWO_v4")].sort_values("hv")
    med_row = sub.iloc[len(sub) // 2]
    med_run = int(med_row["run"])
    median_runs[ds] = med_run

    # Count node frequency across all 30 runs' MO-IGWO non-dominated archives
    ds_dir = DS_DIR_NAME[ds]
    fdir = os.path.join(V4_DIR, "main", ds_dir, "fronts")
    cnt = Counter()
    for run in range(1, 31):
        df = pd.read_csv(os.path.join(fdir, f"r{run:02d}_MO_IGWO_v4.csv"))
        for s in df["seeds"].dropna():
            for tok in str(s).split(";"):
                tok = tok.strip()
                if tok:
                    cnt[int(tok)] += 1
    top10 = [nid for nid, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
    node_lists_info[ds] = {"median_run": med_run, "top10": top10}
    print(f"[NODES] {ds:12s} median_run={med_run:02d} (HV={med_row['hv']:.4f}) top10={top10}")

with open(os.path.join(OUT_DIR, "median_runs_and_nodes.json"), "w", encoding="utf-8") as f:
    json.dump(node_lists_info, f, indent=2)

# ------------------------------------------------------------------
# 4. Generate publication-quality figures (Times New Roman, 12 pt)
# ------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.cal": "Times New Roman:italic",
    "mathtext.default": "it",
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "axes.linewidth": 0.9,
    "axes.unicode_minus": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Original paper Pareto scatter style (matching matlab/plot_paper_figures.py, no inset)
MO_SCATTER_STYLE = {
    "MOEAD":      dict(marker="H", s=66, facecolors="none", edgecolors="#882255", linewidths=1.60, alpha=0.95, zorder=2, label="MOEA/D"),
    "MOPSO":      dict(marker="s", s=70, facecolors="none", edgecolors="#0072B2", linewidths=1.65, alpha=0.95, zorder=3, label="MOPSO"),
    "MOGWO":      dict(marker="D", s=64, facecolors="none", edgecolors="#009E73", linewidths=1.65, alpha=0.95, zorder=3, label="MOGWO"),
    "NSGA2":      dict(marker="^", s=68, facecolors="none", edgecolors="#332288", linewidths=1.60, alpha=0.95, zorder=4, label="NSGA-II"),
    "MO_IGWO_v4": dict(marker="o", s=56, c="#D55E00", edgecolors="#3D1A00", linewidths=0.65, alpha=0.95, zorder=5, label="MO-IGWO"),
}
CENT_STYLE = {
    "Degree":      dict(color="#56B4E9", marker="^", s=92, label="DC"),
    "Betweenness": dict(color="#E69F00", marker="v", s=92, label="BC"),
    "Closeness":   dict(color="#CC79A7", marker="P", s=92, label="CC"),
    "PageRank":    dict(color="#000000", marker="*", s=110, label="PageRank"),
    "KShell":      dict(color="#999999", marker="X", s=92, label="K-shell"),
}

FIG_NAME_MAP = {
    "CS-Aarhus": "fig04_pareto_CSAarhus_mo",
    "CElegans": "fig04_pareto_CElegans_mo",
    "Oryctolagus": "fig04_pareto_Oryctolagus_mo",
    "Plasmodium": "fig04_pareto_Plasmodium_mo",
}


def _lowcost_band_hi(mo_g2: list[float], mo_g1: list[float]) -> float:
    """Match _lowcost_band_and_inset() in plot_paper_figures.py."""
    g2_max = float(max(mo_g2))
    g2_min = float(min(mo_g2))
    span = max(g2_max - g2_min, 1.0)
    g1_span = float(np.ptp(mo_g1)) if mo_g1 else 0.0
    if g2_max <= 15.0:
        band_hi = 6.0
    elif g2_max <= 115.0 and g1_span < 25.0:
        band_hi = 42.0
    elif g2_max <= 200.0:
        band_hi = min(120.0, max(g2_max * 1.15, 1.0))
    else:
        band_hi = float(min(160.0, max(g2_min + 0.22 * span, 80.0)))
    band_hi = max(band_hi, 1.0)
    if band_hi >= g2_max - 1e-9:
        band_hi = g2_min + 0.35 * span
    return band_hi


for ds in MULTIPLEXES:
    ds_dir = DS_DIR_NAME[ds]
    med_run = median_runs[ds]
    fdir = os.path.join(V4_DIR, "main", ds_dir, "fronts")

    mo_g1, mo_g2 = [], []
    mo_dfs = {}
    for alg in ["MOEAD", "MOPSO", "MOGWO", "NSGA2", "MO_IGWO_v4"]:
        df = pd.read_csv(os.path.join(fdir, f"r{med_run:02d}_{alg}.csv")).sort_values("f2")
        mo_dfs[alg] = df
        if len(df) > 0:
            mo_g2.extend(df["f2"].to_numpy(float).tolist())
            mo_g1.extend((-df["f1"].to_numpy(float)).tolist())

    cdf = pd.read_csv(os.path.join(V4_DIR, "main", ds_dir, "centrality_singletons.csv"))
    cent_rows = [r for r in cdf.itertuples() if r.method in CENT_STYLE]
    cent_g2 = [float(r.f2) for r in cent_rows]
    cent_g1 = [-float(r.f1) for r in cent_rows]

    # Axis limits matching plot_paper_figures.py (_mo_axis_limits + _extend_limits_for_centrality)
    g2_hi = max(mo_g2)
    xpad_mo = max(0.6, 0.08 * max(g2_hi, 1.0))
    mo_xl = (-2.0 if g2_hi > 15.0 else -0.5, g2_hi + xpad_mo)
    ypad_mo = 0.10 * max(float(np.ptp(mo_g1)), 1.0)
    yl_mo = (min(mo_g1) - ypad_mo, max(mo_g1) + ypad_mo)
    if cent_g2:
        xpad_c = max(0.6, 0.04 * max(max(cent_g2), 1.0))
        ypad_c = 0.08 * max(float(np.ptp(cent_g1 + list(yl_mo))), 1.0)
        mo_xl = (mo_xl[0], max(mo_xl[1], max(cent_g2) + xpad_c))
        yl_mo = (min(yl_mo[0], min(cent_g1) - ypad_c), max(yl_mo[1], max(cent_g1) + ypad_c))

    fig, ax = plt.subplots(figsize=(6.0, 5.15), facecolor="white")
    ax.set_facecolor("#FBFBFA")
    ax.grid(False)
    ax.set_axisbelow(True)

    # Low-cost shading
    shade_left = mo_xl[0]
    shade_right = min(_lowcost_band_hi(mo_g2, mo_g1), mo_xl[1])
    ax.axvspan(shade_left, shade_right, facecolor="#D55E00", alpha=0.08, zorder=0, label="Low-cost band")

    # Discrete scatter for all 5 MO optimizers (hollow baselines, filled MO-IGWO on top)
    for alg in ["MOPSO", "MOGWO", "NSGA2", "MOEAD", "MO_IGWO_v4"]:
        df = mo_dfs[alg]
        if len(df) == 0:
            continue
        ax.scatter(df["f2"].to_numpy(float), -df["f1"].to_numpy(float), **MO_SCATTER_STYLE[alg])

    # Centrality singletons (filled, white edge, on top)
    for method in ["Degree", "Betweenness", "Closeness", "PageRank", "KShell"]:
        sub = [r for r in cent_rows if r.method == method]
        if not sub:
            continue
        cst = CENT_STYLE[method]
        ax.scatter(
            [float(r.f2) for r in sub],
            [-float(r.f1) for r in sub],
            s=cst["s"],
            c=cst["color"],
            marker=cst["marker"],
            alpha=0.95,
            edgecolors="white",
            linewidths=0.7,
            zorder=7,
            label=cst["label"],
        )

    ax.set_xlim(mo_xl)
    ax.set_ylim(yl_mo)
    ax.set_box_aspect(0.78)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(1.1)
    ax.tick_params(direction="out", colors="#333333", labelsize=11)
    ax.set_xlabel(r"Deployment cost $g_2$", fontsize=12)
    ax.set_ylabel(r"Negated positive spread $g_1$", fontsize=12)

    leg = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=4,
        borderaxespad=0.0,
        columnspacing=1.2,
        handletextpad=0.5,
        frameon=True,
        fontsize=10.0,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        fancybox=False,
    )
    leg.get_frame().set_linewidth(0.8)

    out_base = os.path.join(FIG_DIR, FIG_NAME_MAP[ds])
    fig.savefig(out_base + ".pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_base + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved {out_base}.pdf/.png")

# Figure 5: Ablation study (4 panels)
abl_desc = pd.read_csv(os.path.join(V4_DIR, "summary", "ablation_descriptive.csv"))
abl_stats = pd.read_csv(os.path.join(V4_DIR, "summary", "ablation_stats.csv"))
VAR_ORDER = ["v4_full", "v4_noTrace", "v4_noHVGap", "v4_noCross", "v4_noInitPrior", "v4_noLongRange"]
VAR_LABEL = {
    "v4_full": "Full",
    "v4_noTrace": "w/o Trace",
    "v4_noHVGap": "w/o HV-gap",
    "v4_noCross": "w/o Recomb.",
    "v4_noInitPrior": "w/o Prior-init",
    "v4_noLongRange": "w/o Long-rng.",
}
VAR_COLORS = ["#C0392B", "#2E86C1", "#28B463", "#D68910", "#884EA0", "#7F8C8D"]

fig, axes = plt.subplots(2, 2, figsize=(6.14, 5.75), constrained_layout=True)
tags = ["(a)", "(b)", "(c)", "(d)"]
abl_ds_order = [("CSAarhus", "CS-Aarhus"), ("Oryctolagus", "Oryctolagus"),
                ("CElegans", r"$\mathit{C.\ elegans}$"), ("Plasmodium", "Plasmodium")]
for idx_a, (ax, tag, (dkey, dlab)) in enumerate(zip(axes.flat, tags, abl_ds_order)):
    sub = abl_desc[abl_desc["dataset"] == dkey].set_index("algorithm")
    means = [sub.loc[v, "hv_mean"] for v in VAR_ORDER]
    stds = [sub.loc[v, "hv_std"] for v in VAR_ORDER]
    xs = np.arange(len(VAR_ORDER))
    bars = ax.bar(xs, means, yerr=stds, capsize=3.0, width=0.64, color=VAR_COLORS, edgecolor="black", linewidth=0.6, error_kw=dict(lw=0.85))
    ax.axhline(means[0], color="#C0392B", linestyle="--", linewidth=0.9, alpha=0.65)
    # Mark significance (rank-sum Holm or raw)
    for i, v in enumerate(VAR_ORDER[1:], start=1):
        sr = abl_stats[(abl_stats["dataset"] == dkey) & (abl_stats["algorithm"] == v) & (abl_stats["metric"] == "hv")].iloc[0]
        if sr["p_ranksum_holm"] < 0.05:
            mark = "**"
        elif sr["p_signed_holm"] < 0.05 or sr["p_ranksum"] < 0.05:
            mark = "*"
        else:
            mark = ""
        if mark:
            ax.text(i, means[i] + stds[i] + 0.004, mark, ha="center", va="bottom", fontsize=11, fontweight="bold")
    lo = min(m - s for m, s in zip(means, stds))
    hi = max(m + s for m, s in zip(means, stds))
    pad = max(0.015, (hi - lo) * 0.28)
    ax.set_ylim(max(0.0, lo - pad * 0.6), hi + pad)
    ax.set_xticks(xs)
    ax.set_xticklabels([VAR_LABEL[v] for v in VAR_ORDER], rotation=32, ha="right", fontsize=10.0)
    ax.tick_params(axis="y", labelsize=10.0)
    if idx_a % 2 == 0:
        ax.set_ylabel("Normalized HV", fontsize=12)
    ax.set_title(f"{tag} {dlab}", loc="left", fontweight="bold", fontsize=12, pad=5)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.savefig(os.path.join(FIG_DIR, "fig05_ablation.pdf"), bbox_inches="tight", pad_inches=0.04)
fig.savefig(os.path.join(FIG_DIR, "fig05_ablation.png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
plt.close(fig)
print("[FIG] Saved fig05_ablation.pdf/.png")

# Figure 6: Sensitivity study (3 panels)
sens = pd.read_csv(os.path.join(V4_DIR, "summary", "sensitivity_descriptive.csv"))
LEVEL_ORDER = [
    ("default", "default", "Default"),
    ("Kcand", "K=8", r"$K_c=8$"),
    ("Kcand", "K=32", r"$K_c=32$"),
    ("popSize", "pop=20", r"$N_p=20$"),
    ("popSize", "pop=80", r"$N_p=80$"),
    ("archiveSize", "Na=50", r"$N_a=50$"),
    ("archiveSize", "Na=200", r"$N_a=200$"),
    ("pCrossRange", "pc=[0.5,0.2]", r"$p_c\,[0.5,0.2]$"),
    ("pCrossRange", "pc=[0.8,0.4]", r"$p_c\,[0.8,0.4]$"),
    ("wLeaders", "w=0.7/0.2/0.1", r"$w\,0.7/0.2/0.1$"),
    ("wLeaders", "w=unif", r"$w\,\mathrm{unif.}$"),
]
fig, axes = plt.subplots(3, 1, figsize=(6.14, 6.6), sharex=True, constrained_layout=True)
sens_ds = [("CSAarhus", "(a) CS-Aarhus"), ("CElegans", r"(b) $\mathit{C.\ elegans}$"), ("Plasmodium", "(c) Plasmodium")]
for idx_s, (ax, (dkey, dlab)) in enumerate(zip(axes, sens_ds)):
    sub = sens[sens["dataset"] == dkey]
    ys, es, labs = [], [], []
    for p, lv, lb in LEVEL_ORDER:
        r = sub[(sub["param"] == p) & (sub["level"] == lv)].iloc[0]
        ys.append(r["hv_mean"])
        es.append(r["hv_std"])
        labs.append(lb)
    xs = np.arange(len(ys))
    ax.axhspan(ys[0] - es[0], ys[0] + es[0], color="#FADBD8", alpha=0.45, zorder=0)
    ax.axhline(ys[0], color="#C0392B", linestyle="--", linewidth=1.0, zorder=1)
    colors = ["#C0392B"] + ["#1F618D"] * (len(ys) - 1)
    for i in range(len(ys)):
        ax.errorbar(xs[i], ys[i], yerr=es[i], fmt="o", color=colors[i], ms=5.5, capsize=3, lw=1.1, zorder=3)
    ax.set_xticks(xs)
    if idx_s == 2:
        ax.set_xticklabels(labs, rotation=32, ha="right", fontsize=10.0)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Normalized HV", fontsize=12)
    ax.set_title(dlab, loc="left", fontweight="bold", fontsize=12, pad=4)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.savefig(os.path.join(FIG_DIR, "fig06_sensitivity.pdf"), bbox_inches="tight", pad_inches=0.04)
fig.savefig(os.path.join(FIG_DIR, "fig06_sensitivity.png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
plt.close(fig)
print("[FIG] Saved fig06_sensitivity.pdf/.png")

# ------------------------------------------------------------------
# 5. Export LaTeX table snippets for main.tex
# ------------------------------------------------------------------
def gen_main_table():
    lines = []
    for idx, ds in enumerate(DATASETS):
        lines.append(rf"\multirow{{2}}{{*}}{{{DS_TEX[ds]}}}")
        for m, dec in [("hv", 4), ("igd", 4)]:
            cells = []
            for alg in ALGS:
                r = df_desc[(df_desc["dataset"] == ds) & (df_desc["algorithm"] == alg)].iloc[0]
                s = f"{r[m+'_mean']:.{dec}f}\\pm {r[m+'_std']:.{dec}f}"
                if alg == "MO_IGWO_v4":
                    cells.append(rf"$\mathbf{{{s}}}$")
                else:
                    sr = df_stats[(df_stats["dataset"] == ds) & (df_stats["algorithm"] == alg) & (df_stats["metric"] == m)].iloc[0]
                    mark = "+" if (sr["p_raw"] < 0.05 and sr["gain"] > 0) else ("-" if sr["p_raw"] < 0.05 else r"\approx")
                    cells.append(rf"${s}^{{{mark}}}$")
            lines.append(f" & {m.upper()} & " + " & ".join(cells) + r" \\")
        if idx < len(DATASETS) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines)

def gen_holm_table():
    lines = []
    for idx, ds in enumerate(DATASETS):
        lines.append(rf"\multirow{{2}}{{*}}{{{DS_TEX[ds]}}}")
        for m in ["hv", "igd"]:
            cells = []
            for alg in BASELINES:
                sr = df_stats[(df_stats["dataset"] == ds) & (df_stats["algorithm"] == alg) & (df_stats["metric"] == m)].iloc[0]
                sign = "+" if sr["delta"] >= 0 else ""
                cells.append(f"{fmt_p(sr['p_raw'])} / {fmt_p(sr['p_holm'])} / ${sign}{sr['delta']:.3f}$")
            lines.append(f" & {m.upper()} & " + " & ".join(cells) + r" \\")
        if idx < len(DATASETS) - 1:
            lines.append(r"\midrule")
    return "\n".join(lines)

def gen_runtime_table():
    lines = []
    for ds in DATASETS:
        cells = []
        for alg in ALGS:
            r = df_desc[(df_desc["dataset"] == ds) & (df_desc["algorithm"] == alg)].iloc[0]
            ue = int(round(r["unique_evals_mean"]))
            cells.append(rf"${r['runtime_s_mean']:.2f}\pm {r['runtime_s_std']:.2f}$ ({ue})")
        lines.append(f"{DS_TEX[ds]} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)

def gen_ind_table_rows(ds):
    lines = []
    for alg in ALGS:
        r = df_desc[(df_desc["dataset"] == ds) & (df_desc["algorithm"] == alg)].iloc[0]
        if alg == "MO_IGWO_v4":
            lines.append(
                rf"\textbf{{MO-IGWO}} & $\mathbf{{{r['hv_mean']:.4f}\pm {r['hv_std']:.4f}}}$ & "
                rf"$\mathbf{{{r['igd_mean']:.4f}\pm {r['igd_std']:.4f}}}$ & ${r['n_nd_mean']:.1f}$ & / \\"
            )
        else:
            lines.append(
                rf"{ALG_LABEL[alg]} & ${r['hv_mean']:.4f}\pm {r['hv_std']:.4f}$ & "
                rf"${r['igd_mean']:.4f}\pm {r['igd_std']:.4f}$ & ${r['n_nd_mean']:.1f}$ & "
                rf"${r['cov_alg_v4_mean']:.3f}/{r['cov_v4_alg_mean']:.3f}$ \\"
            )
    return "\n".join(lines)

def gen_nodes_table_rows(ds):
    top10 = node_lists_info[ds]["top10"]
    top_set = set(top10)
    cols = ["DC", "BC", "CC", "PageRank", "K-shell"]
    lines = []
    for i in range(10):
        prefix = rf"\multirow{{10}}{{*}}{{{DS_TEX[ds]}}} & " if i == 0 else " & "
        row = [str(top10[i])]
        for c in cols:
            nid = CENT_TOP10[ds][c][i]
            if nid == top10[i]:
                row.append(rf"\sameidx{{{nid}}}")
            elif nid in top_set:
                row.append(rf"\simidx{{{nid}}}")
            else:
                row.append(str(nid))
        lines.append(prefix + " & ".join(row) + r" \\")
    probs = [" -- "]
    ov_list = []
    for c in cols:
        pct = 100.0 * sum(1 for x in CENT_TOP10[ds][c] if x in top_set) / 10.0
        probs.append(f"{pct:.1f}\\%")
        ov_list.append(pct)
    lines.append(r"\midrule")
    lines.append("Probability & " + " & ".join(probs) + r" \\")
    return "\n".join(lines), ov_list

def gen_ablation_table():
    lines = []
    for idx, (dkey, dlab) in enumerate([("CSAarhus", "CS-Aarhus"), ("Oryctolagus", "Oryctolagus"),
                                        ("CElegans", r"\textit{C.\ elegans}"), ("Plasmodium", "Plasmodium")]):
        sub = abl_desc[abl_desc["dataset"] == dkey].set_index("algorithm")
        lines.append(rf"\multirow{{2}}{{*}}{{{dlab}}}")
        for m in ["hv", "igd"]:
            cells = []
            for v in VAR_ORDER:
                val = f"{sub.loc[v, m+'_mean']:.4f}\\pm {sub.loc[v, m+'_std']:.4f}"
                if v == "v4_full":
                    cells.append(rf"$\mathbf{{{val}}}$")
                else:
                    sr = abl_stats[(abl_stats["dataset"] == dkey) & (abl_stats["algorithm"] == v) & (abl_stats["metric"] == m)].iloc[0]
                    if sr["p_ranksum_holm"] < 0.05 and sr["gain_mean"] > 0:
                        mark = r"^{\ddagger}"
                    elif (sr["p_signed_holm"] < 0.05 or sr["p_ranksum"] < 0.05) and sr["gain_mean"] > 0:
                        mark = r"^{+}"
                    else:
                        mark = r"^{\approx}"
                    cells.append(rf"${val}{mark}$")
            lines.append(f" & {m.upper()} & " + " & ".join(cells) + r" \\")
        if idx < 3:
            lines.append(r"\midrule")
    return "\n".join(lines)

def gen_robustness_table():
    lines = []
    scen_map = [
        ("ko_0.5_async", r"$k_N = 0.5 k_P$, async"),
        ("ko_1.0_async", r"$k_N = 1.0 k_P$, async"),
        ("ko_2.0_async", r"$k_N = 2.0 k_P$, async"),
        ("ko_1.0_sync",  r"$k_N = 1.0 k_P$, sync"),
    ]
    for idx, (dkey, dlab) in enumerate([("CSAarhus", "CS-Aarhus"), ("Oryctolagus", "Oryctolagus"),
                                        ("CElegans", r"\textit{C.\ elegans}"), ("Plasmodium", "Plasmodium")]):
        for si, (skey, slab) in enumerate(scen_map):
            ds_sc = f"{dkey}_{skey}"
            rv = rob_desc_2[(rob_desc_2["ds_scenario"] == ds_sc) & (rob_desc_2["algorithm"] == "MO_IGWO_v4")].iloc[0]
            rn = rob_desc_2[(rob_desc_2["ds_scenario"] == ds_sc) & (rob_desc_2["algorithm"] == "NSGA2")].iloc[0]
            sh = rob_stats_2[(rob_stats_2["ds_scenario"] == ds_sc) & (rob_stats_2["metric"] == "hv")].iloc[0]
            si_r = rob_stats_2[(rob_stats_2["ds_scenario"] == ds_sc) & (rob_stats_2["metric"] == "igd")].iloc[0]
            prefix = rf"\multirow{{4}}{{*}}{{{dlab}}} & " if si == 0 else " & "
            lines.append(
                f"{prefix}{slab} & "
                rf"$\mathbf{{{rv['hv_mean']:.4f}\pm {rv['hv_std']:.4f}}}$ & ${rn['hv_mean']:.4f}\pm {rn['hv_std']:.4f}$ & "
                rf"{fmt_p(sh['p_ranksum_holm16'])} / $+{sh['cliffs_delta']:.2f}$ & "
                rf"$\mathbf{{{rv['igd_mean']:.4f}\pm {rv['igd_std']:.4f}}}$ & ${rn['igd_mean']:.4f}\pm {rn['igd_std']:.4f}$ & "
                rf"{fmt_p(si_r['p_ranksum_holm16'])} / $+{si_r['cliffs_delta']:.2f}$ \\"
            )
        if idx < 3:
            lines.append(r"\midrule")
    return "\n".join(lines)

snippets = {
    "main_table_rows.tex": gen_main_table(),
    "holm_table_rows.tex": gen_holm_table(),
    "runtime_table_rows.tex": gen_runtime_table(),
    "ablation_table_rows.tex": gen_ablation_table(),
    "robustness_table_rows.tex": gen_robustness_table(),
}
ov_rows = []
for ds in MULTIPLEXES:
    snippets[f"ind_{DS_DIR_NAME[ds]}.tex"] = gen_ind_table_rows(ds)
    nrows, ov = gen_nodes_table_rows(ds)
    snippets[f"nodes_{DS_DIR_NAME[ds]}.tex"] = nrows
    ov_rows.append(f"{DS_TEX[ds]} & " + " & ".join(f"{x:.1f}\\%" for x in ov) + r" \\")
snippets["overlap_rows.tex"] = "\n".join(ov_rows)

for fn, txt in snippets.items():
    with open(os.path.join(OUT_DIR, fn), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

print("[DONE] All 5-algorithm LaTeX snippets written to:", OUT_DIR)
