import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V4 = os.path.join(ROOT, "matlab", "experiment_results", "v4_full")
REV2 = os.path.join(ROOT, "matlab", "experiment_results", "v4_rev2")
CKM = os.path.join(REV2, "CKM_Peoria")
FIG_DIR = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.bfit": "Times New Roman:bold:italic",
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

def holm(ps):
    ps = np.asarray(ps, float)
    idx = np.argsort(ps); m = len(ps); out = np.zeros(m); mx = 0.0
    for r, i in enumerate(idx):
        mx = max(mx, min(1.0, ps[i] * (m - r))); out[i] = mx
    return out

def cliffs_delta(x, y):
    # positive means x > y
    x = np.asarray(x, float); y = np.asarray(y, float)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

def fmt_p(p):
    if p < 0.01:
        s = f"{p:.2e}"
        a, b = s.split("e")
        return f"${a}\\mathrm{{e}}{{{int(b)}}}$"
    return f"${p:.3f}$"

DIR4 = [("CKM_Peoria", "CKM-Peoria"), ("Oryctolagus", "Oryctolagus"),
        ("CElegans", r"\textit{C.\ elegans}"), ("Plasmodium", "Plasmodium")]
DIR4_FIG = [("CKM_Peoria", "CKM-Peoria"), ("Oryctolagus", "Oryctolagus"),
            ("CElegans", r"$\mathbfit{C.\ elegans}$"), ("Plasmodium", "Plasmodium")]

# =========================================================================
# 1. CKM-Peoria row for Main Tables 4, 5, 6 (30 runs, Holm m=36->40? note: per-table!)
# =========================================================================
print("================ 0. CKM-Peoria 30-run stats for Table 4/5/6 ================")
ckm30 = pd.read_csv(os.path.join(CKM, "all_runs.csv"))
ig30 = ckm30[ckm30["algorithm"] == "MO_IGWO_v4"].sort_values("run")
for m in ["hv", "igd"]:
    cells = []
    for alg in ["MO_IGWO_v4", "MOPSO", "MOGWO", "NSGA2", "MOEAD"]:
        s = ckm30[ckm30["algorithm"] == alg].sort_values("run")[m].to_numpy(float)
        if alg == "MO_IGWO_v4":
            cells.append(f"$\\mathbf{{{s.mean():.4f}\\pm {s.std(ddof=1):.4f}}}$")
        else:
            ref = ig30[m].to_numpy(float)
            p = mannwhitneyu(ref, s, alternative="two-sided").pvalue
            gain = (ref.mean() - s.mean()) if m == "hv" else (s.mean() - ref.mean())
            mark = "+" if (p < 0.05 and gain > 0) else ("-" if p < 0.05 else r"\approx")
            cells.append(f"${s.mean():.4f}\\pm {s.std(ddof=1):.4f}^{{{mark}}}$")
    print(f"T4 {m.upper()}: & {m.upper()} & " + " & ".join(cells) + r" \\")

rt_cells = []
for alg in ["MO_IGWO_v4", "MOPSO", "MOGWO", "NSGA2", "MOEAD"]:
    s = ckm30[ckm30["algorithm"] == alg]
    rt_cells.append(f"${s['runtime_s'].mean():.2f}\\pm {s['runtime_s'].std(ddof=1):.2f}$ ({int(round(s['unique_evals'].mean()))})")
print("T6 RT: CKM-Peoria & " + " & ".join(rt_cells) + r" \\")

# =========================================================================
# 2. ABLATION (4 directed multiplexes, m=20 Holm per metric)
# =========================================================================
print("\n================ 1. ABLATION (4 directed multiplexes) ================")
abl_raw = pd.concat([
    pd.read_csv(os.path.join(CKM, "ablation_all_runs.csv")),
    pd.read_csv(os.path.join(V4, "ablation", "ablation_all_datasets.csv")),
], ignore_index=True)
VAR_ORDER = ["v4_full", "v4_noTrace", "v4_noHVGap", "v4_noCross", "v4_noInitPrior", "v4_noLongRange"]
VAR_LABEL = {
    "v4_full": "Full", "v4_noTrace": "w/o Trace", "v4_noHVGap": "w/o HV-gap",
    "v4_noCross": "w/o Recomb.", "v4_noInitPrior": "w/o Prior-init", "v4_noLongRange": "w/o Long-rng.",
}
VAR_COLORS = ["#D55E00", "#5D8AA8", "#5D8AA8", "#5D8AA8", "#5D8AA8", "#5D8AA8"]

abl_stats = []
for dkey, _ in DIR4:
    sub = abl_raw[abl_raw["dataset"] == dkey]
    ref_df = sub[sub["algorithm"] == "v4_full"].sort_values("run")
    for v in VAR_ORDER[1:]:
        v_df = sub[sub["algorithm"] == v].sort_values("run")
        for m in ["hv", "igd"]:
            x = ref_df[m].to_numpy(float); y = v_df[m].to_numpy(float)
            pr = mannwhitneyu(x, y, alternative="two-sided").pvalue
            try:
                ps = wilcoxon(x, y).pvalue if np.any(np.abs(x - y) > 1e-12) else 1.0
            except Exception:
                ps = 1.0
            gain = (x.mean() - y.mean()) if m == "hv" else (y.mean() - x.mean())
            abl_stats.append(dict(dataset=dkey, algorithm=v, metric=m, gain=gain, p_rs=pr, p_sr=ps))
ast = pd.DataFrame(abl_stats)
for m in ["hv", "igd"]:
    mask = ast["metric"] == m
    ast.loc[mask, "p_rs_holm"] = holm(ast.loc[mask, "p_rs"].to_numpy())
    ast.loc[mask, "p_sr_holm"] = holm(ast.loc[mask, "p_sr"].to_numpy())

# Plot fig05_ablation.pdf/.png
fig, axes = plt.subplots(2, 2, figsize=(6.14, 5.75), constrained_layout=True)
tags = ["(a)", "(b)", "(c)", "(d)"]
for idx_a, (ax, tag, (dkey, dlab)) in enumerate(zip(axes.flat, tags, DIR4_FIG)):
    sub = abl_raw[abl_raw["dataset"] == dkey]
    means = [sub[sub["algorithm"] == v]["hv"].mean() for v in VAR_ORDER]
    stds = [sub[sub["algorithm"] == v]["hv"].std(ddof=1) for v in VAR_ORDER]
    xs = np.arange(len(VAR_ORDER))
    ax.set_facecolor("#FBFBFA")
    ax.bar(xs, means, yerr=stds, capsize=3.0, width=0.62, color=VAR_COLORS, alpha=0.88, edgecolor="#333333", linewidth=0.65, error_kw=dict(lw=0.85, ecolor="#333333"))
    ax.axhline(means[0], color="#D55E00", linestyle="--", linewidth=0.95, alpha=0.70)
    for i, v in enumerate(VAR_ORDER[1:], start=1):
        sr = ast[(ast["dataset"] == dkey) & (ast["algorithm"] == v) & (ast["metric"] == "hv")].iloc[0]
        if sr["p_rs_holm"] < 0.05 and sr["gain"] > 0:
            mark = "**"
        elif (sr["p_sr_holm"] < 0.05 or sr["p_rs"] < 0.05) and sr["gain"] > 0:
            mark = "*"
        else:
            mark = ""
        if mark:
            ax.text(i, means[i] + stds[i] + 0.004, mark, ha="center", va="bottom", fontsize=11, fontweight="bold")
    lo = min(m - s for m, s in zip(means, stds)); hi = max(m + s for m, s in zip(means, stds))
    pad = max(0.015, (hi - lo) * 0.28)
    ax.set_ylim(max(0.0, lo - pad * 0.6), hi + pad)
    ax.set_xticks(xs)
    ax.set_xticklabels([VAR_LABEL[v] for v in VAR_ORDER], rotation=32, ha="right", fontsize=10.0)
    ax.tick_params(axis="y", labelsize=10.0)
    if idx_a % 2 == 0: ax.set_ylabel("Normalized HV", fontsize=12)
    ax.set_title(f"{tag} {dlab}", loc="left", fontweight="bold", fontsize=12, pad=5)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.savefig(os.path.join(FIG_DIR, "fig05_ablation.pdf"), bbox_inches="tight", pad_inches=0.04)
fig.savefig(os.path.join(FIG_DIR, "fig05_ablation.png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
plt.close(fig)
print("[FIG] Saved fig05_ablation.pdf/.png")

for idx, (dkey, dlab) in enumerate(DIR4):
    sub = abl_raw[abl_raw["dataset"] == dkey]
    print(f"\\multirow{{2}}{{*}}{{{dlab}}}")
    for m in ["hv", "igd"]:
        cells = []
        for v in VAR_ORDER:
            vals = sub[sub["algorithm"] == v][m].to_numpy(float)
            s = f"{vals.mean():.4f}\\pm {vals.std(ddof=1):.4f}"
            if v == "v4_full":
                cells.append(f"$\\mathbf{{{s}}}$")
            else:
                sr = ast[(ast["dataset"] == dkey) & (ast["algorithm"] == v) & (ast["metric"] == m)].iloc[0]
                if sr["p_rs_holm"] < 0.05 and sr["gain"] > 0: mark = r"^{\ddagger}"
                elif (sr["p_sr_holm"] < 0.05 or sr["p_rs"] < 0.05) and sr["gain"] > 0: mark = r"^{+}"
                else: mark = r"^{\approx}"
                cells.append(f"${s}{mark}$")
        print(f" & {m.upper()} & " + " & ".join(cells) + r" \\")
    if idx < 3: print(r"\midrule")

# =========================================================================
# 3. SENSITIVITY (CKM-Peoria, Oryctolagus, C. elegans, Plasmodium)
# =========================================================================
print("\n================ 2. SENSITIVITY (fig06_sensitivity) ================")
sens_raw = pd.concat([
    pd.read_csv(os.path.join(CKM, "sensitivity_all_runs.csv")),
    pd.read_csv(os.path.join(REV2, "sensitivity", "Oryctolagus", "all_runs.csv")),
    pd.read_csv(os.path.join(V4, "sensitivity", "sensitivity_all_datasets.csv")),
], ignore_index=True)
LEVEL_ORDER = [
    ("default", "default", "Default"),
    ("Kcand", "K=8", r"$K_c=8$"), ("Kcand", "K=32", r"$K_c=32$"),
    ("popSize", "pop=20", r"$N_p=20$"), ("popSize", "pop=80", r"$N_p=80$"),
    ("archiveSize", "Na=50", r"$N_a=50$"), ("archiveSize", "Na=200", r"$N_a=200$"),
    ("pCrossRange", "pc=[0.5,0.2]", r"$p_c\,[0.5,0.2]$"), ("pCrossRange", "pc=[0.8,0.4]", r"$p_c\,[0.8,0.4]$"),
    ("wLeaders", "w=0.7/0.2/0.1", r"$w\,0.7/0.2/0.1$"), ("wLeaders", "w=unif", r"$w\,\mathrm{unif.}$"),
]
fig, axes = plt.subplots(4, 1, figsize=(6.14, 7.6), sharex=True, constrained_layout=True)
sens_ds = [
    ("CKM_Peoria", "(a) CKM-Peoria"),
    ("Oryctolagus", "(b) Oryctolagus"),
    ("CElegans", r"(c) $\mathbfit{C.\ elegans}$"),
    ("Plasmodium", "(d) Plasmodium"),
]
for idx_s, (ax, (dkey, dlab)) in enumerate(zip(axes, sens_ds)):
    sub = sens_raw[sens_raw["dataset"] == dkey]
    ys, es, labs = [], [], []
    for p, lv, lb in LEVEL_ORDER:
        vals = sub[(sub["param"] == p) & (sub["level"] == lv)]["hv"].to_numpy(float)
        ys.append(vals.mean()); es.append(vals.std(ddof=1)); labs.append(lb)
    print(f"  {dkey:12s} sensitivity HV: default={ys[0]:.4f}+/-{es[0]:.4f}, min={min(ys):.4f}, max={max(ys):.4f}")
    xs = np.arange(len(ys))
    ax.axhspan(ys[0] - es[0], ys[0] + es[0], color="#FADBD8", alpha=0.45, zorder=0)
    ax.axhline(ys[0], color="#C0392B", linestyle="--", linewidth=1.0, zorder=1)
    colors = ["#C0392B"] + ["#1F618D"] * (len(ys) - 1)
    for i in range(len(ys)):
        ax.errorbar(xs[i], ys[i], yerr=es[i], fmt="o", color=colors[i], ms=5.5, capsize=3, lw=1.1, zorder=3)
    ax.set_xticks(xs)
    if idx_s == 3: ax.set_xticklabels(labs, rotation=32, ha="right", fontsize=10.0)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Normalized HV", fontsize=12)
    ax.set_title(dlab, loc="left", fontweight="bold", fontsize=12, pad=4)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.savefig(os.path.join(FIG_DIR, "fig06_sensitivity.pdf"), bbox_inches="tight", pad_inches=0.04)
fig.savefig(os.path.join(FIG_DIR, "fig06_sensitivity.png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
plt.close(fig)
print("[FIG] Saved fig06_sensitivity.pdf/.png")

# =========================================================================
# 4. ROBUSTNESS (4 directed multiplexes x 4 regimes = 16, Holm m=16)
# =========================================================================
print("\n================ 3. ROBUSTNESS (tab:robustness) ================")
rob_raw = pd.concat([
    pd.read_csv(os.path.join(CKM, "robustness_all_runs.csv")),
    pd.read_csv(os.path.join(V4, "robustness", "robustness_all_datasets.csv")),
], ignore_index=True)
SCENS = [("ko_0.5_async", r"$k_N = 0.5 k_P$, async"),
         ("ko_1.0_async", r"$k_N = 1.0 k_P$, async"),
         ("ko_2.0_async", r"$k_N = 2.0 k_P$, async"),
         ("ko_1.0_sync",  r"$k_N = 1.0 k_P$, sync")]
rrows = []
for dkey, dlab in DIR4:
    for sc, sclab in SCENS:
        g = rob_raw[(rob_raw["dataset"] == dkey) & (rob_raw["scenario"] == sc)]
        a = g[g["algorithm"] == "MO_IGWO_v4"].sort_values("run")
        b = g[g["algorithm"] == "NSGA2"].sort_values("run")
        phv = mannwhitneyu(a["hv"], b["hv"], alternative="two-sided").pvalue
        pigd = mannwhitneyu(a["igd"], b["igd"], alternative="two-sided").pvalue
        dhv = cliffs_delta(a["hv"], b["hv"])
        digd = cliffs_delta(b["igd"], a["igd"])
        rrows.append(dict(dkey=dkey, dlab=dlab, sc=sc, sclab=sclab,
                          ahv=a["hv"].mean(), ahvs=a["hv"].std(ddof=1),
                          bhv=b["hv"].mean(), bhvs=b["hv"].std(ddof=1),
                          aigd=a["igd"].mean(), aigds=a["igd"].std(ddof=1),
                          bigd=b["igd"].mean(), bigds=b["igd"].std(ddof=1),
                          phv=phv, pigd=pigd, dhv=dhv, digd=digd))
rdf = pd.DataFrame(rrows)
rdf["phv_h"] = holm(rdf["phv"])
rdf["pigd_h"] = holm(rdf["pigd"])
for i, (dkey, dlab) in enumerate(DIR4):
    sub = rdf[rdf["dkey"] == dkey].reset_index(drop=True)
    for j, r in sub.iterrows():
        pref = f"\\multirow{{4}}{{*}}{{{dlab}}} & " if j == 0 else " & "
        print(f"{pref}{r['sclab']} & $\\mathbf{{{r['ahv']:.4f}\\pm {r['ahvs']:.4f}}}$ & ${r['bhv']:.4f}\\pm {r['bhvs']:.4f}$ & {fmt_p(r['phv_h'])} / ${r['dhv']:+.2f}$ & $\\mathbf{{{r['aigd']:.4f}\\pm {r['aigds']:.4f}}}$ & ${r['bigd']:.4f}\\pm {r['bigds']:.4f}$ & {fmt_p(r['pigd_h'])} / ${r['digd']:+.2f}$ \\\\")
    if i < 3: print(r"\midrule")

# =========================================================================
# 5. LAYER WEIGHTS (4 directed multiplexes x 3 schemes = 12, Holm m=12)
# =========================================================================
print("\n================ 4. LAYER WEIGHTS (tab:layer_weights) ================")
w_raw = pd.concat([
    pd.read_csv(os.path.join(CKM, "weights_all_runs.csv")),
    pd.read_csv(os.path.join(REV2, "layer_weight_sensitivity.csv")),
], ignore_index=True)
wrows = []
for dkey, dlab in DIR4:
    for sc in ["sqrt", "equal", "inv_sqrt"]:
        g = w_raw[(w_raw["dataset"] == dkey) & (w_raw["scheme"] == sc)]
        wstr = str(g["weights"].iloc[0]).replace("/", " / ")
        a = g[g["algorithm"] == "MO_IGWO_v4"].sort_values("run")
        b = g[g["algorithm"] == "NSGA2"].sort_values("run")
        p = wilcoxon(a["hv"].to_numpy(float), b["hv"].to_numpy(float)).pvalue
        wins = int((a["hv"].to_numpy(float) > b["hv"].to_numpy(float)).sum())
        wrows.append(dict(dkey=dkey, dlab=dlab, sc=sc, wstr=wstr,
                          ahv=a["hv"].mean(), ahvs=a["hv"].std(ddof=1),
                          bhv=b["hv"].mean(), bhvs=b["hv"].std(ddof=1),
                          dhv=a["hv"].mean() - b["hv"].mean(),
                          aigd=a["igd"].mean(), bigd=b["igd"].mean(),
                          wins=wins, p=p))
wdf = pd.DataFrame(wrows)
wdf["p_h"] = holm(wdf["p"])
print("  min wins:", wdf["wins"].min(), "max p_Holm:", round(wdf["p_h"].max(), 4))
for i, (dkey, dlab) in enumerate(DIR4):
    sub = wdf[wdf["dkey"] == dkey].reset_index(drop=True)
    for j, r in sub.iterrows():
        pref = f"\\multirow{{3}}{{*}}{{{dlab}}} & " if j == 0 else " & "
        sc_tex = r["sc"].replace("_", r"\_")
        print(f"{pref}{sc_tex} & ${r['wstr']}$ & $\\mathbf{{{r['ahv']:.4f} \\pm {r['ahvs']:.4f}}}$ & ${r['bhv']:.4f} \\pm {r['bhvs']:.4f}$ & ${r['dhv']:+.4f}$ & ${r['aigd']:.4f}$ / ${r['bigd']:.4f}$ \\\\")
    if i < 3: print(r"\midrule")

