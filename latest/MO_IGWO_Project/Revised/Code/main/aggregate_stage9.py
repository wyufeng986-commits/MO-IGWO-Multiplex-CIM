"""Aggregate Stage 9 threshold-sensitivity archives and the Stage 6 uniform baseline."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
RES = ROOT / "Results" / "threshold_sensitivity"
TAB = ROOT / "Tables"
STAGE6 = TAB / "stage6_budget_per_run.csv"
MODES = ["Uniform", "Beta05", "Beta22", "Beta25", "Beta52", "Deg04", "Deg08"]
DATASETS = ["CKM_Peoria", "Oryctolagus", "CElegans", "Plasmodium"]
ALGS = ["MO_IGWO_v4"]


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def paired_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    except ValueError:
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def load_uniform():
    rows = []
    with STAGE6.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["budget"] != "2000":
                continue
            rows.append({
                "threshold_mode": "Uniform",
                "dataset": r["dataset"],
                "algorithm": r["algorithm"],
                "run": int(r["run"]),
                "hv_fixed": float(r["hv_fixed"]),
                "max_sigma_P": float(r["max_sigma_P"]),
                "mean_sigma_P": float("nan"),
                "unique_evals": int(float(r["unique_evals"])),
                "runtime_s": float(r["runtime_s"]),
            })
    return rows


def load_stage9():
    rows = []
    try:
        import scipy.io as sio
    except ImportError as exc:
        raise SystemExit("scipy is required to read Stage 9 MAT files") from exc
    for mode in MODES:
        if mode == "Uniform":
            continue
        for ds in DATASETS:
            folder = RES / mode / ds
            for run in range(1, 31):
                for alg in ALGS:
                    path = folder / f"r{run:02d}_{alg}.mat"
                    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
                    e = mat["experiment"]
                    rows.append({
                        "threshold_mode": mode,
                        "dataset": ds,
                        "algorithm": alg,
                        "run": run,
                        "hv_fixed": float(e.HV_fixed),
                        "max_sigma_P": float(e.max_sigma_P),
                        "mean_sigma_P": float(e.mean_sigma_P),
                        "unique_evals": int(e.unique_evals),
                        "runtime_s": float(e.runtime_s),
                    })
    return rows


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    rows = load_uniform() + load_stage9()
    per_path = TAB / "stage9_threshold_per_run.csv"
    with per_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["threshold_mode"], r["dataset"], r["algorithm"])].append(r)

    summary = []
    for mode in MODES:
        for ds in DATASETS:
            scored = []
            for alg in ALGS:
                vals = grouped[(mode, ds, alg)]
                hv = np.array([v["hv_fixed"] for v in vals], dtype=float)
                sp = np.array([v["max_sigma_P"] for v in vals], dtype=float)
                scored.append((alg, float(hv.mean()), float(sp.mean()), len(vals)))
            hv_order = sorted(scored, key=lambda x: (-x[1], x[0]))
            sp_order = sorted(scored, key=lambda x: (-x[2], x[0]))
            hv_rank = {alg: i + 1 for i, (alg, _, _, _) in enumerate(hv_order)}
            sp_rank = {alg: i + 1 for i, (alg, _, _, _) in enumerate(sp_order)}
            for alg, hv_mean, sp_mean, n in scored:
                vals = grouped[(mode, ds, alg)]
                hv = np.array([v["hv_fixed"] for v in vals], dtype=float)
                sp = np.array([v["max_sigma_P"] for v in vals], dtype=float)
                summary.append({
                    "threshold_mode": mode,
                    "dataset": ds,
                    "algorithm": alg,
                    "n": n,
                    "hv_mean": hv_mean,
                    "hv_std": float(hv.std(ddof=1)),
                    "max_sigma_P_mean": sp_mean,
                    "max_sigma_P_std": float(sp.std(ddof=1)),
                })

    sum_path = TAB / "stage9_threshold_summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"wrote {per_path}")
    print(f"wrote {sum_path}")
    print(f"rows {len(rows)}")


if __name__ == "__main__":
    main()
