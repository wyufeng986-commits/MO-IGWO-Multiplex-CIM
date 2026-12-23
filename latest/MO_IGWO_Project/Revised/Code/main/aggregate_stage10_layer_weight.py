"""Aggregate the revised layer-weight sensitivity experiment.

Square-root weighting is the default weighting. Its 30 paired runs are the
Stage 6 budget-sensitivity archives at B = 2000. One square-root run on
CKM-Peoria was recomputed by the layer-weight runner and matched those
archives exactly. Equal and inverse-square-root weighting are stored in
Results/layer_weight_sensitivity.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[4] / "MO_IGWO_Project" / "Revised"
RES = ROOT / "Results" / "layer_weight_sensitivity"
S6 = ROOT / "Results" / "anytime_budget"
TAB = ROOT / "Tables"
GEN = ROOT / "Manuscript" / "generated"

SCHEMES = ["sqrt", "equal", "invsqrt"]
DATASETS = ["CKM_Peoria", "CElegans", "Oryctolagus", "Plasmodium"]
ALGS = ["MO_IGWO_v4"]
NAMES = {
    "CKM_Peoria": "CKM-Peoria",
    "CElegans": r"\textit{C.\ elegans}",
    "Oryctolagus": "Oryctolagus",
    "Plasmodium": "Plasmodium",
}
SCHEME_NAMES = {
    "sqrt": "Square root",
    "equal": "Equal",
    "invsqrt": "Inverse square root",
}


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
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


def load_exp(path):
    return loadmat(path, squeeze_me=True, struct_as_record=False)["experiment"]


def load_rows():
    rows = []
    for scheme in SCHEMES:
        for ds in DATASETS:
            for run in range(1, 31):
                for alg in ALGS:
                    if scheme == "sqrt":
                        path = S6 / ds / "B2000" / f"r{run:02d}_{alg}.mat"
                        weights = None
                    else:
                        path = RES / scheme / ds / f"r{run:02d}_{alg}.mat"
                        weights = None
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    e = load_exp(path)
                    if int(e.budget) != 2000:
                        raise ValueError(f"{path} has budget {e.budget}")
                    if scheme != "sqrt":
                        if str(e.weight_scheme) != scheme:
                            raise ValueError(f"{path} has scheme {e.weight_scheme}")
                        weights = "/".join(f"{v:.6f}" for v in np.atleast_1d(e.layer_weights))
                        edges = "/".join(str(int(v)) for v in np.atleast_1d(e.nnz_per_layer))
                    else:
                        edges = ""
                    rows.append({
                        "scheme": scheme,
                        "dataset": ds,
                        "algorithm": alg,
                        "run": run,
                        "seed": int(e.seed),
                        "budget": int(e.budget),
                        "layer_weights": weights or "",
                        "nnz_per_layer": edges,
                        "hv_fixed": float(e.HV_fixed),
                        "max_sigma_P": float(e.max_sigma_P),
                        "unique_evals": int(e.unique_evals),
                        "runtime_s": float(e.runtime_s),
                    })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = load_rows()
    write_csv(TAB / "stage10_layer_weight_per_run.csv", rows)

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scheme"], r["dataset"], r["algorithm"])].append(r)

    summary = []
    for scheme in SCHEMES:
        for ds in DATASETS:
            means = {}
            for alg in ALGS:
                hv = np.array([v["hv_fixed"] for v in grouped[(scheme, ds, alg)]])
                means[alg] = float(hv.mean())
            best = max(means.values())
            for alg in ALGS:
                vals = grouped[(scheme, ds, alg)]
                hv = np.array([v["hv_fixed"] for v in vals])
                sp = np.array([v["max_sigma_P"] for v in vals])
                summary.append({
                    "scheme": scheme,
                    "dataset": ds,
                    "algorithm": alg,
                    "n": len(vals),
                    "layer_weights": vals[0]["layer_weights"],
                    "nnz_per_layer": vals[0]["nnz_per_layer"],
                    "hv_mean": float(hv.mean()),
                    "hv_std": float(hv.std(ddof=1)),
                    "max_sigma_P_mean": float(sp.mean()),
                    "max_sigma_P_std": float(sp.std(ddof=1)),
                })
    write_csv(TAB / "stage10_layer_weight_summary.csv", summary)

    lines = []
    for si, scheme in enumerate(SCHEMES):
        if si:
            lines.append(r"\midrule")
        for di, ds in enumerate(DATASETS):
            sub = {s["algorithm"]: s for s in summary if s["scheme"] == scheme and s["dataset"] == ds}
            mo = sub["MO_IGWO_v4"]
            txt = f"{mo['hv_mean']:.5f}\\pm {mo['hv_std']:.5f}"
            weights = mo["layer_weights"]
            if scheme == "sqrt":
                weights = SQRT_WEIGHTS[ds]
            wtxt = " / ".join(f"{float(v):.3f}" for v in weights.split("/"))
            first = SCHEME_NAMES[scheme] if di == 0 else ""
            sp = mo["max_sigma_P_mean"]
            lines.append(f"{first} & {NAMES[ds]} & ${wtxt}$ & ${txt}$ & {sp:.3f} \\\\")
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "layer_weight_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


SQRT_EDGES = {
    "CKM_Peoria": [242, 154, 147],
    "Oryctolagus": [40, 1, 99],
    "CElegans": [1027, 1639, 3193],
    "Plasmodium": [2454, 1, 4],
}
SQRT_WEIGHTS = {}
for _ds, _ec in SQRT_EDGES.items():
    _w = np.sqrt(np.asarray(_ec, dtype=float))
    _w = _w / _w.sum()
    SQRT_WEIGHTS[_ds] = "/".join(f"{v:.6f}" for v in _w)

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
