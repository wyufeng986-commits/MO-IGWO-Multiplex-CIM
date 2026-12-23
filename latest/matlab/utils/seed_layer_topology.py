"""Per-layer topology of MO-IGWO recommended seeds for the four full-budget cases.

Metrics are never pooled across layers. Writes a CSV and a LaTeX fragment.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import scipy.io as sio
import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
MATLAB = ROOT / "matlab"
DS = MATLAB / "dataset"
RES = MATLAB / "experiment_results"
OUT_CSV = RES / "seed_topology_by_layer.csv"
OUT_TEX = RES / "seed_topology_tables.tex"

LAYER_NAME = {
    "direct_interaction": "Direct",
    "physical_association": "Physical",
    "association": "Association",
    "ElectrJ": "Electric",
    "MonoSyn": "Monadic",
    "PolySyn": "Polyadic",
    "lunch": "Lunch",
    "facebook": "Facebook",
    "work": "Work",
}

CASES = [
    {
        "key": "Plasmodium",
        "label": "tab:seeds_plasmodium",
        "caption_name": "Plasmodium genetic",
        "mat": DS / "Plasmodium_Multiplex_Genetic" / "Plasmodium_genetic_adj.mat",
        "seeds": RES / "Plasmodium_Multiplex_Genetic_tail" / "recommended_seeds.csv",
    },
    {
        "key": "C. elegans",
        "label": "tab:seeds_celegans",
        "caption_name": r"\textit{C.\ elegans} neuronal",
        "mat": DS / "CElegans_Multiplex_Neuronal" / "CElegans_neuronal_adj.mat",
        "seeds": RES / "CElegans_Multiplex_Neuronal_20260830_183216" / "recommended_seeds.csv",
    },
    {
        "key": "Oryctolagus",
        "label": "tab:seeds_oryctolagus",
        "caption_name": "Oryctolagus genetic",
        "mat": DS / "Oryctolagus_Multiplex_Genetic" / "Oryctolagus_genetic_adj.mat",
        "seeds": RES / "Oryctolagus_Multiplex_Genetic_20260901_095139" / "recommended_seeds.csv",
    },
    {
        "key": "CS-Aarhus",
        "label": "tab:seeds_csaarhus",
        "caption_name": "CS-Aarhus social",
        "mat": DS / "CSAarhus_Multiplex_Social" / "CSAarhus_social_adj.mat",
        "seeds": RES / "CSAarhus_Multiplex_Social_20260903_004259" / "recommended_seeds.csv",
    },
]

METRIC_KINDS = {
    "kout": "deg",
    "kin": "deg",
    "DC": "cent",
    "EC": "cent",
    "BC": "cent",
    "CC": "cent",
    "PR": "cent",
    "KS": "deg",
    "C": "cent",
}


def parse_seedset(text: str) -> list[int]:
    raw = text.strip().strip("[]").replace(",", " ")
    parts = [p for p in raw.replace(";", " ").split() if p]
    return [int(float(p)) - 1 for p in parts]


def load_moigwo_seeds(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Algorithm"] == "MO_IGWO_v3":
                return parse_seedset(row["SeedSet"])
    raise RuntimeError(f"MO-IGWO seeds missing in {path}")


def as_csr(A):
    import scipy.sparse as sp

    if sp.issparse(A):
        M = A.tocsr()
    else:
        M = sp.csr_matrix(np.asarray(A))
    M.data = np.ones_like(M.data)
    M.eliminate_zeros()
    return M


def safe_dict(metric, n: int) -> np.ndarray:
    arr = np.zeros(n, dtype=float)
    if not metric:
        return arr
    for k, v in metric.items():
        arr[int(k)] = float(v)
    return arr


def layer_metrics(A) -> dict[str, np.ndarray]:
    M = as_csr(A).tolil()
    M.setdiag(0)
    M = M.tocsr()
    M.eliminate_zeros()
    n = M.shape[0]
    kout = np.asarray(M.sum(axis=1)).ravel()
    kin = np.asarray(M.sum(axis=0)).ravel()
    G = nx.from_scipy_sparse_array(M, create_using=nx.DiGraph)
    U = G.to_undirected()
    dc = kout / max(n - 1, 1)
    try:
        ec = safe_dict(nx.eigenvector_centrality_numpy(G), n)
    except Exception:
        try:
            ec = safe_dict(nx.eigenvector_centrality_numpy(U), n)
        except Exception:
            ec = np.zeros(n)
    if float(np.sum(ec)) < 0:
        ec = -ec
    ec = np.clip(ec, 0.0, None)
    if M.nnz == 0 or G.number_of_edges() == 0:
        bc = np.zeros(n)
        cc = np.zeros(n)
        pr = np.full(n, 1.0 / n)
    else:
        bc = safe_dict(nx.betweenness_centrality(G, normalized=True), n)
        cc = safe_dict(nx.closeness_centrality(G), n)
        pr = safe_dict(nx.pagerank(G, alpha=0.85), n)
    ks = safe_dict(nx.core_number(U), n)
    cl = safe_dict(nx.clustering(U), n)
    return {
        "kout": kout,
        "kin": kin,
        "DC": dc,
        "EC": ec,
        "BC": bc,
        "CC": cc,
        "PR": pr,
        "KS": ks,
        "C": cl,
    }


def summarize(values: np.ndarray, population: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    n = int(values.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "median": np.nan, "pct": np.nan}
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    pop = np.asarray(population, dtype=float)
    pcts = np.array([(pop <= v).mean() * 100.0 for v in values])
    return {
        "n": n,
        "mean": float(values.mean()),
        "std": std,
        "median": float(np.median(values)),
        "pct": float(pcts.mean()),
    }


def _show(value: float, digits: int) -> float:
    value = float(value)
    if not np.isfinite(value) or abs(value) < 0.5 * 10 ** (-digits):
        return 0.0
    return value


def fmt_cell(stat: dict, kind: str) -> str:
    if stat["n"] == 0 or not np.isfinite(stat["mean"]):
        return "--"
    digits = 3 if kind == "cent" else 2
    mean = _show(stat["mean"], digits)
    std = _show(stat["std"], digits)
    med = _show(stat["median"], digits)
    spec = f"{{:.{digits}f}}"
    body = spec.format(mean) + r"$\pm$" + spec.format(std)
    tail = spec.format(med) + f", {stat['pct']:.0f}"
    return rf"\makecell[r]{{{body}\\({tail})}}"


def primary_mask(kou_layers: list[np.ndarray], seeds: list[int]) -> np.ndarray:
    """Earliest layer among those attaining a strictly positive maximum out-degree.

    Seeds with zero out-degree on every layer are left unclassified (-1).
    """
    stack = np.vstack([k[seeds] for k in kou_layers])  # L x n_seeds
    idx = np.argmax(stack, axis=0).astype(int)
    idx[stack.max(axis=0) <= 0] = -1
    return idx


def case_rows(case: dict) -> list[dict]:
    mat = sio.loadmat(case["mat"], squeeze_me=True, struct_as_record=False)
    labels = [LAYER_NAME.get(str(x), str(x)) for x in np.atleast_1d(mat["layerLabels"])]
    mats = [as_csr(A) for A in np.atleast_1d(mat["A_cells"])]
    seeds = load_moigwo_seeds(case["seeds"])
    print(f"{case['key']}: {len(seeds)} seeds, layers {labels}")
    metrics = []
    for i, A in enumerate(mats):
        print(f"  metrics {labels[i]} nnz={A.nnz}")
        metrics.append(layer_metrics(A))
    prim = primary_mask([m["kout"] for m in metrics], seeds)
    rows = []
    for li, (name, met) in enumerate(zip(labels, metrics)):
        seed_idx = np.array(seeds, dtype=int)
        active = seed_idx[met["kout"][seed_idx] > 0]
        primary = seed_idx[prim == li]
        groups = [("All", seed_idx), ("Active", active), ("Primary", primary)]
        for gname, idx in groups:
            rec = {
                "benchmark": case["key"],
                "layer": name,
                "group": gname,
                "n": int(len(idx)),
            }
            for key, kind in METRIC_KINDS.items():
                stat = summarize(met[key][idx] if len(idx) else np.array([]), met[key])
                rec[key] = stat
                rec[f"{key}_mean"] = stat["mean"]
                rec[f"{key}_std"] = stat["std"]
                rec[f"{key}_median"] = stat["median"]
                rec[f"{key}_pct"] = stat["pct"]
                rec[f"{key}_kind"] = kind
            rows.append(rec)
            print(
                f"    {name:12} {gname:8} n={rec['n']:3d}  "
                f"kout={rec['kout_mean'] if rec['n'] else float('nan'):.2f}  "
                f"DC={rec['DC_mean'] if rec['n'] else float('nan'):.3f}"
            )
    return rows


def latex_table(case: dict, rows: list[dict]) -> str:
    body = []
    last_layer = None
    for rec in rows:
        if last_layer is not None and rec["layer"] != last_layer:
            body.append(r"\midrule")
        last_layer = rec["layer"]
        cells = [rec["layer"], rec["group"], str(rec["n"])]
        for key, kind in METRIC_KINDS.items():
            cells.append(fmt_cell(rec[key], kind))
        body.append(" & ".join(cells) + r" \\")
    inner = "\n".join(body)
    return f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{Layer-wise topology of the MO-IGWO recommended seeds on {case['caption_name']}.}}
\\label{{{case['label']}}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{2.4pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llr*{{9}}{{c}}}}
\\toprule
Layer & Class & $n$ & $k^{{\\mathrm{{out}}}}$ & $k^{{\\mathrm{{in}}}}$ & DC & EC & BC & CC & PR & $k_s$ & $C$ \\\\
\\midrule
{inner}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}
"""


def main() -> None:
    all_rows = []
    tex_parts = []
    for case in CASES:
        rows = case_rows(case)
        all_rows.extend(rows)
        tex_parts.append(latex_table(case, rows))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["benchmark", "layer", "group", "n"]
    for key in METRIC_KINDS:
        for stat in ("mean", "std", "median", "pct"):
            fieldnames.append(f"{key}_{stat}")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for rec in all_rows:
            w.writerow(rec)
    OUT_TEX.write_text("\n".join(tex_parts), encoding="utf-8")
    print("wrote", OUT_CSV)
    print("wrote", OUT_TEX)


if __name__ == "__main__":
    main()
