"""Top-10 archive-frequency nodes versus centrality lists for the four full-budget runs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2] / "matlab"
RES = ROOT / "experiment_results"
DS = ROOT / "dataset"

CASES = [
    (
        "CS-Aarhus",
        RES / "CSAarhus_Multiplex_Social_20260903_004259" / "experiment_results.mat",
        DS / "CSAarhus_Multiplex_Social" / "CSAarhus_social_adj.mat",
    ),
    (
        "Oryctolagus",
        RES / "Oryctolagus_Multiplex_Genetic_20260901_095139" / "experiment_results.mat",
        DS / "Oryctolagus_Multiplex_Genetic" / "Oryctolagus_genetic_adj.mat",
    ),
    (
        "C. elegans",
        RES / "CElegans_Multiplex_Neuronal_20260830_183216" / "experiment_results.mat",
        DS / "CElegans_Multiplex_Neuronal" / "CElegans_neuronal_adj.mat",
    ),
    (
        "Plasmodium",
        RES / "Plasmodium_Multiplex_Genetic_tail" / "experiment_results.mat",
        DS / "Plasmodium_Multiplex_Genetic" / "Plasmodium_genetic_adj.mat",
    ),
]


def load_layers(path: Path) -> list[np.ndarray]:
    data = sio.loadmat(path)
    cells = data["A_cells"]
    convention = str(np.squeeze(data["adjacencyConvention"])) if "adjacencyConvention" in data else ""
    layers = []
    for item in cells.ravel():
        mat = np.asarray(item.todense() if hasattr(item, "todense") else item)
        if convention in ("", "legacy_target_to_source"):
            mat = mat.T
        layers.append((mat != 0).astype(np.uint8))
    return layers


def combined_binary(layers: list[np.ndarray]) -> np.ndarray:
    acc = np.zeros_like(layers[0], dtype=np.uint8)
    for layer in layers:
        acc |= layer
    np.fill_diagonal(acc, 0)
    return acc


def undirected_from_upper(binary: np.ndarray) -> nx.Graph:
    n = binary.shape[0]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    rows, cols = np.triu(binary, k=1).nonzero()
    graph.add_edges_from(zip(rows.tolist(), cols.tolist()))
    return graph


def undirected_from_either(binary: np.ndarray) -> nx.Graph:
    sym = np.maximum(binary, binary.T)
    np.fill_diagonal(sym, 0)
    return undirected_from_upper(sym)


def kshell_matlab(binary_undirected: np.ndarray) -> np.ndarray:
    n = binary_undirected.shape[0]
    deg = binary_undirected.sum(axis=1).astype(int)
    ks = np.zeros(n, dtype=int)
    remaining = np.ones(n, dtype=bool)
    shell = 1
    while remaining.any():
        idx = np.flatnonzero(remaining)
        min_deg = int(deg[idx].min())
        if min_deg > shell:
            shell = min_deg
        peel = idx[deg[idx] <= shell]
        if peel.size == 0:
            peel = idx[np.argsort(deg[idx], kind="mergesort")[:1]]
        ks[peel] = shell
        remaining[peel] = False
        for v in peel:
            nbrs = np.flatnonzero(binary_undirected[v] > 0)
            deg[nbrs] -= 1
        shell += 1
    return ks


def score_order(scores: np.ndarray, banned: set[int], k: int = 10) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    kept = [i for i in order if i not in banned and np.isfinite(scores[i])]
    return kept[:k]


def archive_seeds(path: Path) -> tuple[list[list[int]], set[int], int]:
    with h5py.File(path, "r") as handle:
        group = handle[handle["all_archives/MO_IGWO_v3"][0, 0]]
        seed_refs = group["SeedSet"]
        seeds = []
        for j in range(seed_refs.shape[1]):
            nodes = np.array(handle[seed_refs[0, j]]).ravel().astype(int).tolist()
            seeds.append(sorted(set(nodes)))
        antagonist = set(np.array(handle["S_neg"]).ravel().astype(int).tolist())
        n_nodes = int(np.array(handle["N"]).ravel()[0])
    return seeds, antagonist, n_nodes


def centrality_bundle(graph: nx.Graph, undirected_binary: np.ndarray) -> dict[str, np.ndarray]:
    n = graph.number_of_nodes()
    degree = np.array([graph.degree(i) for i in range(n)], dtype=float)
    between = nx.betweenness_centrality(graph, normalized=True)
    close = nx.closeness_centrality(graph, wf_improved=True)
    rank = nx.pagerank(graph, alpha=0.85, tol=1.0e-6)
    between_s = np.array([between[i] for i in range(n)])
    close_s = np.array([close[i] for i in range(n)])
    rank_s = np.array([rank[i] for i in range(n)])
    shell = kshell_matlab(undirected_binary).astype(float)
    return {"DC": degree, "BC": between_s, "CC": close_s, "PageRank": rank_s, "K-shell": shell}


def main() -> None:
    lines: list[str] = []
    for name, result_path, data_path in CASES:
        seeds, antagonist, n_nodes = archive_seeds(result_path)
        counts: Counter[int] = Counter()
        for seed in seeds:
            counts.update(seed)
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        top = [node for node, _count in ranked[:10]]
        cutoff = counts[top[-1]]
        n_at_cutoff = sum(1 for _node, count in counts.items() if count == cutoff)
        n_above = sum(1 for _node, count in counts.items() if count > cutoff)

        layers = load_layers(data_path)
        binary = combined_binary(layers)
        upper = undirected_from_upper(binary)
        either = undirected_from_either(binary)
        upper_bin = np.zeros((n_nodes, n_nodes), dtype=np.uint8)
        either_bin = np.zeros((n_nodes, n_nodes), dtype=np.uint8)
        for u, v in upper.edges():
            upper_bin[u, v] = upper_bin[v, u] = 1
        for u, v in either.edges():
            either_bin[u, v] = either_bin[v, u] = 1
        banned = {node - 1 for node in antagonist}

        lines.append(f"===== {name} =====")
        lines.append(
            f"archive_members={len(seeds)} unique_sets={len({tuple(s) for s in seeds})} "
            f"antagonist={sorted(antagonist)} N={n_nodes}"
        )
        lines.append("frequency top15 (1-index, count):")
        for node, count in ranked[:15]:
            lines.append(f"  {node:4d}  {count:3d}/{len(seeds)}")
        lines.append(
            f"cutoff={cutoff} nodes_at_cutoff={n_at_cutoff} nodes_strictly_above={n_above}"
        )
        for label, graph, ubin in (("upper", upper, upper_bin), ("either", either, either_bin)):
            scores = centrality_bundle(graph, ubin)
            lines.append(f"-- graph {label} edges={graph.number_of_edges()} --")
            columns = {"MO-IGWO": top}
            for metric, values in scores.items():
                columns[metric] = [i + 1 for i in score_order(values, banned, 10)]
            header = ["MO-IGWO", "DC", "BC", "CC", "PageRank", "K-shell"]
            lines.append("\t".join(header))
            mo = set(top)
            for row in range(10):
                cells = [str(columns["MO-IGWO"][row])]
                for metric in header[1:]:
                    node = columns[metric][row]
                    mark = "*" if node in mo else ""
                    cells.append(f"{node}{mark}")
                lines.append("\t".join(cells))
            outside = set(top)
            overlap_bits = []
            for metric in header[1:]:
                shared = set(top) & set(columns[metric])
                outside -= shared
                overlap_bits.append(f"{metric} {100 * len(shared) / 10:.1f}%")
            lines.append("overlap " + " | ".join(overlap_bits))
            lines.append(
                f"outside {100 * len(outside) / 10:.1f}% ({len(outside)}/10) {sorted(outside)}"
            )
        lines.append("")
    text = "\n".join(lines)
    out = RES / "archive_frequency_top10.txt"
    out.write_text(text, encoding="utf-8")
    print(text)
    print("Wrote", out)


if __name__ == "__main__":
    main()
