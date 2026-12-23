import json
from pathlib import Path

import pandas as pd

out = Path(__file__).resolve().parents[3] / "MO_IGWO_Project" / "Revised" / "Manuscript" / "generated"
info = json.loads((out / "case_info.json").read_text(encoding="utf-8"))
cent = pd.read_csv(out / "centrality_directed.csv")
labels = {
    "CKM_Peoria": "CKM-Peoria",
    "Oryctolagus": "Oryctolagus",
    "CElegans": r"\textit{C.\ elegans}",
    "Plasmodium": "Plasmodium",
}
names = ["DC", "BC", "CC", "PageRank", "K-shell"]
summary = {}
for ds, label in labels.items():
    top = info[ds]["top10"]
    cols = {}
    for name in names:
        text = cent[(cent.dataset == ds) & (cent.method == name)].top10.iloc[0]
        cols[name] = [int(x) for x in str(text).split(";")]
    lines = []
    for i in range(10):
        cells = [str(top[i])]
        for name in names:
            node = cols[name][i]
            if node in top:
                cells.append((r"\sameidx{" if node == top[i] else r"\simidx{") + str(node) + "}")
            else:
                cells.append(str(node))
        prefix = rf"\multirow{{10}}{{*}}{{{label}}}" if i == 0 else ""
        lines.append(prefix + " & " + " & ".join(cells) + r" \\")
    overlaps = []
    for name in names:
        overlaps.append(f"{100 * len(set(top) & set(cols[name])) / 10:.1f}\\%")
    lines.append(r"\midrule")
    lines.append("Overlap & -- & " + " & ".join(overlaps) + r" \\")
    (out / f"nodes_{ds}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary[ds] = {"top10": top, "centrality": cols, "overlap": overlaps}
    print(ds, overlaps)
    print("\n".join(lines))
(out / "centrality_directed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
