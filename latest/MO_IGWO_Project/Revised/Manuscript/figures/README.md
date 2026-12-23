# Figures

## Conceptual / method figures

| File | Label | Section |
|------|-------|---------|
| `CLTM_vector.pdf` (raster copy `CLTM.png`) | `fig:cltm` | §2 CLTM model |
| `fig_concept_pareto.png` | `fig:pareto_concept` | §2 Pareto dominance |
| `fig_concept_hv_igd.png` | `fig:hv_igd_concept` | §2 HV / IGD |
| **`framework.png`** | **`fig:framework`** | **§3 method overview (opening)** |
| `fig_concept_phases.png` | `fig:phases` | §3 phased search |
| `fig_concept_encoding.png` | `fig:encoding` | §3 encoding |

## Experimental section (Section 4)

| 类型 | 来源 | 论文 |
|------|------|------|
| **Table** | `matlab/experiment_results/<run>/summary_metrics.csv` | Table: HV / IGD / Archive ND |
| **Table** | `.../low_cost_envelope.csv` | Table: cap-wise envelope |
| **Figure** | `fig04_pareto_all_supplement.pdf` | Pareto scatter |

`fig02_metrics_dashboard` 不再用于正文；标量指标用表格呈现。

Each run from `main_experiment_v3.m` also saves `pareto_front.csv`, `recommended_seeds.csv`, and `experiment_meta.json`.
