# MO-IGWO implementation and result archives

This archive contains the implementation, reference fronts, result archives, summary tables, and manuscript sources for

> Competitive influence maximization on directed multi-layer networks using a multi-objective improved grey wolf optimizer

The code is distributed under the MIT license in `LICENSE`. Dataset files retain the licenses of their public sources, which are included where the source distribution provides them.

## Contents

```text
dataset/CKM_Peoria_Multiplex_Social/        CKM-Peoria edge list
matlab/dataset/                             processed adjacency files for the other networks
matlab/models, matlab/algorithms, matlab/utils
                                            diffusion kernels and baseline implementations used by the code
MO_IGWO_Project/Revised/Code/               MO-IGWO, experiment runners, aggregation scripts
MO_IGWO_Project/Revised/Results/            run-level MAT archives
MO_IGWO_Project/Revised/Tables/             summary tables in CSV format
MO_IGWO_Project/Revised/Manuscript/         LaTeX source, bibliography, figures, and compiled PDF
MO-IGWO-Supplementary-Material.pdf          supplementary tables S1 and S2
MO_IGWO_Project/Revised/Logs/               experiment logs
```

Result directories:

- `Results/main_benchmark`: main benchmark
- `Results/reference_fronts`: empirical reference fronts
- `Results/negative_seed_robustness`: negative-seed robustness
- `Results/trace_ablation`: trace-guidance ablation
- `Results/anytime_budget`: anytime convergence and budget sensitivity
- `Results/threshold_sensitivity`: threshold-distribution sensitivity
- `Results/layer_weight_sensitivity`: equal and inverse-square-root layer weights

The square-root layer-weight results are the archives in `Results/anytime_budget/<network>/B2000`.

## Requirements

- MATLAB R2024a. The Windows 64-bit MEX files are included. On another platform, recompile `matlab/models/cltm_mc_trace_mex.cpp` and `MO_IGWO_Project/Revised/Code/diffusion/cltm_mc_trace_thr_mex.cpp`.
- Python 3.10 or later with numpy, scipy, pandas, and matplotlib for aggregation and figures.
- A TeX distribution with `elsarticle` for the manuscript.

## Running

Source files locate the archive from their own location, so the archive can be extracted to any directory. Keep the directory structure unchanged.

In MATLAB:

```matlab
addpath('MO_IGWO_Project/Revised/Code/main')
run_stage10_layer_weight_sensitivity
```

Runners skip completed result files with the same budget. Aggregation scripts are in `MO_IGWO_Project/Revised/Code/main`.

Compile the manuscript from `MO_IGWO_Project/Revised/Manuscript`:

```text
latexmk -pdf main.tex
```

## Supplementary tables

`MO-IGWO-Supplementary-Material.pdf` contains Supplementary Table S1, the auxiliary indicators on ten networks, and Supplementary Table S2, the comparison of deployment cost based on layer arcs with the out-degree of the support of the effective matrix. Its LaTeX source is `MO-IGWO-Supplementary-Material.tex`.

Compile the supplementary material from the archive root:

```text
latexmk -pdf MO-IGWO-Supplementary-Material.tex
```
