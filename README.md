# Competitive influence maximization on directed multi-layer networks using a multi-objective improved grey wolf optimizer

MATLAB/C++ implementation, processed datasets, experiment runners, result archives, and manuscript sources for:

> **Lu Wang, Yufeng Wang, Chao Wang, and Zhengnan Zhang**  
> *Competitive influence maximization on directed multi-layer networks using a multi-objective improved grey wolf optimizer*

## Latest code, results, and manuscript

The current code, reference fronts, result archives, summary tables, manuscript, and supplementary material are in [`latest/`](latest/). Its contents and reproduction steps are described in [`latest/README.md`](latest/README.md).

```text
latest/
├── dataset/                                  CKM-Peoria edge list
├── matlab/                                   diffusion kernels, baseline implementations, and processed networks
└── MO_IGWO_Project/Revised/
    ├── Code/                                 MO-IGWO, experiment runners, aggregation scripts
    ├── Results/                              run-level archives, including main benchmark, reference fronts, negative-seed robustness, trace ablation, budget sensitivity, threshold sensitivity, and layer-weight sensitivity
    ├── Tables/                               summary tables
    └── Manuscript/                           LaTeX source, bibliography, figures, highlights, graphical abstract, and compiled PDF
```

The manuscript source is `latest/MO_IGWO_Project/Revised/Manuscript/main.tex`, and the compiled manuscript is `latest/MO_IGWO_Project/Revised/Manuscript/build/main.pdf`.

The directories `matlab/`, `figures/`, and `dataset/` at the repository root contain the earlier implementation and earlier result archives. They are retained for reference. The results reported in the current manuscript come from `latest/`.

## Earlier implementation

The following sections describe the earlier implementation stored at the repository root.

---

## Repository Structure

```text
.
├── dataset/
│   └── CKM_Peoria_Multiplex_Social/   # Real asymmetric directed diffusion multiplex (N=117, L=3)
├── figures/                           # Vector PDF figures (1:1 print scale, Times New Roman) + framework script
├── matlab/
│   ├── algorithms/                    # MO_IGWO_v4, NSGA2, MOPSO, MOGWO_Standard, MOEAD, CentralityBaselineArchive
│   ├── dataset/                       # 9 benchmark .mat instances (Dolphins..Plasmodium)
│   ├── experiment_results/
│   │   ├── v4_full/                   # Main 9-instance 30-run benchmark, ablation, sensitivity, robustness (filtered to 5 reported MO algorithms)
│   │   └── v4_rev2/                   # Matched-budget cutoff, DirER200/DirBA200, layer-weight sensitivity, CKM-Peoria 30-run & full suite
│   ├── models/                        # CLTM C++ MEX engine (cltm_mc_trace_mex.cpp/.mexw64) & MATLAB reference
│   ├── utils/                         # 16 required helper functions
│   ├── run_v4_full_experiments.m      # Main 30-run benchmark, ablation, sensitivity, robustness runner
│   ├── run_v4_rev2_supplements.m      # Cutoff, DirER200/DirBA200, and layer-weight sensitivity runner
│   ├── run_ckm_case_study.m           # CKM-Peoria 30-run full case study (exports fronts & centralities)
│   ├── run_ckm_full_suite.m           # CKM-Peoria ablation, sensitivity, robustness, layer-weight runner
│   ├── build_paper_v4_5alg.py         # Summary statistics & Pareto plots for the 9-instance benchmark
│   ├── plot_ckm_case_study.py         # CKM-Peoria 30-run summary, Pareto plot, and top-10 node table
│   └── update_ckm_figures_and_tables.py # Regenerates ablation & sensitivity figures across the 4 directed multiplexes
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Requirements

- **MATLAB** R2024a (or compatible recent version with a C++ compiler if recompiling the MEX file on non-Windows platforms). A precompiled Windows 64-bit binary (`cltm_mc_trace_mex.mexw64`) is included.
- **Python** 3.10+ for reproducing figures and summary tables:
  ```bash
  pip install -r requirements.txt
  ```

---

## Reproducing the Experiments

1. **(Optional, Linux/macOS or custom compiler)** Compile the CLTM C++ MEX kernel inside MATLAB:
   ```matlab
   cd('matlab/models');
   compile_cltm_trace_mex;
   cd('..');
   ```

2. **Re-run MATLAB experiments** (all runners are resume-safe per run; remove existing files in `matlab/experiment_results/` to recompute from scratch):
   ```matlab
   cd('matlab');
   % Main 9-instance 30-run benchmark + ablation + sensitivity + robustness
   run_v4_full_experiments('all');

   % Supplementary checks (matched-budget cutoff, DirER200/DirBA200, layer weights)
   run_v4_rev2_supplements('all');

   % CKM-Peoria 30-run flagship case study & 10-run ablation/sensitivity/robustness/weights
   run_ckm_case_study(30);
   run_ckm_full_suite();
   ```
   *Note on CKM-Peoria orientation:* Because raw Coleman–Katz–Menzel survey records encode peer nominations (at most three per physician), the runners reverse each nomination arc so that influence flows from the nominated advisor/discussant/friend to the nominating physician.

3. **Regenerate figures and summary tables** from the archived CSVs:
   ```bash
   python figures/plot_framework_vector.py
   python matlab/plot_ckm_case_study.py
   python matlab/update_ckm_figures_and_tables.py
   ```

---

## Dataset Attribution

All empirical datasets are redistributed strictly for academic reproducibility from their public releases:
- **Dolphins** (Lusseau et al., 2003) and **NetScience** (Newman, 2006) via Network Repository (Rossi & Ahmed, 2015).
- **CS-Aarhus** (Magnani et al., 2013), **Oryctolagus**, ***C. elegans*** (Chen et al., 2006), and **Plasmodium** (De Domenico et al., 2015) via MuxViz / BioGRID (Stark et al., 2006).
- **CKM-Peoria** (Coleman, Katz, & Menzel, 1966) via `manynet` (`ison_physicians$Peoria`).
