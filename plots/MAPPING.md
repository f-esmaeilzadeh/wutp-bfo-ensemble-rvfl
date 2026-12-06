# Mapping between paper elements and files in this repository

Files are named with the number the item carries in the manuscript, so a reader
can go from `Fig. 10` or `Table 8` in the paper straight to a file.

## Figures

| Paper | File |
|---|---|
| Fig. 1 - BFO diagram | not exported (drawn in the manuscript) |
| Fig. 2 - WUTP diagram | not exported (drawn in the manuscript) |
| Fig. 3 - classical RVFL architecture | not exported (drawn in the manuscript) |
| Fig. 4 - research workflow | not exported (drawn in the manuscript) |
| Fig. 5 - Ensemble RVFL architecture | not exported (drawn in the manuscript) |
| Fig. 6 - Balanced Accuracy bars | `plots/figures/figure6_BA_bar.png` |
| Fig. 7 - MCC bars | `plots/figures/figure7_MCC_bar.png` |
| Fig. 8 - BM bars | `plots/figures/figure8_BM_bar.png` |
| Fig. 9 - MK bars | `plots/figures/figure9_MK_bar.png` |
| Fig. 10 - total execution time | `plots/figures/figure10_RT_bar.png` |
| Fig. 10 sub-panel - phase breakdown | `plots/figures/figure10b_phase_breakdown.png` |
| Fig. 11 - SHAP 8-panel figure | `RESULTS/shap_plots_paper/figure11_SHAP_8panel.png` (and `.pdf`) |
| per-dataset plots behind Fig. 11 | `RESULTS/shap_plots_paper/<Dataset>_01_beeswarm.*`, `_02_bar.*`, `_03_dependence_*` |

Not part of the manuscript numbering, kept as supplementary material:

| Item | File |
|---|---|
| convergence curves | `plots/figures/supplementary/s_convergence_curves.png` |
| convergence overlay (Diabetic) | `plots/figures/supplementary/s_convergence_overlay_diabetic.png` |
| critical-difference diagram for Table 7 | `plots/figures/supplementary/s_critical_difference_diagram.png` |

## Tables

| Paper | File |
|---|---|
| Table 1 - related work | in manuscript only |
| Table 2 - dataset specifications | in manuscript only |
| Table 3 - dataset characteristics | in manuscript only |
| Table 4 - metaheuristic parameters | in manuscript only |
| Table 5 - BA / MCC / BM / MK / RT per dataset | `plots/tables/table5_BA.csv`, `table5_MCC.csv`, `table5_BM.csv`, `table5_MK.csv`, `table5_RT.csv`, `table5_summary.csv` |
| Table 6 - Wilcoxon signed-rank p-values | `plots/tables/table6_wilcoxon.csv` |
| Table 7 - Friedman summary | `plots/tables/table7_friedman_summary.csv` |
| Table 7b - average ranks per metric | `plots/tables/table7b_average_ranks.csv` |
| Table 8 - per-phase execution time | `plots/tables/table8_execution_time.csv` |
| Table 9 - selected feature subsets | `plots/tables/table9_selected_features.csv`, `table9_reduction_ratios.csv` |
| Table 10 - TOPSIS top-3 | `plots/tables/table10_topsis_top3.csv` |
| Table 11 - SHAP configuration per dataset | in manuscript only |
| Nemenyi pairwise comparison (not tabulated) | `plots/tables/s_nemenyi_pairwise.csv` |

## Naming differences inside the result files

`RESULTS_rerun/raw_results_local.json` and `RESULTS_rerun/summary2.json` use
internal keys, not the manuscript labels:

| Manuscript label | JSON key |
|---|---|
| `WUTP-BFO+EnsembleRVFL` (proposed) | `BFO+WUTP+EnsembleRVFL` |
| `BFO+EnsembleRVFL` | `BFO+EnsembleRVFL` |
| `WUTP+EnsembleRVFL` | `WUTP+EnsembleRVFL` |
| `MOGAHHO+TPOT` (AutoML baseline) | `MOGAHHO+TPOPT` |

Dataset keys in the JSON are `Breast Cancer`, `Cardiotocography`, `Dermatology`,
`Diabetic`, `Heart`, `Hepatitis`, `ILPD` and `Lymphography`; the CSV files in
`data/` keep their original UCI file names.
