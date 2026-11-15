# An Interpretable Clinical Decision Support System Based on Hybrid WUTP-BFO Feature Selection and Ensemble RVFL

Reference implementation and experiment artifacts for the manuscript. The repository
contains the four notebooks used to produce every table and figure in the paper, the
eight benchmark datasets (unmodified CSV files), the raw result files, and the
generated plots and tables.

## Repository layout

| Path | Contents |
| --- | --- |
| `notebook-proposed-models.ipynb` | Main experiment: BFO/WUTP/other metaheuristics with Ensemble RVFL across the eight datasets |
| `notebook-baseline-tpopt.ipynb` | AutoML baseline comparison (TPOT) |
| `notebook-shap-analysis.ipynb` | SHAP interpretability analysis and per-dataset feature rankings |
| `analysis_notebook3.ipynb` | Statistical analysis (Friedman, Nemenyi, Wilcoxon), TOPSIS ranking, timing and reduction ratios |
| `data/` | The eight CSV files exactly as used by the code |
| `RESULTS/` | Raw JSON outputs of the notebooks |
| `RESULTS/shap_plots_paper/` | SHAP figures and ranking CSVs reported in the paper |
| `plots/` | Publication figures (`figures/`) and exported tables (`tables/`) |

## Datasets

All eight datasets are publicly available. Seven come from the UCI Machine Learning
Repository; the 768-record Pima Indians Diabetes file is taken from a public mirror of
the original data.

| Dataset | File | Source |
| --- | --- | --- |
| Diabetic (Pima) | `data/diabetes.csv` | https://github.com/plotly/datasets/blob/master/diabetes.csv |
| ILPD | `data/Indian Liver Patient Dataset (ILPD).csv` | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset |
| Dermatology | `data/Dermatology.csv` | https://archive.ics.uci.edu/dataset/33/dermatology |
| Breast Cancer Wisconsin (Original) | `data/Breast_Cancer_Wisconsin.csv` | https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original |
| Cardiotocography | `data/cardiotocography.csv` | https://archive.ics.uci.edu/dataset/193/cardiotocography |
| Hepatitis | `data/Hepatitis.csv` | https://archive.ics.uci.edu/dataset/46/hepatitis |
| Heart (Cleveland) | `data/heart_disease-1.csv` | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Lymphography | `data/lymphography-1.csv` | https://archive.ics.uci.edu/dataset/63/lymphography |

After listwise deletion of records containing missing values, the analysed sample sizes
are 768, 579, 358, 683, 2126, 80, 297, and 148 for Diabetic, ILPD, Dermatology,
Breast Cancer, Cardiotocography, Hepatitis, Heart, and Lymphography respectively.

## Dataset summary

| Dataset | Records | Predictors | Classes | Imbalance ratio |
| --- | --- | --- | --- | --- |
| Diabetic | 768 | 8 | 2 | 1.87 |
| ILPD | 579 | 10 | 2 | 2.51 |
| Dermatology | 358 | 34 | 6 | 5.55 |
| Breast Cancer | 683 | 9 | 2 | 1.86 |
| Cardiotocography | 2126 | 22 | 3 | 9.40 |
| Hepatitis | 80 | 19 | 2 | 5.15 |
| Heart | 297 | 13 | 2 | 1.17 |
| Lymphography | 148 | 18 | 4 | 40.50 |

The Breast Cancer data are the Wisconsin Original version (9 attributes, 699 raw
records), not the Wisconsin Diagnostic version. For Cardiotocography, `NSP` is the
class label and the remaining 22 columns (including `CLASS` and `Tendency`) are used as
inputs.

## Environment

```
pip install -r requirements.txt
```

The notebooks were developed with Python 3.10+ and were run on a single machine with
`numpy`, `pandas`, `scikit-learn`, `shap` and `torch`. Set the notebook configuration
cell so that `DATA_DIR` points to `data/` and `RESULTS_DIR` points to a writable
directory.

## Reproducing the results

1. Run `notebook-proposed-models.ipynb` to regenerate `RESULTS/raw_results_proposed.json`.
2. Run `notebook-baseline-tpopt.ipynb` to regenerate `RESULTS/raw_results_baseline.json`.
3. Run `analysis_notebook3.ipynb` to build the statistical tables and figures in `plots/`.
4. Run `notebook-shap-analysis.ipynb` to regenerate the SHAP plots and rankings.

Random seeds are fixed in the configuration cells of each notebook. Exact numerical
agreement requires the same library versions and the same hardware backend, because the
RVFL ensemble and the metaheuristics are stochastic.

## Licence

Released under the MIT Licence; see `LICENSE`. The datasets retain their original
licences and terms of use from their respective sources.
