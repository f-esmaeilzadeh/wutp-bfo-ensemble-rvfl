# SHAP Analysis Report — EnsembleRVFL

**Source JSON:** `RESULTS\raw_results_combined.json`
**Plots folder:** `RESULTS\shap_plots_paper`
**Datasets analyzed:** 8
**Date:** 2026-07-15 10:59:29

## Methodology

1. For each dataset, the best-performing EnsembleRVFL variant (by mean Test BA across 5 seeds) was selected.
2. The model was re-trained using the saved `sel_idx` (selected features) and `Params` (hyperparameters) from the JSON results.
3. The same double-standardization pipeline was applied (Standardize #1 train-only before FS, Standardize #2 train-only on selected features after FS).
4. SHAP values were computed with `shap.KernelExplainer` using 50 k-means background samples from the TRAIN set.
5. Up to 100 TEST samples were explained (with `nsamples=min(200, 2*n_features+1)`).
6. For **binary** classification, SHAP values for **class 1** (positive class) are reported.
7. For **multiclass**, the **mean absolute SHAP** across all classes is reported (feature-importance averaging).

## Per-Dataset Top Features

### Breast Cancer
- **Best method:** WUTP+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.9671
- **Test BA (saved):** 0.9671
- **Classes:** 2
- **Features selected by FS:** 3
- **Top 5 by mean |SHAP|:**
  1. **Uniformity_of_cell_shape** — |SHAP| = 0.1007 (51.9% of total)
  2. **Normal_nucleoli** — |SHAP| = 0.0557 (28.7% of total)
  3. **Marginal_adhesion** — |SHAP| = 0.0374 (19.3% of total)

### Cardiotocography
- **Best method:** WUTP+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.8323
- **Test BA (saved):** 0.8382
- **Classes:** 3
- **Features selected by FS:** 10
- **Top 5 by mean |SHAP|:**
  1. **AC** — |SHAP| = 0.0487 (25.9% of total)
  2. **Width** — |SHAP| = 0.0290 (15.4% of total)
  3. **ASTV** — |SHAP| = 0.0289 (15.4% of total)
  4. **Mean** — |SHAP| = 0.0212 (11.3% of total)
  5. **Min** — |SHAP| = 0.0198 (10.6% of total)

### Dermatology
- **Best method:** BFO+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 1.0000
- **Test BA (saved):** 1.0000
- **Classes:** 6
- **Features selected by FS:** 17
- **Top 5 by mean |SHAP|:**
  1. **thinning of the suprapapillary epidermis** — |SHAP| = 0.0158 (18.4% of total)
  2. **vacuolisation and damage of the basal layer** — |SHAP| = 0.0120 (14.1% of total)
  3. **fibrosis of the papillary dermis** — |SHAP| = 0.0098 (11.5% of total)
  4. **melanin incontinence** — |SHAP| = 0.0062 (7.3% of total)
  5. **spongiosis** — |SHAP| = 0.0062 (7.3% of total)

### Diabetic
- **Best method:** BFO+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.6135
- **Test BA (saved):** 0.6320
- **Classes:** 2
- **Features selected by FS:** 3
- **Top 5 by mean |SHAP|:**
  1. **BMI** — |SHAP| = 0.0659 (62.4% of total)
  2. **DiabetesPedigreeFunction** — |SHAP| = 0.0283 (26.8% of total)
  3. **SkinThickness** — |SHAP| = 0.0114 (10.8% of total)

### Heart
- **Best method:** BFO+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.8326
- **Test BA (saved):** 0.8147
- **Classes:** 2
- **Features selected by FS:** 6
- **Top 5 by mean |SHAP|:**
  1. **cp** — |SHAP| = 0.0707 (29.9% of total)
  2. **sex** — |SHAP| = 0.0610 (25.8% of total)
  3. **oldpeak** — |SHAP| = 0.0367 (15.5% of total)
  4. **slope** — |SHAP| = 0.0305 (12.9% of total)
  5. **chol** — |SHAP| = 0.0190 (8.0% of total)

### Hepatitis
- **Best method:** BFO+WUTP+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.9231
- **Test BA (saved):** 0.9231
- **Classes:** 2
- **Features selected by FS:** 6
- **Top 5 by mean |SHAP|:**
  1. **Protime** — |SHAP| = 0.0775 (28.8% of total)
  2. **Anorexia** — |SHAP| = 0.0642 (23.8% of total)
  3. **Bilirubin** — |SHAP| = 0.0564 (20.9% of total)
  4. **Sex** — |SHAP| = 0.0343 (12.7% of total)
  5. **Liver Big** — |SHAP| = 0.0191 (7.1% of total)

### ILPD
- **Best method:** BFO+WUTP+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.6743
- **Test BA (saved):** 0.6835
- **Classes:** 2
- **Features selected by FS:** 6
- **Top 5 by mean |SHAP|:**
  1. **Alkphos** — |SHAP| = 0.0327 (25.3% of total)
  2. **Sgpt** — |SHAP| = 0.0282 (21.9% of total)
  3. **DB** — |SHAP| = 0.0260 (20.2% of total)
  4. **Age** — |SHAP| = 0.0167 (13.0% of total)
  5. **Gender** — |SHAP| = 0.0162 (12.6% of total)

### Lymphography
- **Best method:** BFO+EnsembleRVFL
- **Seed:** 42
- **Test BA (re-trained):** 0.8350
- **Test BA (saved):** 0.8350
- **Classes:** 4
- **Features selected by FS:** 8
- **Top 5 by mean |SHAP|:**
  1. **exclusion of no** — |SHAP| = 0.0344 (34.9% of total)
  2. **bl. of lymph. c** — |SHAP| = 0.0172 (17.4% of total)
  3. **special forms** — |SHAP| = 0.0125 (12.7% of total)
  4. **changes in lym** — |SHAP| = 0.0083 (8.4% of total)
  5. **changes in node** — |SHAP| = 0.0074 (7.5% of total)

## Cross-Dataset Observations

Features appearing in top-5 across 8 datasets:
- **BMI**: 1 dataset(s) (12%)
- **DiabetesPedigreeFunction**: 1 dataset(s) (12%)
- **SkinThickness**: 1 dataset(s) (12%)
- **Alkphos**: 1 dataset(s) (12%)
- **Sgpt**: 1 dataset(s) (12%)
- **DB**: 1 dataset(s) (12%)
- **Age**: 1 dataset(s) (12%)
- **Gender**: 1 dataset(s) (12%)
- **thinning of the suprapapillary epidermis**: 1 dataset(s) (12%)
- **vacuolisation and damage of the basal layer**: 1 dataset(s) (12%)
- **fibrosis of the papillary dermis**: 1 dataset(s) (12%)
- **melanin incontinence**: 1 dataset(s) (12%)
- **spongiosis**: 1 dataset(s) (12%)
- **Uniformity_of_cell_shape**: 1 dataset(s) (12%)
- **Normal_nucleoli**: 1 dataset(s) (12%)

## Files Generated

All files in `RESULTS\shap_plots_paper/`:

Per dataset (8 datasets):
- `{dataset}_01_beeswarm.png/pdf` — SHAP summary (beeswarm/dot plot)
- `{dataset}_02_bar.png/pdf` — Feature importance (bar chart, mean |SHAP|)
- `{dataset}_03_dependence_rank1_{feature}.png/pdf` — Dependence plot for top-1 feature
- `{dataset}_03_dependence_rank2_{feature}.png/pdf` — Dependence plot for top-2 feature

Cross-dataset:
- `cross_dataset_top_features.png/pdf` — Bar chart of features appearing in top-5 across datasets
- `shap_feature_ranking.csv` — Full per-dataset feature ranking
- `shap_cross_dataset_features.csv` — Cross-dataset feature appearance counts
- `shap_analysis_report.md` — This report

## Interpretation Notes

- **Beeswarm plot**: each dot is one test sample. X-axis = SHAP value (impact on prediction). Color = feature value (red = high, blue = low). Features are sorted by importance (top = most important).
- **Bar plot**: mean absolute SHAP value per feature — a model-agnostic feature importance ranking.
- **Dependence plot**: shows how the SHAP value for a feature changes as the feature value changes. The color (if interaction_index=auto) shows the value of the feature with strongest interaction.
- A positive SHAP value pushes the prediction toward class 1 (binary) or higher class index (multiclass).
- A negative SHAP value pushes the prediction toward class 0 (binary) or lower class index (multiclass).
