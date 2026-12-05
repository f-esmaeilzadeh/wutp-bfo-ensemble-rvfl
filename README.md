# WUTP-BFO + EnsembleRVFL — reproducibility package

Code, data and result files for the paper:

> An Explainable Hybrid Feature Selection and Ensemble Learning Framework for
> Medical Classification Using WUTP-BFO and RVFL

## Repository layout

| Path | Contents |
|---|---|
| `rerun_local.py` | Driver script that runs the full experimental pipeline end to end. |
| `rerun_shap.py` | Driver script for the SHAP interpretability layer (Table 11, Figure 11). |
| `notebook-proposed-models.ipynb` | Core implementation: WUTP, the BFO wrapper, EnsembleRVFL, the classifiers, the metrics and the `run_one` driver. Imported by `rerun_local.py`. |
| `notebook-baseline-tpopt.ipynb` | MOGAHHO + TPOT AutoML baseline. |
| `notebook-shap-analysis.ipynb` | SHAP analysis notebook. |
| `analysis_notebook3.ipynb` | Statistical analysis and plotting. |
| `data/` | The eight public UCI datasets used in the study (CSV). |
| `RESULTS_rerun/` | Output of `rerun_local.py`: `raw_results_local.json` (125 records) and `summary2.json` (aggregated means, Friedman and Wilcoxon tests). |
| `RESULTS_rerun_shap/` | Output of `rerun_shap.py`: `shap_rho_summary.json` and the eight-panel figure. |
| `RESULTS/` | Result dumps and the figure set in `shap_plots_paper/`. |
| `plots/` | Manuscript figures (`figures/`) and per-table CSV exports (`tables/`), named after the number each item carries in the paper. Unnumbered material is in `figures/supplementary/` and `tables/s_*.csv`. |
| `plots/MAPPING.md` | Maps every `Fig. N` and `Table N` in the manuscript to the file that backs it. |

## Environment

Python 3.11+ with the packages pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Reference versions: numpy 2.3.3, scikit-learn 1.7.2, scipy 1.16.2,
shap 0.54.1, tpot 1.1.0, torch 2.12.0 (CPU).

## Running the pipeline

```bash
python rerun_local.py
python rerun_shap.py
```

`rerun_local.py` writes `RESULTS_rerun/raw_results_local.json` next to itself and
is resumable: records already present in the file are skipped. Selected runs:

```bash
python rerun_local.py --datasets Cardiotocography,Heart --seeds 42,123
python rerun_local.py --no-tpot
```

Both scripts expect the notebooks and `data/` in the same directory, which is how
this repository is laid out.

Runtime is dominated by the TPOT baseline, at roughly five minutes per dataset
per seed. The three metaheuristic variants complete in well under a minute per
dataset per seed.

## Experimental configuration

The settings used in the reported experiments:

- `maxiter = 15`, population size 20, elimination-dispersal interval `Red = 5`,
  so elimination-dispersal fires at iterations 5, 10 and 15.
- Five random seeds: 42, 123, 456, 789 and 1011.
- `WUTP-BFO+EnsembleRVFL` is stored in the result files under the key
  `BFO+WUTP+EnsembleRVFL`; `MOGAHHO+TPOT` is stored under `MOGAHHO+TPOPT`.
  Table and figure columns use the paper labels.
- Cardiotocography uses 21 features. The `CLASS` column in the raw file is a
  duplicate of the target and is excluded from the design matrix.
- SHAP: `KernelExplainer` with a 50-point background subsample drawn from the
  training partition (`numpy.random.default_rng(42)`), up to 100 explained test
  instances, `nsamples = 200`. Each Table 11 model is rebuilt from its saved
  `sel_idx` and `Params`, retrained, and checked against the saved balanced
  accuracy before explanations are computed.

## Determinism

All random seeds are fixed in code. Thread-level non-determinism in the linear
algebra backend can shift the third decimal place, so a fresh run should
reproduce the same ordering of methods and the same significance structure
rather than bit-identical scores.

## Data

All eight datasets are public and redistributed here under their original UCI
Machine Learning Repository terms (CC BY 4.0): Breast Cancer Wisconsin
(Diagnostic), Cardiotocography, Dermatology, Pima Indians Diabetes, Heart
Disease (Cleveland), Hepatitis, Indian Liver Patient Dataset and Lymphography.

## License

Code released under the MIT License. Datasets retain their original UCI terms.
