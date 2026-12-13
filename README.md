# Integrating Exogenous Variables for Enhanced Retail Demand Forecasting — Irish Data

**Challa Hemasree · MSc Data Analytics · National College of Ireland**
Week-1 progress package: full implementation + the requested 15-result matrix.

This package delivers what was asked: **every algorithm run on every dataset**
(5 algorithms × 3 datasets = **15 results**), a **results matrix**, **graphs,
charts and tables**, and a **written report** — all on real **Irish** data, all
reproducible. No result is hand-entered; everything is produced by the code here.

## What's inside
| Folder | Contents |
|---|---|
| `Hema_Week1_Ireland_Results_Report.docx` | The full report (read this first) — tables, 7 figures, findings, honest limitations, next steps. |
| `results/RESULTS_MATRIX.md` | Quick-look of the 15-result matrix (sMAPE + MAE) and the exogenous ablation. |
| `results/` | All raw outputs: per-fold metrics, the four metric matrices, exogenous ablation, Diebold–Mariano tests, promo stratification. |
| `figures/` | All 7 publication-quality charts (PNG). |
| `code/` | The runnable pipeline (see below). |
| `data/` | The processed daily Irish series (see `DATA_SOURCES.md` for the raw sources). |

## The 5 algorithms
SARIMAX · Prophet · XGBoost · LightGBM · Hybrid (SARIMAX + LightGBM residual model).

## The 3 Irish datasets
1. **IE Online Retail – Units** — Online Retail II (UCI), EIRE customers, daily units.
2. **IE Online Retail – Revenue €** — same source, daily revenue.
3. **Dublin Bikes – Rentals** — Smart Dublin open data, daily rentals.

Exogenous signals (all Irish): promotion price-discounts, Irish public holidays
(`holidays.Ireland`), real Dublin weather (Open-Meteo reanalysis).

## Method
Matched-condition factorial: 5 models × 5 exogenous groups (G0 none / G1 promo /
G2 holiday / G3 weather / G4 all) × 3 datasets, with an **identical** expanding-
window cross-validation (28-day horizon, 3 folds). Metrics: MAE, RMSE, MAPE,
sMAPE. Significance: Diebold–Mariano with Harvey small-sample correction.

## Headline findings
- On dense demand (Dublin Bikes) the **Hybrid** reaches **6.6% sMAPE**; on the
  harder intermittent retail series sMAPE is ~50–70%.
- **Hybrid** is the most consistent top model; **Prophet** is the least robust.
- **Irish holidays** strongly improve bike-demand accuracy; **weather** helps
  modestly across datasets — the dataset-dependent marginal value of exogenous
  variables is the dissertation's core question.

## Reproduce from scratch
```bash
pip install pandas numpy statsmodels xgboost lightgbm prophet holidays openpyxl matplotlib scipy python-docx
export KMP_DUPLICATE_LIB_OK=TRUE          # macOS OpenMP (xgboost+lightgbm) safety
python3 code/build_ireland_data.py        # build retail series + Dublin weather
python3 code/fetch_bikes_ie.py            # assemble Dublin Bikes daily series
python3 code/ireland_run.py               # 5 models × 3 datasets -> results_ireland/
python3 code/make_figures_ie.py           # charts
python3 code/build_report_ie.py           # rebuild the DOCX report
```
Each algorithm runs in its own process so XGBoost and LightGBM never share an
OpenMP runtime (avoids a macOS segfault).

## Honest status
The data, code, results and figures are all real and reproducible. Known limits
(documented in the report): the EIRE retail subset is small/intermittent and is
7-day smoothed to be forecastable; Prophet destabilises on the short bike series;
the bike series currently spans ~12 months. Next steps: extend the bike series,
add the CSO Retail Sales Index, feature selection, and hyper-parameter tuning.
