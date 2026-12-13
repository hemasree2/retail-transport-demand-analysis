# Results Matrix — Irish Demand Forecasting

**5 algorithms × 3 datasets = 15 results.** Each cell = mean over 3 CV folds,
full-exogenous condition (G4). Lower is better.

## sMAPE (%)
| Algorithm | IE Retail Units | IE Retail Revenue € | Dublin Bikes |
|---|---|---|---|
| **SARIMAX** | 56.7 | 51.5 | 7.0 |
| **Prophet** | 69.5 | 66.3 | 98.5 |
| **XGBoost** | 55.8 | 52.6 | 9.6 |
| **LightGBM** | 67.9 | 62.2 | 8.8 |
| **Hybrid** | 56.9 | 50.7 | 6.6 |

## MAE (absolute units)
| Algorithm | IE Retail Units | IE Retail Revenue € | Dublin Bikes |
|---|---|---|---|
| **SARIMAX** | 275 | 429 | 444 |
| **Prophet** | 352 | 616 | 3621 |
| **XGBoost** | 288 | 481 | 573 |
| **LightGBM** | 327 | 554 | 560 |
| **Hybrid** | 282 | 430 | 419 |

## Exogenous-variable ablation — mean sMAPE (%) by feature group
(mean over the 5 models; lower = better; compare each group to **G0 none**)

| Dataset | G0 none | G1 promo | G2 holiday | G3 weather | G4 all |
|---|---|---|---|---|---|
| IE Retail Units | 61.2 | 61.6 | 61.5 | 59.0 | 61.4 |
| IE Retail Revenue € | 56.0 | 58.7 | 57.0 | 55.8 | 56.7 |
| Dublin Bikes | 24.1 | 24.1 | 19.0 | 23.0 | 26.1 |

- **Holidays** give the biggest single gain on Dublin Bikes demand.
- **Weather** helps modestly and consistently.
- The **Hybrid (SARIMAX+LightGBM)** is the most consistent top performer; **Prophet** is least robust.

Full per-fold numbers: `results/metrics_long.csv` · significance: `results/diebold_mariano.csv`.
