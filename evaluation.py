"""
evaluation.py
=============

Forecast accuracy metrics (RMSE, MAE, MAPE, sMAPE) and the
Diebold-Mariano (DM) test for pairwise comparison of two forecast
error series.  Implementation follows Diebold & Mariano (1995) with
Harvey, Leybourne & Newbold (1997) small-sample correction.
"""
from __future__ import annotations

import sys
from typing import Iterable, Tuple

import numpy as np
from scipy import stats

DEVICE = "cpu"


# ---------------------------------------------------------------------------
# point-forecast metrics

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """MAPE with a small epsilon to avoid div-by-zero on quiet days."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) > eps, np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom < eps, eps, denom)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return dict(rmse=rmse(y_true, y_pred), mae=mae(y_true, y_pred),
                mape=mape(y_true, y_pred), smape=smape(y_true, y_pred))


# ---------------------------------------------------------------------------
# Diebold-Mariano test

def diebold_mariano(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray,
                    h: int = 1, loss: str = "se") -> Tuple[float, float]:
    """DM test with Harvey small-sample correction.

    Returns (DM-statistic, two-sided p-value).  H0: equal predictive accuracy.
    """
    y_true = np.asarray(y_true, dtype=float)
    e1 = y_true - np.asarray(y_pred1, dtype=float)
    e2 = y_true - np.asarray(y_pred2, dtype=float)
    if loss == "se":
        d = e1 ** 2 - e2 ** 2
    elif loss == "ae":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(loss)
    n = len(d)
    if n < 4:
        return (np.nan, np.nan)
    d_mean = float(np.mean(d))
    # long-run variance estimator (Newey-West truncation lag = h-1)
    gamma0 = float(np.var(d, ddof=0))
    s = gamma0
    for k in range(1, h):
        cov = float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
        s += 2.0 * cov
    if s <= 0:
        return (np.nan, np.nan)
    dm = d_mean / np.sqrt(s / n)
    # Harvey correction
    harvey = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_h = dm * harvey
    # two-sided t-distribution p-value with n-1 dof
    p = 2.0 * (1.0 - stats.t.cdf(np.abs(dm_h), df=n - 1))
    return (float(dm_h), float(p))


def stratified_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        is_promo: np.ndarray) -> dict:
    """Return metrics computed separately for promo vs non-promo periods."""
    out = {}
    for label, mask in [("promo", is_promo.astype(bool)),
                         ("nonpromo", ~is_promo.astype(bool))]:
        if mask.sum() == 0:
            continue
        m = all_metrics(y_true[mask], y_pred[mask])
        for k, v in m.items():
            out[f"{label}_{k}"] = v
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y = rng.normal(100, 10, 100)
    p1 = y + rng.normal(0, 5, 100)
    p2 = y + rng.normal(0, 8, 100)
    print(all_metrics(y, p1))
    print(all_metrics(y, p2))
    print("DM:", diebold_mariano(y, p1, p2, h=28))
