"""
models.py
=========

Four forecasting models with a common fit/predict API used by the
matched-condition experiment.  Each model takes (a) the target series
``y_train``, (b) an exogenous matrix ``X_train`` (may be empty), and a
horizon ``h``, plus the test-side exogenous ``X_test``.

* SARIMAX (statsmodels) - statistical, classical with exogenous regressors
* Prophet (Meta)        - statistical, additive trend+seasonality+holidays
* XGBoost               - ML, gradient-boosted trees on lagged + exog feats
* LightGBM              - ML, lightweight gradient-boosted trees

Seed: 42 everywhere.
"""
from __future__ import annotations

import logging
import sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

DEVICE = "cpu"

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

SEED = 42


# ---------------------------------------------------------------------------
# common base

@dataclass
class Forecaster:
    name: str = "base"

    def fit_predict(self, y_train: pd.Series, X_train: pd.DataFrame,
                    X_test: pd.DataFrame, h: int) -> np.ndarray:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# SARIMAX

@dataclass
class SARIMAXModel(Forecaster):
    name: str = "SARIMAX"
    order: tuple = (1, 1, 1)
    seasonal_order: tuple = (0, 0, 1, 7)  # MA-only seasonal; faster yet still seasonal
    max_train: int = 730  # use last 2 years of history -- SARIMAX scaling is super-linear

    def fit_predict(self, y_train, X_train, X_test, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        # truncate training history for runtime
        if len(y_train) > self.max_train:
            y_train = y_train.iloc[-self.max_train:]
            if X_train is not None and len(X_train) > self.max_train:
                X_train = X_train.iloc[-self.max_train:]
        exog_tr = X_train if (X_train is not None and X_train.shape[1] > 0) else None
        exog_te = X_test if (X_test is not None and X_test.shape[1] > 0) else None
        try:
            mod = SARIMAX(y_train.values, exog=exog_tr.values if exog_tr is not None else None,
                          order=self.order, seasonal_order=self.seasonal_order,
                          enforce_stationarity=False, enforce_invertibility=False)
            res = mod.fit(disp=False, maxiter=25, method="lbfgs")
            fc = res.forecast(steps=h, exog=(exog_te.values if exog_te is not None else None))
            return np.asarray(fc).clip(min=0)
        except Exception as e:  # pragma: no cover
            logger.warning("SARIMAX failed: %s -- falling back to naive", e)
            return np.full(h, float(y_train.tail(7).mean()))


# ---------------------------------------------------------------------------
# Prophet

@dataclass
class ProphetModel(Forecaster):
    name: str = "Prophet"

    def fit_predict(self, y_train, X_train, X_test, h):
        from prophet import Prophet
        # Build the Prophet frame
        dates = y_train.index if isinstance(y_train.index, pd.DatetimeIndex) else None
        if dates is None:
            raise ValueError("Prophet requires a DatetimeIndex on y_train")
        df = pd.DataFrame({"ds": dates, "y": y_train.values})
        regressors = []
        if X_train is not None and X_train.shape[1] > 0:
            for c in X_train.columns:
                df[c] = X_train[c].values
                regressors.append(c)
        m = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                    daily_seasonality=False, uncertainty_samples=0)
        for c in regressors:
            m.add_regressor(c)
        try:
            m.fit(df)
        except Exception as e:
            logger.warning("Prophet fit failed: %s", e)
            return np.full(h, float(y_train.tail(7).mean()))
        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=h, freq="D")
        future = pd.DataFrame({"ds": future_dates})
        for c in regressors:
            future[c] = X_test[c].values
        try:
            pred = m.predict(future)["yhat"].values
        except Exception as e:
            logger.warning("Prophet predict failed: %s", e)
            return np.full(h, float(y_train.tail(7).mean()))
        return np.asarray(pred).clip(min=0)


# ---------------------------------------------------------------------------
# Gradient boosting wrappers

def _add_lag_features(y: pd.Series) -> pd.DataFrame:
    """Lag/rolling features used by both XGB and LGB."""
    out = pd.DataFrame(index=y.index)
    for L in [1, 7, 14, 28]:
        out[f"lag_{L}"] = y.shift(L)
    out["roll7"] = y.shift(1).rolling(7).mean()
    out["roll28"] = y.shift(1).rolling(28).mean()
    return out


def _date_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "dow": idx.dayofweek.astype(float),
        "month": idx.month.astype(float),
        "weekofyear": idx.isocalendar().week.astype(float).values,
        "is_weekend": (idx.dayofweek >= 5).astype(float),
    }, index=idx)


def _build_ml_dataset(y_train: pd.Series, X_train: pd.DataFrame,
                      X_test: pd.DataFrame, h: int):
    """Construct the supervised matrix.  We use direct multi-step via recursive
    forecasting (single-step trained, rolled forward)."""
    # build full y history (train) + date index for test
    train_idx = y_train.index
    test_idx = X_test.index if X_test is not None and len(X_test) else \
        pd.date_range(train_idx[-1] + pd.Timedelta(days=1), periods=h, freq="D")

    # full feature matrix on the train index
    feats = _date_features(train_idx)
    feats = pd.concat([feats, _add_lag_features(y_train)], axis=1)
    if X_train is not None and X_train.shape[1] > 0:
        feats = pd.concat([feats, X_train.reset_index(drop=True).set_index(train_idx)], axis=1)
    feats = feats.dropna()
    y_aligned = y_train.loc[feats.index]
    return feats, y_aligned, train_idx, test_idx


def _recursive_predict(model, y_train, X_train, X_test, h):
    """Roll predictions forward one step at a time."""
    train_idx = y_train.index
    test_idx = X_test.index
    history = y_train.copy()
    preds = []
    for i in range(h):
        d = test_idx[i]
        feats = _date_features(pd.DatetimeIndex([d]))
        feats = feats.iloc[0]
        # lag features computed from history
        lag_row = {}
        for L in [1, 7, 14, 28]:
            lag_row[f"lag_{L}"] = history.iloc[-L] if len(history) >= L else 0.0
        lag_row["roll7"] = history.tail(7).mean()
        lag_row["roll28"] = history.tail(28).mean()
        row = {**feats.to_dict(), **lag_row}
        if X_test is not None and X_test.shape[1] > 0:
            for c in X_test.columns:
                row[c] = float(X_test.iloc[i][c])
        x = pd.DataFrame([row])[model._feature_names]
        yhat = float(model.predict(x.values)[0])
        yhat = max(yhat, 0.0)
        preds.append(yhat)
        history.loc[d] = yhat
    return np.array(preds)


@dataclass
class XGBModel(Forecaster):
    name: str = "XGBoost"

    def fit_predict(self, y_train, X_train, X_test, h):
        from xgboost import XGBRegressor
        feats, y_aligned, _, _ = _build_ml_dataset(y_train, X_train, X_test, h)
        model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                             random_state=SEED, n_jobs=2, verbosity=0,
                             tree_method="hist")
        model.fit(feats.values, y_aligned.values)
        model._feature_names = list(feats.columns)
        return _recursive_predict(model, y_train, X_train, X_test, h)


@dataclass
class LGBModel(Forecaster):
    name: str = "LightGBM"

    def fit_predict(self, y_train, X_train, X_test, h):
        from lightgbm import LGBMRegressor
        feats, y_aligned, _, _ = _build_ml_dataset(y_train, X_train, X_test, h)
        model = LGBMRegressor(n_estimators=300, max_depth=-1, num_leaves=31,
                              learning_rate=0.05, random_state=SEED,
                              n_jobs=2, verbosity=-1)
        model.fit(feats.values, y_aligned.values)
        model._feature_names = list(feats.columns)
        return _recursive_predict(model, y_train, X_train, X_test, h)


# ---------------------------------------------------------------------------
# Hybrid: SARIMAX (structure) + LightGBM (residuals)

@dataclass
class HybridModel(Forecaster):
    """Stacked hybrid: SARIMAX captures trend/seasonality with exogenous
    regressors, LightGBM learns the residual structure the linear model
    leaves behind.  final = SARIMAX_forecast + LGB_residual_forecast."""
    name: str = "Hybrid"
    max_train: int = 730

    def fit_predict(self, y_train, X_train, X_test, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from lightgbm import LGBMRegressor
        yt = y_train
        Xtr = X_train
        if len(yt) > self.max_train:
            yt = yt.iloc[-self.max_train:]
            if Xtr is not None and Xtr.shape[0] > self.max_train:
                Xtr = Xtr.iloc[-self.max_train:]
        exog_tr = Xtr.values if (Xtr is not None and Xtr.shape[1] > 0) else None
        exog_te = X_test.values if (X_test is not None and X_test.shape[1] > 0) else None
        # 1) SARIMAX base + in-sample fitted values for residuals
        try:
            res = SARIMAX(yt.values, exog=exog_tr, order=(1, 1, 1),
                          seasonal_order=(0, 0, 1, 7),
                          enforce_stationarity=False,
                          enforce_invertibility=False).fit(
                              disp=False, maxiter=25, method="lbfgs")
            fitted = np.asarray(res.fittedvalues, dtype=float)
            base_fc = np.asarray(res.forecast(steps=h, exog=exog_te), dtype=float)
        except Exception as e:  # pragma: no cover
            logger.warning("Hybrid SARIMAX base failed: %s -- naive", e)
            return np.full(h, float(yt.tail(7).mean())).clip(min=0)
        # 2) LightGBM on the residual series
        resid = pd.Series(yt.values - fitted, index=yt.index)
        try:
            feats, r_al, _, _ = _build_ml_dataset(resid, Xtr, X_test, h)
            lgb = LGBMRegressor(n_estimators=300, max_depth=-1, num_leaves=31,
                                learning_rate=0.05, random_state=SEED,
                                n_jobs=2, verbosity=-1)
            lgb.fit(feats.values, r_al.values)
            lgb._feature_names = list(feats.columns)
            resid_fc = _recursive_predict(lgb, resid, Xtr, X_test, h)
        except Exception as e:  # pragma: no cover
            logger.warning("Hybrid LGB residual failed: %s", e)
            resid_fc = np.zeros(h)
        return np.clip(base_fc + resid_fc, 0, None)


# ---------------------------------------------------------------------------
# registry

MODEL_REGISTRY = {
    "SARIMAX": SARIMAXModel,
    "Prophet": ProphetModel,
    "XGBoost": XGBModel,
    "LightGBM": LGBModel,
    "Hybrid": HybridModel,
}


def get_model(name: str) -> Forecaster:
    return MODEL_REGISTRY[name]()


if __name__ == "__main__":
    import data_loader as dl
    from exogenous_features import build_exog
    panel, specs, wx = dl.load_all()
    sub = dl.get_series_df(panel, specs[0]).tail(400).reset_index(drop=True)
    sub["date"] = pd.to_datetime(sub["date"])
    y = pd.Series(sub["units"].values, index=pd.DatetimeIndex(sub["date"]))
    X = build_exog("G1_promo", sub, wx)
    X.index = y.index
    h = 28
    y_tr, X_tr = y.iloc[:-h], X.iloc[:-h]
    X_te = X.iloc[-h:]
    for name in MODEL_REGISTRY:
        m = get_model(name)
        yhat = m.fit_predict(y_tr, X_tr, X_te, h)
        print(name, "first5:", np.round(yhat[:5], 1), "MAE=", np.mean(np.abs(yhat - y.iloc[-h:].values)).round(2))
