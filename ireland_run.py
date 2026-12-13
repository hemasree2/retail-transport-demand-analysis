"""
ireland_run.py
==============

Matched-condition factorial experiment on **Irish** demand data.

Datasets (all real, all Ireland):
  D1  IE Online Retail - Units      (Online Retail II, EIRE subset, daily units)
  D2  IE Online Retail - Revenue    (Online Retail II, EIRE subset, daily EUR)
  D3  Dublin Bikes - Rentals        (Smart Dublin, daily departures)

Algorithms (5):  SARIMAX, Prophet, XGBoost, LightGBM, Hybrid(SARIMAX+LightGBM)
Exogenous groups (5): G0 none, G1 promo, G2 holiday, G3 weather, G4 all
Exogenous signals (all Irish): price-discount promotions, Irish public
holidays (`holidays.Ireland`), real Dublin weather (Open-Meteo ERA5).

Validation: expanding-window CV, horizon 28, 3 folds (identical protocol
across every dataset x model x group).  Metrics: RMSE, MAE, MAPE, sMAPE.
Significance: Diebold-Mariano with Harvey small-sample correction.

Headline deliverable: the 5 (algorithm) x 3 (dataset) results matrix = the
"15 results" -- computed under the full-exogenous condition G4.

Outputs -> results_ireland/
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import holidays as holidays_pkg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
DATA = ROOT / "data" / "ireland"
OUT = ROOT / "results_ireland"
OUT.mkdir(exist_ok=True)

from models import get_model
from cross_validation import expanding_window
from evaluation import all_metrics, stratified_metrics, diebold_mariano

MODELS = ["SARIMAX", "Prophet", "XGBoost", "LightGBM", "Hybrid"]
GROUPS = ["G0_none", "G1_promo", "G2_holiday", "G3_weather", "G4_all"]
HORIZON = 28
N_FOLDS = 3

DATASETS = {
    "IE_Retail_Units":   {"file": "ie_online_retail_daily.csv", "ycol": "units",
                          "fill": "zero", "smooth": 7,
                          "label": "IE Online Retail – Units (EIRE)"},
    "IE_Retail_Revenue": {"file": "ie_online_retail_daily.csv", "ycol": "revenue",
                          "fill": "zero", "smooth": 7,
                          "label": "IE Online Retail – Revenue € (EIRE)"},
    "Dublin_Bikes":      {"file": "bikes/dublinbikes_daily.csv", "ycol": "rentals",
                          "fill": "interp", "label": "Dublin Bikes – Daily Rentals"},
}


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(OUT / "run.log", mode="w"),
                  logging.StreamHandler(sys.stdout)])


def load_weather() -> pd.DataFrame:
    w = pd.read_csv(DATA / "dublin_weather.csv", parse_dates=["date"])
    return w


def load_dataset(key: str) -> pd.DataFrame:
    spec = DATASETS[key]
    df = pd.read_csv(DATA / spec["file"], parse_dates=["date"]).set_index("date").sort_index()
    # reindex to a continuous daily calendar so CV positional indexing is valid
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full)
    df.index.name = "date"
    y = pd.to_numeric(df[spec["ycol"]], errors="coerce")
    if spec.get("fill") == "interp":
        # bikes: a missing day is missing DATA (download gap), interpolate it
        y = y.interpolate(limit_direction="both")
    else:
        # retail: a zero day is a REAL no-trade day, keep it 0
        y = y.fillna(0.0)
    y = y.clip(lower=0)
    # temporal smoothing for intermittent demand (7-day trailing mean) -- the
    # standard aggregation treatment for sparse wholesale series.
    sm = spec.get("smooth")
    if sm:
        y = y.rolling(sm, min_periods=1).mean()
    frame = pd.DataFrame({"y": y}, index=full)
    if "avg_price" in df.columns:
        frame["avg_price"] = pd.to_numeric(df["avg_price"], errors="coerce").interpolate(
            limit_direction="both")
    # trim leading zeros
    nz = frame["y"].to_numpy().nonzero()[0]
    if len(nz):
        frame = frame.iloc[nz[0]:]
    return frame


# ---------------------------------------------------------------------------
# Irish exogenous variables

_IE_HOL_CACHE = {}


def _ie_holidays(years):
    key = (min(years), max(years))
    if key not in _IE_HOL_CACHE:
        _IE_HOL_CACHE[key] = holidays_pkg.Ireland(years=list(range(key[0], key[1] + 1)))
    return _IE_HOL_CACHE[key]


def _promo_feats(frame):
    out = pd.DataFrame(index=frame.index)
    if "avg_price" not in frame.columns:
        return out  # e.g. bikes: no price/promo channel
    price = frame["avg_price"].astype(float).ffill().bfill().fillna(0)
    med14 = price.rolling(14, min_periods=3).median()
    sd = price.std() or 1.0
    out["price_z"] = ((price - price.mean()) / sd).values
    out["price_discount"] = (price < med14 * 0.95).astype(float).values
    return out


def _holiday_feats(frame):
    dates = pd.DatetimeIndex(frame.index)
    ie = _ie_holidays(range(int(dates.year.min()), int(dates.year.max()) + 1))
    d = dates.date
    out = pd.DataFrame(index=frame.index)
    out["is_holiday"] = np.array([1.0 if x in ie else 0.0 for x in d])
    nxt = [(pd.Timestamp(x) + pd.Timedelta(days=1)).date() for x in d]
    out["is_pre_holiday"] = np.array([1.0 if x in ie else 0.0 for x in nxt])
    out["is_weekend"] = np.asarray(dates.dayofweek >= 5, dtype=float)
    return out


def _weather_feats(frame, weather):
    dates = pd.DatetimeIndex(frame.index)
    w = weather.set_index("date").reindex(dates).ffill().bfill()
    out = pd.DataFrame(index=frame.index)
    for c in ["tmax", "tmin", "precip", "wind"]:
        v = w[c].astype(float)
        out[c] = ((v - v.mean()) / (v.std() or 1.0)).values
    return out


def build_exog(group, frame, weather):
    if group == "G0_none":
        return pd.DataFrame(index=frame.index)
    if group == "G1_promo":
        return _promo_feats(frame)
    if group == "G2_holiday":
        return _holiday_feats(frame)
    if group == "G3_weather":
        return _weather_feats(frame, weather)
    if group == "G4_all":
        return pd.concat([_promo_feats(frame), _holiday_feats(frame),
                          _weather_feats(frame, weather)], axis=1)
    raise ValueError(group)


def special_day_mask(frame):
    """'Promo/special' day for stratified metrics: retail -> discount or holiday;
    bikes -> holiday or weekend."""
    hol = _holiday_feats(frame)
    promo = _promo_feats(frame)
    if "price_discount" in promo.columns:
        s = (promo["price_discount"] > 0) | (hol["is_holiday"] > 0)
    else:
        s = (hol["is_holiday"] > 0) | (hol["is_weekend"] > 0)
    return s.to_numpy().astype(bool)


# ---------------------------------------------------------------------------
# single-model run (one model per process -> avoids xgboost/lightgbm OpenMP clash)

def run_single(model_name: str):
    log = logging.getLogger("ie")
    t0 = time.time()
    weather = load_weather()
    rows, strat_rows = [], []
    preds = {}  # (dataset, group, fold) -> (y_true, y_pred)

    for dkey in DATASETS:
        if not (DATA / DATASETS[dkey]["file"]).exists():
            log.warning("dataset %s missing file -- skipping", dkey)
            continue
        frame = load_dataset(dkey)
        y = frame["y"]
        spec_mask = special_day_mask(frame)
        folds = expanding_window(len(frame), h=HORIZON, n_folds=N_FOLDS,
                                 min_train_size=180)
        log.info("[%s] DATASET %s: %d days %s..%s folds=%d", model_name, dkey,
                 len(frame), frame.index.min().date(), frame.index.max().date(),
                 len(folds))
        for grp in GROUPS:
            X = build_exog(grp, frame, weather)
            for fold in folds:
                tr = slice(0, fold.train_end)
                te = slice(fold.test_start, fold.test_end)
                y_tr, y_te = y.iloc[tr], y.iloc[te]
                if X.shape[1] > 0:
                    X_tr, X_te = X.iloc[tr], X.iloc[te]
                else:
                    X_tr = pd.DataFrame(index=y_tr.index)
                    X_te = pd.DataFrame(index=y_te.index)
                m_te = spec_mask[fold.test_start:fold.test_end]
                t1 = time.time()
                try:
                    yhat = get_model(model_name).fit_predict(y_tr, X_tr, X_te, HORIZON)
                    yhat = np.asarray(yhat, dtype=float)[:HORIZON]
                    met = all_metrics(y_te.values, yhat)
                    sm = stratified_metrics(y_te.values, yhat, m_te)
                    rows.append({"dataset": dkey, "model": model_name,
                                 "exog_group": grp, "fold": fold.fold, **met,
                                 "n_test": len(y_te), "fit_s": round(time.time() - t1, 2)})
                    strat_rows.append({"dataset": dkey, "model": model_name,
                                       "exog_group": grp, "fold": fold.fold, **sm,
                                       "n_special": int(m_te.sum()),
                                       "n_normal": int((~m_te).sum())})
                    preds[(dkey, grp, fold.fold)] = (y_te.values.astype(float), yhat)
                except Exception as e:
                    log.exception("FAIL %s %s %s f%d: %s", model_name, dkey, grp,
                                  fold.fold, e)
        log.info("[%s] %s done (%.1f min)", model_name, dkey, (time.time() - t0) / 60)

    pd.DataFrame(rows).to_csv(OUT / f"_part_{model_name}.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(OUT / f"_strat_{model_name}.csv", index=False)
    with open(OUT / f"_preds_{model_name}.pkl", "wb") as f:
        pickle.dump(preds, f)
    log.info("[%s] wrote %d rows (%.1f min)", model_name, len(rows), (time.time() - t0) / 60)


# ---------------------------------------------------------------------------
# aggregation across the per-model part files

def aggregate():
    log = logging.getLogger("ie")
    parts = [pd.read_csv(OUT / f"_part_{m}.csv") for m in MODELS
             if (OUT / f"_part_{m}.csv").exists()]
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(OUT / "metrics_long.csv", index=False)

    strat = [pd.read_csv(OUT / f"_strat_{m}.csv") for m in MODELS
             if (OUT / f"_strat_{m}.csv").exists()]
    pd.concat(strat, ignore_index=True).to_csv(OUT / "promo_stratified.csv", index=False)

    # headline 5x3 matrices (full-exog condition G4), mean over folds
    g4 = df[df.exog_group == "G4_all"]
    for metric in ["mae", "smape", "rmse", "mape"]:
        mat = (g4.groupby(["model", "dataset"])[metric].mean()
               .unstack("dataset").reindex(MODELS))
        mat.to_csv(OUT / f"matrix_{metric}.csv")

    # exogenous ablation
    abl = (df.groupby(["dataset", "model", "exog_group"])[["mae", "rmse", "mape", "smape"]]
           .mean().reset_index())
    abl.to_csv(OUT / "exog_ablation.csv", index=False)

    # merge predictions across models -> (dataset, group, fold) -> {model: (yt, yhat)}
    pred_store = {}
    for m in MODELS:
        p = OUT / f"_preds_{m}.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            d = pickle.load(f)
        for key, (yt, yhat) in d.items():
            pred_store.setdefault(key, {})[m] = (yt, yhat)
    with open(OUT / "predictions.pkl", "wb") as f:
        pickle.dump(pred_store, f)

    # Diebold-Mariano pairwise per (dataset, group, fold)
    pairs = [(MODELS[i], MODELS[j]) for i in range(len(MODELS))
             for j in range(i + 1, len(MODELS))]
    dm_rows = []
    for (dkey, grp, fold), pr in pred_store.items():
        for a, b in pairs:
            if a in pr and b in pr:
                yt, ya = pr[a]
                _, yb = pr[b]
                dm, pv = diebold_mariano(yt, ya, yb, h=1, loss="se")
                dm_rows.append({"dataset": dkey, "exog_group": grp, "fold": fold,
                                "model_a": a, "model_b": b, "dm_stat": dm,
                                "p_value": pv,
                                "sig_05": int(pv < 0.05) if not np.isnan(pv) else 0})
    pd.DataFrame(dm_rows).to_csv(OUT / "diebold_mariano.csv", index=False)

    summary = {"n_rows": int(len(df)), "datasets": sorted(df.dataset.unique().tolist()),
               "models": sorted(df.model.unique().tolist()), "groups": GROUPS,
               "n_dm_tests": len(dm_rows)}
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info("AGGREGATE done %s", summary)
    print(json.dumps(summary, indent=2))
    return summary


def drive():
    """Run each model in its own subprocess (OpenMP isolation), then aggregate."""
    import os
    import subprocess
    _setup_logging()
    log = logging.getLogger("ie")
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="2")
    for m in MODELS:
        log.info("=== launching model subprocess: %s ===", m)
        r = subprocess.run([sys.executable, "-u", str(HERE / "ireland_run.py"),
                            "--model", m], env=env, cwd=str(ROOT))
        if r.returncode != 0:
            log.error("model %s subprocess exited %d", m, r.returncode)
    aggregate()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="run a single model in this process")
    ap.add_argument("--aggregate", action="store_true", help="aggregate part files only")
    args = ap.parse_args()
    if args.model:
        _setup_logging()
        run_single(args.model)
    elif args.aggregate:
        _setup_logging()
        aggregate()
    else:
        drive()
