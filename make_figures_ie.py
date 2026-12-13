"""
make_figures_ie.py
==================
Publication-quality figures for the Irish demand-forecasting experiment.
Reads results_ireland/*.csv and writes images_ireland/*.png.
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_ireland"
IMG = ROOT / "images_ireland"
IMG.mkdir(exist_ok=True)

MODELS = ["SARIMAX", "Prophet", "XGBoost", "LightGBM", "Hybrid"]
GROUPS = ["G0_none", "G1_promo", "G2_holiday", "G3_weather", "G4_all"]
GROUP_LABEL = {"G0_none": "G0 none", "G1_promo": "G1 promo", "G2_holiday": "G2 holiday",
               "G3_weather": "G3 weather", "G4_all": "G4 all"}
DS_LABEL = {"IE_Retail_Units": "IE Retail\nUnits", "IE_Retail_Revenue": "IE Retail\nRevenue €",
            "Dublin_Bikes": "Dublin\nBikes"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def _datasets(df):
    return [d for d in ["IE_Retail_Units", "IE_Retail_Revenue", "Dublin_Bikes"]
            if d in df.dataset.unique()]


def fig_matrix(metric="smape"):
    """Headline 5x3 results matrix as a heatmap (full-exog condition)."""
    mat = pd.read_csv(RES / f"matrix_{metric}.csv", index_col=0).reindex(MODELS)
    dss = list(mat.columns)
    M = mat.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.7 * len(dss) + 2.5, 0.7 * len(MODELS) + 2))
    im = ax.imshow(M, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(dss)))
    ax.set_xticklabels([DS_LABEL.get(d, d) for d in dss])
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    for i in range(len(MODELS)):
        for j in range(len(dss)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                    color="black", fontsize=10, fontweight="bold")
    ax.set_title(f"Results matrix — {metric.upper()} (lower = better)\n"
                 f"5 algorithms × {len(dss)} datasets, full-exogenous condition (G4)",
                 fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label=metric.upper())
    fig.tight_layout()
    fig.savefig(IMG / f"fig_matrix_{metric}.png", bbox_inches="tight")
    plt.close(fig)


def fig_exog_ablation(metric="smape"):
    """Marginal value of each exogenous group, per dataset (mean over models)."""
    abl = pd.read_csv(RES / "exog_ablation.csv")
    dss = _datasets(abl)
    fig, axes = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 3.6), sharey=False)
    if len(dss) == 1:
        axes = [axes]
    for ax, d in zip(axes, dss):
        sub = abl[abl.dataset == d].groupby("exog_group")[metric].mean().reindex(GROUPS)
        colors = ["#888"] + ["#4C9EEB"] * 3 + ["#2E7D32"]
        ax.bar([GROUP_LABEL[g] for g in GROUPS], sub.values, color=colors)
        ax.set_title(DS_LABEL.get(d, d).replace("\n", " "), fontsize=10)
        ax.set_ylabel(metric.upper())
        ax.tick_params(axis="x", rotation=35)
        base = sub["G0_none"]
        for i, g in enumerate(GROUPS):
            ax.text(i, sub[g], f"{sub[g]:.0f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(base, color="#888", ls="--", lw=0.8)
    fig.suptitle(f"Marginal value of exogenous variables — {metric.upper()} "
                 f"(mean over 5 models, lower = better)", fontsize=11)
    fig.tight_layout()
    fig.savefig(IMG / "fig_exog_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig_model_ranking(metric="smape"):
    df = pd.read_csv(RES / "metrics_long.csv")
    g4 = df[df.exog_group == "G4_all"]
    rank = g4.groupby("model")[metric].mean().reindex(MODELS).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    colors = ["#2E7D32" if m == rank.index[0] else "#4C9EEB" for m in rank.index]
    ax.barh(rank.index, rank.values, color=colors)
    for i, v in enumerate(rank.values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=9)
    ax.set_xlabel(f"mean {metric.upper()} across datasets (G4)")
    ax.set_title("Overall algorithm ranking (lower = better)", fontsize=11)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(IMG / "fig_model_ranking.png", bbox_inches="tight")
    plt.close(fig)


def fig_forecast_vs_actual():
    """Actual vs predicted (last fold) for the best G4 model on each dataset."""
    with open(RES / "predictions.pkl", "rb") as f:
        preds = pickle.load(f)
    df = pd.read_csv(RES / "metrics_long.csv")
    dss = _datasets(df)
    fig, axes = plt.subplots(len(dss), 1, figsize=(9, 2.6 * len(dss)))
    if len(dss) == 1:
        axes = [axes]
    for ax, d in zip(axes, dss):
        sub = df[(df.dataset == d) & (df.exog_group == "G4_all")]
        best = sub.groupby("model")["smape"].mean().idxmin()
        folds = sorted({k[2] for k in preds if k[0] == d})
        if not folds:
            continue
        fold = folds[-1]
        key = (d, "G4_all", fold)
        if key not in preds or best not in preds[key]:
            continue
        yt, yh = preds[key][best]
        x = range(len(yt))
        ax.plot(x, yt, color="#222", lw=1.8, label="actual")
        ax.plot(x, yh, color="#D32F2F", lw=1.8, ls="--", label=f"{best} (G4)")
        ax.set_title(f"{DS_LABEL.get(d, d).replace(chr(10), ' ')} — best model: {best} "
                     f"(28-day test, fold {fold})", fontsize=10)
        ax.set_xlabel("forecast day")
        ax.set_ylabel("demand")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "fig_forecast_vs_actual.png", bbox_inches="tight")
    plt.close(fig)


def fig_promo_stratified(metric="smape"):
    """Error on special (promo/holiday) days vs normal days, per model."""
    ps = pd.read_csv(RES / "promo_stratified.csv")
    sp, no = f"promo_{metric}", f"nonpromo_{metric}"
    if sp not in ps.columns or no not in ps.columns:
        return
    g = ps[ps.exog_group == "G4_all"].groupby("model")[[sp, no]].mean().reindex(MODELS)
    x = np.arange(len(MODELS)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - w / 2, g[sp].values, w, label="special days (promo/holiday)", color="#D32F2F")
    ax.bar(x + w / 2, g[no].values, w, label="normal days", color="#4C9EEB")
    ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=20)
    ax.set_ylabel(metric.upper())
    ax.set_title("Accuracy on special days vs normal days (G4)", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "fig_promo_stratified.png", bbox_inches="tight")
    plt.close(fig)


def fig_dm(metric=None):
    """Diebold-Mariano: share of comparisons where row model significantly
    beats column model (p<0.05, lower error)."""
    dm = pd.read_csv(RES / "diebold_mariano.csv")
    win = pd.DataFrame(0.0, index=MODELS, columns=MODELS)
    cnt = pd.DataFrame(0.0, index=MODELS, columns=MODELS)
    for _, r in dm.iterrows():
        a, b = r.model_a, r.model_b
        if a not in MODELS or b not in MODELS:
            continue
        cnt.loc[a, b] += 1; cnt.loc[b, a] += 1
        if r.sig_05 == 1:
            # dm_stat<0 => model_a lower loss (better)
            if r.dm_stat < 0:
                win.loc[a, b] += 1
            else:
                win.loc[b, a] += 1
    frac = (win / cnt.replace(0, np.nan)) * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(frac.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=30)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS)
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            v = frac.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                        color="black" if v < 60 else "white", fontsize=9)
    ax.set_title("Diebold–Mariano: % of cases row beats column\n(p<0.05, Harvey-corrected)",
                 fontsize=10)
    ax.set_ylabel("row model"); ax.set_xlabel("vs column model")
    fig.colorbar(im, ax=ax, shrink=0.8, label="% significant wins")
    fig.tight_layout()
    fig.savefig(IMG / "fig_dm_significance.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_matrix("smape"); fig_matrix("mae")
    fig_exog_ablation("smape")
    fig_model_ranking("smape")
    fig_forecast_vs_actual()
    fig_promo_stratified("smape")
    fig_dm()
    print("figures written to", IMG)


if __name__ == "__main__":
    main()
