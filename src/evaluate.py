"""Бағалау: метрикалар, хронологиялық бөлу, графиктер."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C


def mae(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def chronological_split(feat: pd.DataFrame):
    """Күндер бойынша 70/15/15 бөлу. Араластыру жоқ — болашақ деректер train-ге кірмейді."""
    dates = np.sort(feat["Date"].unique())
    n = len(dates)
    i1 = int(n * C.TRAIN_FRAC)
    i2 = int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
    tr, va, te = dates[:i1], dates[i1:i2], dates[i2:]
    parts = (
        feat[feat["Date"].isin(tr)],
        feat[feat["Date"].isin(va)],
        feat[feat["Date"].isin(te)],
    )
    info = {
        "train": {"weeks": int(len(tr)), "rows": int(len(parts[0])),
                  "from": str(pd.Timestamp(tr[0]).date()), "to": str(pd.Timestamp(tr[-1]).date())},
        "validation": {"weeks": int(len(va)), "rows": int(len(parts[1])),
                       "from": str(pd.Timestamp(va[0]).date()), "to": str(pd.Timestamp(va[-1]).date())},
        "test": {"weeks": int(len(te)), "rows": int(len(parts[2])),
                 "from": str(pd.Timestamp(te[0]).date()), "to": str(pd.Timestamp(te[-1]).date())},
    }
    return (*parts, info)


# ---------------------------------------------------------------- графиктер
def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=130)
    plt.close(fig)


def plot_price_trends(clean: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for p in C.PRODUCTS:
        s = clean[clean["Product"] == p].groupby("Date")["Price"].mean()
        ax.plot(s.index, s.values, label=C.PRODUCT_KZ[p], lw=1.6)
    ax.set_title("Орташа баға динамикасы (3 қала бойынша), ₸/кг")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "price_trends.png")


def plot_model_comparison(results: dict):
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ("test_mae", "test_mape"), ("MAE (₸), test", "MAPE (%), test")):
        vals = [results[n][key] for n in names]
        bars = ax.bar(names, vals, color=["#9aa5b1", "#5b8def", "#2f9e6e", "#e0a030"][: len(names)])
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    _save(fig, "model_comparison.png")


def plot_actual_vs_pred(test_pred: pd.DataFrame, best_name: str):
    c, p = "Almaty", "Potato"
    d = test_pred[(test_pred["City"] == c) & (test_pred["Product"] == p)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(d["Date"], d["Price"], label="Нақты", lw=2)
    ax.plot(d["Date"], d["Pred"], label=f"{best_name}", lw=1.8, ls="--")
    ax.plot(d["Date"], d["Naive"], label="Naive", lw=1, alpha=0.6)
    ax.set_title(f"Test кезеңі: {C.CITY_KZ[c]} — {C.PRODUCT_KZ[p]}")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, "actual_vs_predicted.png")


def plot_importance(imp: dict, model_name: str):
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#2f9e6e")
    ax.set_title(f"Permutation importance ({model_name}): MAE өсімі, ₸")
    _save(fig, "feature_importance.png")


def plot_seasonality(clean: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    for p in C.PRODUCTS:
        s = clean[clean["Product"] == p].groupby("Date")["Price"].mean()
        idx = s / s.rolling(52, center=True, min_periods=26).mean()
        m = idx.groupby(idx.index.month).mean()
        ax.plot(m.index, m.values, marker="o", ms=3, label=C.PRODUCT_KZ[p])
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xticks(range(1, 13))
    ax.set_title("Маусымдық индекс (1 = жылдық орташа)")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "seasonality.png")
