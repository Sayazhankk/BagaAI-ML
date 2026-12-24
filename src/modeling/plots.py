"""Publication-quality 180-DPI figures for the Baga AI ML modeling suite."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import CITY_EN, PRODUCT_EN

FIG_DIR = Path("reports/figures")

# Consistent cohesive color palette
COLORS = {
    "Persistence": "#94a3b8",
    "SeasonalNaive": "#64748b",
    "MacroDrift": "#0f766e",
    "Ridge": "#f59e0b",
    "CatBoost": "#0ea5e9",
    "LightGBM": "#10b981",
    "XGBoost": "#8b5cf6",
    "Ensemble": "#e11d48",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def plot_benchmark_mape(benchmark_df: pd.DataFrame) -> Path:
    """1. Model MAPE comparison across horizons (1 to 52 weeks)."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180)
    models = ["Persistence", "SeasonalNaive", "MacroDrift", "Ridge", "CatBoost", "LightGBM", "XGBoost", "Ensemble"]
    for m in models:
        sub = benchmark_df[benchmark_df["model"] == m].sort_values("horizon")
        if sub.empty:
            continue
        lw = 2.8 if m == "Ensemble" else (2.0 if m == "MacroDrift" else (1.5 if m in ("Persistence", "SeasonalNaive") else 1.8))
        ls = "-." if m == "MacroDrift" else ("--" if m in ("Persistence", "SeasonalNaive") else "-")
        marker = "o" if m == "Ensemble" else "s"
        ax.plot(
            sub["horizon"], sub["mape"], label=m, color=COLORS.get(m, "#334155"),
            linewidth=lw, linestyle=ls, marker=marker, markersize=5.5
        )
    horizons = sorted(benchmark_df["horizon"].unique())
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}w" for h in horizons])
    ax.set_xlabel("Forecast Horizon (weeks)")
    ax.set_ylabel("Out-of-Sample Test MAPE (%)")
    ax.set_title("Baga AI — Multi-Horizon Model Benchmark (20 Cities × 15 Products)")
    ax.legend(ncol=4, frameon=True, facecolor="white", loc="upper left", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "benchmark_mape_by_horizon.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_ablation_study(ablation_df: pd.DataFrame) -> Path:
    """2. Feature-group ablation impact on CatBoost test MAPE across horizons."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    configs = ablation_df["feature_set"].unique().tolist()
    horizons = sorted(ablation_df["horizon"].unique())
    x = np.arange(len(horizons))
    w = 0.8 / max(len(configs), 1)
    palette = ["#94a3b8", "#38bdf8", "#818cf8", "#f59e0b", "#10b981", "#e11d48"]
    for i, cfg in enumerate(configs):
        sub = ablation_df[ablation_df["feature_set"] == cfg].set_index("horizon").reindex(horizons)
        ax.bar(x + (i - (len(configs) - 1) / 2) * w, sub["mape"], width=w * 0.92,
               label=cfg, color=palette[i % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} weeks" for h in horizons])
    ax.set_ylabel("Test MAPE (%)")
    ax.set_title("Feature Group Ablation Study (CatBoost, Strict Chronological Test)")
    ax.legend(ncol=3, fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    out = FIG_DIR / "ablation_feature_groups.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_shap_drivers(shap_data: dict) -> Path:
    """3. Grouped TreeSHAP feature-group contribution shares across forecast horizons."""
    group_shares = shap_data["group_shares_pct"]
    horizons = sorted(group_shares.keys(), key=lambda k: int(k))
    groups = ["price_history", "spatial_regional", "seasonality", "macro_fx", "world_bank", "categorical"]
    g_labels = ["Price History", "Spatial / Regional", "Seasonality", "Macro & FX", "World Bank", "City / Product"]
    g_colors = ["#0ea5e9", "#6366f1", "#10b981", "#f59e0b", "#e11d48", "#64748b"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    bottom = np.zeros(len(horizons))
    x = np.arange(len(horizons))
    for g, lbl, col in zip(groups, g_labels, g_colors):
        vals = np.array([group_shares[h].get(g, 0.0) for h in horizons])
        ax.bar(x, vals, bottom=bottom, label=lbl, color=col, width=0.58)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}w" for h in horizons])
    ax.set_ylim(0, 102)
    ax.set_ylabel("Share of Mean |SHAP| (%)")
    ax.set_title("TreeSHAP Economic Driver Shares Across Forecast Horizons")
    ax.legend(ncol=3, frameon=True, facecolor="white", loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    out = FIG_DIR / "shap_drivers_by_horizon.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_regional_risk(regional_df: pd.DataFrame) -> Path:
    """4. Regional 2027 food-basket inflation and risk tier ranking across all 20 cities."""
    df = regional_df.sort_values("basket_inflation_2027_pct", ascending=True)
    tier_colors = {"Low": "#10b981", "Moderate": "#f59e0b", "High": "#f97316", "Critical": "#e11d48"}
    fig, ax = plt.subplots(figsize=(10, 6.8), dpi=180)
    bars = ax.barh(
        df["city_en"], df["basket_inflation_2027_pct"],
        color=[tier_colors.get(t, "#64748b") for t in df["regional_risk_tier"]],
        height=0.68,
    )
    ax.axvline(df["basket_inflation_2027_pct"].mean(), color="#0f172a", linestyle="--", linewidth=1.2,
               label=f"National mean: {df['basket_inflation_2027_pct'].mean():.1f}%")
    for bar, (_, row) in zip(bars, df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + (0.15 if w >= 0 else -0.15), bar.get_y() + bar.get_height() / 2,
            f"{w:+.1f}% ({row['regional_risk_tier']})",
            va="center", ha="left" if w >= 0 else "right", fontsize=8
        )
    ax.set_xlabel("Forecasted 2027 Food Basket Inflation (%) — Dec 2026 to Dec 2027 (h=52)")
    ax.set_title("2027 Regional Food Inflation & Risk Tiers Across 20 Kazakhstani Cities")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.margins(x=0.22)
    fig.tight_layout()
    out = FIG_DIR / "regional_inflation_risk_2027.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_family_loss_and_stress(family_df: pd.DataFrame, stress_data: dict) -> Path:
    """5. Two-panel view: top/bottom city 2027 household loss & macro stress-test impacts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=180)

    top = pd.concat([family_df.head(6), family_df.tail(4)]).sort_values("annual_loss_p50_kzt")
    ax1.barh(top["city_en"], top["annual_loss_p50_kzt"] / 1000.0, color="#0ea5e9", height=0.62, label="Expected (P50)")
    ax1.errorbar(
        top["annual_loss_p50_kzt"] / 1000.0,
        np.arange(len(top)),
        xerr=[
            np.maximum(0, (top["annual_loss_p50_kzt"] - top["annual_loss_p10_kzt"]) / 1000.0),
            np.maximum(0, (top["annual_loss_p90_kzt"] - top["annual_loss_p50_kzt"]) / 1000.0),
        ],
        fmt="none", ecolor="#334155", elinewidth=1.2, capsize=3, label="80% CQR interval"
    )
    ax1.axvline(0, color="#0f172a", linewidth=0.9)
    ax1.set_xlabel("Extra Annual Household Spending (thousand KZT)")
    ax1.set_title("2027 Household Food Loss (4-Person Family)")
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white")

    s52 = stress_data["scenarios"].get("h52") or stress_data["scenarios"].get("h26")
    keys = ["baseline", "fx_depreciation_15pct", "global_commodity_inflation_shock", "combined_severe_shock"]
    short_lbl = ["Baseline", "FX +15%", "Commodity +25%\n& CPI +3pp", "Combined\nSevere"]
    vals = [s52[k]["national_avg_annual_loss_kzt"] / 1000.0 for k in keys]
    infls = [s52[k]["national_avg_basket_inflation_pct"] for k in keys]
    bars = ax2.bar(short_lbl, vals, color=["#0ea5e9", "#f59e0b", "#f97316", "#e11d48"], width=0.55)
    for b, inf in zip(bars, infls):
        ax2.text(
            b.get_x() + b.get_width() / 2, b.get_height() + (0.8 if b.get_height() >= 0 else -1.8),
            f"{b.get_height():+.1f}k ₸\n({inf:+.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    ax2.set_ylabel("National Avg Annual Loss (thousand KZT)")
    ax2.set_title("Macro Stress-Test Sensitivity (Dec 2027, h=52)")
    ax2.margins(y=0.20)

    fig.tight_layout()
    out = FIG_DIR / "family_loss_and_stress_test_2027.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_forecast_trajectories(price_pivot: pd.DataFrame, forecast_df: pd.DataFrame) -> Path:
    """6. Historical 2024–2026 national median prices + 2027 fan charts for 6 key staples."""
    staples = ["Картоп", "Нан", "Пияз", "Қант", "Күнбағыс майы", "Сары май"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=180)
    hist = price_pivot.loc["2024-01-01":]
    last_date = hist.index.max()

    for ax, prod in zip(axes.ravel(), staples):
        prod_cols = [c for c in hist.columns if c[1] == prod]
        med_hist = hist[prod_cols].median(axis=1)
        ax.plot(med_hist.index, med_hist.values, color="#0f172a", linewidth=1.7, label="Actual median")

        f_prod = (
            forecast_df[forecast_df["product"] == prod]
            .groupby("horizon", as_index=False)[["price_now", "p10", "p50", "p90"]]
            .median()
            .sort_values("horizon")
        )
        f_dates = [last_date] + [last_date + pd.Timedelta(weeks=int(h)) for h in f_prod["horizon"]]
        p_now = float(f_prod["price_now"].iloc[0])
        p50 = [p_now] + f_prod["p50"].tolist()
        p10 = [p_now] + f_prod["p10"].tolist()
        p90 = [p_now] + f_prod["p90"].tolist()

        ax.plot(f_dates, p50, color="#e11d48", linewidth=2.0, marker="o", markersize=3.8, label="2027 Ensemble P50")
        ax.fill_between(f_dates, p10, p90, color="#e11d48", alpha=0.18, label="80% CQR interval")
        ax.axvline(last_date, color="#64748b", linestyle=":", linewidth=1.1)
        ax.set_title(PRODUCT_EN.get(prod, prod), fontsize=11)
        ax.set_ylabel("KZT / unit", fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), frameon=True, facecolor="white")
    fig.suptitle("Kazakhstan Median Food Prices: History (2024–2026) & 2027 Forecast Fan Charts", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "forecast_trajectories_2027.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_plots(
    benchmark_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    shap_data: dict,
    regional_df: pd.DataFrame,
    family_df: pd.DataFrame,
    stress_data: dict,
    price_pivot: pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return [
        plot_benchmark_mape(benchmark_df),
        plot_ablation_study(ablation_df),
        plot_shap_drivers(shap_data),
        plot_regional_risk(regional_df),
        plot_family_loss_and_stress(family_df, stress_data),
        plot_forecast_trajectories(price_pivot, forecast_df),
    ]
