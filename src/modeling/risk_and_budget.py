"""Price-growth risk engine, 2027 household food basket loss calculator, and macro stress testing."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import CITY_EN, PRODUCT_EN, compute_macro_drift_return
from .models import apply_ensemble

# Documented monthly food basket for a typical 4-person Kazakhstani household
# across the 15 official BNS socially significant food products (units match prices.csv).
FAMILY_BASKET_MONTHLY: dict[str, float] = {
    "Нан": 18.0,            # kg
    "Картоп": 16.0,         # kg
    "Айран": 14.0,          # L (dairy/kefir)
    "Ұн": 6.0,              # kg
    "Жұмыртқа": 5.0,        # 10-egg packs
    "Пияз": 4.0,            # kg
    "Сәбіз": 4.0,           # kg
    "Қырыққабат": 4.0,      # kg
    "Қант": 3.5,            # kg
    "Макарон": 3.5,         # kg
    "Күнбағыс майы": 2.5,   # L
    "Күріш": 2.5,           # kg
    "Сүзбе": 2.0,           # kg
    "Қарақұмық": 1.5,       # kg
    "Сары май": 1.2,        # kg
}

RISK_TIER_ORDER = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}


def classify_risk_tier(expected_change_pct: float, upside_p90_pct: float) -> str:
    """Translate forecasted central price growth & P90 upside into an actionable risk tier."""
    if expected_change_pct > 18.0 or upside_p90_pct > 30.0:
        return "Critical"
    if expected_change_pct > 10.0 or upside_p90_pct > 20.0:
        return "High"
    if expected_change_pct >= 5.0 or upside_p90_pct >= 12.0:
        return "Moderate"
    return "Low"


def build_risk_tables(
    forecast_2027: pd.DataFrame, price_pivot: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute product-city risk scores/tiers for h=26 and h=52, plus city-level aggregation."""
    # Historical 52-week annualized return volatility per (city, product)
    weekly_ret = price_pivot.pct_change(1, fill_method=None).tail(52)
    ann_vol = (weekly_ret.std() * np.sqrt(52) * 100.0).rename("hist_ann_vol_pct")
    ann_vol.index.names = ["city", "product"]
    vol_df = ann_vol.reset_index()

    sub = forecast_2027[forecast_2027["horizon"].isin([26, 52])].copy()
    sub = sub.merge(vol_df, on=["city", "product"], how="left")
    sub["hist_ann_vol_pct"] = sub["hist_ann_vol_pct"].fillna(sub["hist_ann_vol_pct"].median())

    sub["expected_change_pct"] = (sub["p50"] / sub["price_now"] - 1.0) * 100.0
    sub["upside_p90_pct"] = (sub["p90"] / sub["price_now"] - 1.0) * 100.0
    sub["uncertainty_width_pct"] = (sub["p90"] - sub["p10"]) / sub["price_now"] * 100.0

    # Composite risk score in [0, 100]: 45% central growth, 35% P90 upside, 20% historical volatility
    def _scale(s: pd.Series, lo: float, hi: float) -> pd.Series:
        return ((s - lo) / max(hi - lo, 1e-6)).clip(0.0, 1.0)

    sub["risk_score"] = (
        45.0 * _scale(sub["expected_change_pct"], -5.0, 25.0)
        + 35.0 * _scale(sub["upside_p90_pct"], 0.0, 40.0)
        + 20.0 * _scale(sub["hist_ann_vol_pct"], 5.0, 60.0)
    ).round(1)

    sub["risk_tier"] = [
        classify_risk_tier(e, u)
        for e, u in zip(sub["expected_change_pct"], sub["upside_p90_pct"])
    ]
    sub["city_en"] = sub["city"].map(CITY_EN)
    sub["product_en"] = sub["product"].map(PRODUCT_EN)

    risk_cols = [
        "city",
        "city_en",
        "product",
        "product_en",
        "unit",
        "horizon",
        "target_date",
        "price_now",
        "p10",
        "p50",
        "p90",
        "expected_change_pct",
        "upside_p90_pct",
        "uncertainty_width_pct",
        "hist_ann_vol_pct",
        "risk_score",
        "risk_tier",
    ]
    risk_df = sub[risk_cols].sort_values(["horizon", "risk_score"], ascending=[True, False]).reset_index(drop=True)

    # Aggregate regional risk table at h=52 (full-year 2027 outlook)
    r52 = risk_df[risk_df["horizon"] == 52].copy()
    r52["basket_qty"] = r52["product"].map(FAMILY_BASKET_MONTHLY)
    r52["base_cost"] = r52["price_now"] * r52["basket_qty"]
    r52["p50_cost"] = r52["p50"] * r52["basket_qty"]
    r52["p90_cost"] = r52["p90"] * r52["basket_qty"]

    reg_rows = []
    for city, g in r52.groupby("city", sort=True):
        mean_infl = float(g["expected_change_pct"].mean())
        basket_infl = float((g["p50_cost"].sum() / g["base_cost"].sum() - 1.0) * 100.0)
        basket_p90 = float((g["p90_cost"].sum() / g["base_cost"].sum() - 1.0) * 100.0)
        n_high = int((g["risk_tier"] == "High").sum())
        n_crit = int((g["risk_tier"] == "Critical").sum())
        mean_score = float(g["risk_score"].mean())
        reg_rows.append(
            {
                "city": city,
                "city_en": CITY_EN.get(city, city),
                "mean_inflation_2027_pct": round(mean_infl, 2),
                "basket_inflation_2027_pct": round(basket_infl, 2),
                "basket_upside_p90_pct": round(basket_p90, 2),
                "n_high_risk_products": n_high,
                "n_critical_risk_products": n_crit,
                "n_high_or_critical": n_high + n_crit,
                "avg_risk_score": round(mean_score, 1),
                "regional_risk_tier": classify_risk_tier(basket_infl, basket_p90),
            }
        )
    regional_df = pd.DataFrame(reg_rows).sort_values("basket_inflation_2027_pct", ascending=False).reset_index(drop=True)
    return risk_df, regional_df


def build_family_loss_table(
    forecast_2027: pd.DataFrame,
    basket: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Estimate 2027 monthly & annual household food spending and excess inflation loss for all 20 cities.

    Uses the average of h=(12, 26, 39, 52) as the full-year 2027 price trajectory
    and h=52 as the December 2027 end-of-year snapshot.
    """
    b = basket or FAMILY_BASKET_MONTHLY
    f = forecast_2027.copy()
    f["qty"] = f["product"].map(b).fillna(0.0)

    # Full-year 2027 average across quarterly checkpoints
    fy = f[f["horizon"].isin([12, 26, 39, 52])].copy()
    fy_city_prod = (
        fy.groupby(["city", "product"], as_index=False)
        .agg(price_now=("price_now", "first"), p10=("p10", "mean"), p50=("p50", "mean"), p90=("p90", "mean"), qty=("qty", "first"))
    )

    eoy = f[f["horizon"] == 52][["city", "product", "p10", "p50", "p90"]].rename(
        columns={"p10": "eoy_p10", "p50": "eoy_p50", "p90": "eoy_p90"}
    )
    merged = fy_city_prod.merge(eoy, on=["city", "product"], how="left")

    rows = []
    for city, g in merged.groupby("city", sort=True):
        base_m = float((g["price_now"] * g["qty"]).sum())
        fy_m_p10 = float((g["p10"] * g["qty"]).sum())
        fy_m_p50 = float((g["p50"] * g["qty"]).sum())
        fy_m_p90 = float((g["p90"] * g["qty"]).sum())

        eoy_m_p50 = float((g["eoy_p50"] * g["qty"]).sum())
        eoy_m_p90 = float((g["eoy_p90"] * g["qty"]).sum())

        rows.append(
            {
                "city": city,
                "city_en": CITY_EN.get(city, city),
                "baseline_monthly_kzt": round(base_m, 0),
                "baseline_annual_kzt": round(base_m * 12.0, 0),
                "forecast_2027_monthly_p10_kzt": round(fy_m_p10, 0),
                "forecast_2027_monthly_p50_kzt": round(fy_m_p50, 0),
                "forecast_2027_monthly_p90_kzt": round(fy_m_p90, 0),
                "annual_loss_p10_kzt": round((fy_m_p10 - base_m) * 12.0, 0),
                "annual_loss_p50_kzt": round((fy_m_p50 - base_m) * 12.0, 0),
                "annual_loss_p90_kzt": round((fy_m_p90 - base_m) * 12.0, 0),
                "basket_inflation_pct": round((fy_m_p50 / base_m - 1.0) * 100.0, 2),
                "eoy_2027_monthly_p50_kzt": round(eoy_m_p50, 0),
                "eoy_2027_monthly_p90_kzt": round(eoy_m_p90, 0),
                "eoy_2027_inflation_pct": round((eoy_m_p50 / base_m - 1.0) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("annual_loss_p50_kzt", ascending=False).reset_index(drop=True)


def _apply_macro_shock(X: pd.DataFrame, scenario: str) -> pd.DataFrame:
    Xs = X.copy()
    if scenario == "baseline":
        return Xs
    if scenario == "fx_depreciation_15pct":
        if "usd" in Xs.columns:
            Xs["usd"] = Xs["usd"] * 1.15
        if "usd_pct_3m" in Xs.columns:
            Xs["usd_pct_3m"] = Xs["usd_pct_3m"] + 0.15
        if "next_food_yoy" in Xs.columns:
            # ~0.20 NBK FX pass-through to annual food inflation
            Xs["next_food_yoy"] = Xs["next_food_yoy"] + 3.0
        if "food" in Xs.columns:
            Xs["food"] = Xs["food"] + 2.0
    elif scenario == "global_commodity_inflation_shock":
        if "food" in Xs.columns:
            Xs["food"] = Xs["food"] + 4.0
        if "cpi" in Xs.columns:
            Xs["cpi"] = Xs["cpi"] + 3.0
        if "next_food_yoy" in Xs.columns:
            Xs["next_food_yoy"] = Xs["next_food_yoy"] + 4.0
        if "brent" in Xs.columns:
            Xs["brent"] = Xs["brent"] * 1.25
        if "matched_commodity_3m" in Xs.columns:
            Xs["matched_commodity_3m"] = Xs["matched_commodity_3m"] + 0.25
    elif scenario == "combined_severe_shock":
        if "usd" in Xs.columns:
            Xs["usd"] = Xs["usd"] * 1.15
        if "usd_pct_3m" in Xs.columns:
            Xs["usd_pct_3m"] = Xs["usd_pct_3m"] + 0.15
        if "food" in Xs.columns:
            Xs["food"] = Xs["food"] + 6.0
        if "cpi" in Xs.columns:
            Xs["cpi"] = Xs["cpi"] + 4.0
        if "next_food_yoy" in Xs.columns:
            Xs["next_food_yoy"] = Xs["next_food_yoy"] + 7.0
        if "brent" in Xs.columns:
            Xs["brent"] = Xs["brent"] * 1.25
        if "matched_commodity_3m" in Xs.columns:
            Xs["matched_commodity_3m"] = Xs["matched_commodity_3m"] + 0.25
    return Xs


def run_stress_tests(
    live_X_by_h: dict[int, pd.DataFrame],
    live_meta: pd.DataFrame,
    models_by_h: dict[int, dict[str, Any]],
    weights_by_h: dict[int, dict[str, float]],
    feature_cols: list[str],
    basket: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run counterfactual macro shock simulations on refitted h=26 and h=52 ensembles."""
    b = basket or FAMILY_BASKET_MONTHLY
    scenarios = [
        "baseline",
        "fx_depreciation_15pct",
        "global_commodity_inflation_shock",
        "combined_severe_shock",
    ]
    labels = {
        "baseline": "Baseline (Dec 2026 macro)",
        "fx_depreciation_15pct": "USD/KZT +15% depreciation",
        "global_commodity_inflation_shock": "Global commodity +25% & CPI +3pp",
        "combined_severe_shock": "Combined severe shock (FX + commodities)",
    }

    qty = live_meta["product"].astype(str).map(b).fillna(0.0).to_numpy(dtype=np.float64)
    p_now = live_meta["price"].to_numpy(dtype=np.float64)
    cities = live_meta["city"].astype(str).to_numpy()
    base_monthly_total_by_city = (
        pd.DataFrame({"city": cities, "cost": p_now * qty})
        .groupby("city")["cost"]
        .sum()
    )

    out_scenarios: dict[str, Any] = {}
    for h in (26, 52):
        if h not in live_X_by_h or h not in models_by_h:
            continue
        X_live = live_X_by_h[h]
        h_models = models_by_h[h]
        h_weights = weights_by_h[h]
        base_ret = None
        h_res: dict[str, Any] = {}
        for scen in scenarios:
            Xs = _apply_macro_shock(X_live, scen)
            preds = {
                name: m.predict(Xs[feature_cols])
                for name, m in h_models.items()
            }
            anchor_shocked = compute_macro_drift_return(Xs, h)
            ens_ret = apply_ensemble(preds, h_weights, anchor_ret=anchor_shocked)
            if base_ret is None:
                base_ret = ens_ret
            pred_price = np.maximum(0.01, p_now * (1.0 + ens_ret))
            city_cost = (
                pd.DataFrame({"city": cities, "cost": pred_price * qty})
                .groupby("city")["cost"]
                .sum()
            )
            city_loss_annual = (city_cost - base_monthly_total_by_city) * 12.0
            city_infl_pct = (city_cost / base_monthly_total_by_city - 1.0) * 100.0
            delta_vs_base_pp = float(np.mean(ens_ret - base_ret) * 100.0)
            h_res[scen] = {
                "label": labels[scen],
                "mean_price_change_pct": round(float(np.mean(ens_ret) * 100.0), 2),
                "delta_vs_baseline_pp": round(delta_vs_base_pp, 2),
                "national_avg_monthly_basket_kzt": round(float(city_cost.mean()), 0),
                "national_avg_annual_loss_kzt": round(float(city_loss_annual.mean()), 0),
                "national_avg_basket_inflation_pct": round(float(city_infl_pct.mean()), 2),
                "by_city_annual_loss_kzt": {
                    c: round(float(v), 0) for c, v in city_loss_annual.items()
                },
                "by_city_inflation_pct": {
                    c: round(float(v), 2) for c, v in city_infl_pct.items()
                },
            }
        out_scenarios[f"h{h}"] = h_res

    return {
        "note": (
            "Counterfactual macro sensitivity analysis shifting lagged USD/KZT, inflation, "
            "and World Bank commodity inputs on the refitted live ensemble models. "
            "Tree models extrapolate conservatively outside training support."
        ),
        "basket_monthly_quantities": b,
        "scenarios": out_scenarios,
    }
