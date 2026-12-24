"""Integrity, zero-leakage, calibration, and inference tests for the Baga AI ML modeling suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling import (
    HORIZONS,
    add_horizon_features,
    build_feature_panel,
    get_horizon_splits,
)
from src.modeling.inference import BagaModelSuite

MOD_REPORTS = Path("reports/modeling")


def test_zero_leakage_splits_all_horizons():
    base_df, price_pivot, _, _, _ = build_feature_panel()
    for h in HORIZONS:
        df_h, y, end_dates, _ = add_horizon_features(base_df, h, price_pivot)
        split = get_horizon_splits(df_h["week"], end_dates, y, h)
        assert end_dates.loc[split.train_full].max() < df_h.loc[split.test, "week"].min()
        assert end_dates.loc[split.tr_inner].max() < end_dates.loc[split.val].min()
        assert split.train_full.sum() > 0 and split.test.sum() > 0


def test_benchmark_completeness_and_ensemble_gains():
    bench = pd.read_csv(MOD_REPORTS / "benchmark_2027.csv")
    assert set(bench["horizon"].unique()) == set(HORIZONS)
    expected_models = {
        "Persistence",
        "SeasonalNaive",
        "MacroDrift",
        "Ridge",
        "CatBoost",
        "LightGBM",
        "XGBoost",
        "Ensemble",
    }
    assert set(bench["model"].unique()) == expected_models
    assert bench[["mae", "rmse", "mape", "smape"]].notna().all().all()

    for h in HORIZONS:
        sub = bench[bench["horizon"] == h].set_index("model")
        assert sub.loc["Ensemble", "mape"] < sub.loc["Persistence", "mape"], (
            f"Ensemble failed to beat Persistence at h={h}"
        )
        assert sub.loc["Ensemble", "mape"] <= sub.loc["SeasonalNaive", "mape"], (
            f"Ensemble failed to beat or match SeasonalNaive at h={h}"
        )


def test_forecast_2027_and_intervals():
    fc = pd.read_csv(MOD_REPORTS / "forecast_2027.csv")
    assert len(fc) == 300 * len(HORIZONS)
    assert fc["city"].nunique() == 20
    assert fc["product"].nunique() == 15
    assert set(fc["horizon"].unique()) == set(HORIZONS)
    assert (fc["p10"] > 0).all()
    assert (fc["p10"] <= fc["p50"]).all()
    assert (fc["p50"] <= fc["p90"]).all()
    assert fc[["price_now", "p10", "p50", "p90"]].notna().all().all()


def test_calibration_ablation_risk_and_family_loss():
    cal = pd.read_csv(MOD_REPORTS / "interval_calibration.csv")
    assert set(cal["horizon"].unique()) == set(HORIZONS)
    assert cal["empirical_coverage_pct"].between(40.0, 99.0).all()

    abl = pd.read_csv(MOD_REPORTS / "ablation_study.csv")
    assert len(abl) >= 20 and abl["mape"].notna().all()

    risk = pd.read_csv(MOD_REPORTS / "risk_2027.csv")
    assert set(risk["risk_tier"].unique()).issubset({"Low", "Moderate", "High", "Critical"})
    assert risk["risk_score"].between(0.0, 100.0).all()

    reg = pd.read_csv(MOD_REPORTS / "regional_risk_2027.csv")
    assert len(reg) == 20

    fam = pd.read_csv(MOD_REPORTS / "family_loss_2027.csv")
    assert len(fam) == 20
    assert (fam["baseline_monthly_kzt"] > 0).all()
    assert (fam["annual_loss_p10_kzt"] <= fam["annual_loss_p50_kzt"]).all()
    assert (fam["annual_loss_p50_kzt"] <= fam["annual_loss_p90_kzt"]).all()
    assert fam["eoy_2027_inflation_pct"].median() > 0.0, "Expected positive median 2027 food inflation"


def test_shap_stress_and_inference_suite():
    shap_data = json.loads((MOD_REPORTS / "shap_importance.json").read_text(encoding="utf-8"))
    for h in HORIZONS:
        shares = shap_data["group_shares_pct"][str(h)]
        assert abs(sum(shares.values()) - 100.0) < 0.5

    stress = json.loads((MOD_REPORTS / "stress_test_2027.json").read_text(encoding="utf-8"))
    assert "h52" in stress["scenarios"]
    assert set(stress["scenarios"]["h52"].keys()) == {
        "baseline",
        "fx_depreciation_15pct",
        "global_commodity_inflation_shock",
        "combined_severe_shock",
    }

    suite = BagaModelSuite()
    f = suite.get_forecast("Алматы", "Картоп")
    assert len(f["trajectory"]) == len(HORIZONS)
    assert len(suite.get_regional_risk()) == 20
    loss_default = suite.get_family_loss("Астана")
    assert loss_default["baseline_monthly_kzt"] > 0
    loss_custom = suite.get_family_loss("Астана", {"Картоп": 10.0, "Нан": 5.0})
    assert loss_custom["baseline_monthly_kzt"] > 0
    assert len(suite.get_shap_drivers(26)["top_features"]) > 0
    with pytest.raises(ValueError):
        suite.get_forecast("UnknownCity", "Картоп")
