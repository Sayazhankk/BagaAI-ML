"""Clean inference wrapper for teammates integrating Baga AI 2027 forecasts into FastAPI / UI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .risk_and_budget import FAMILY_BASKET_MONTHLY


class BagaModelSuite:
    """Loads saved 2027 multi-horizon forecasts, benchmarks, SHAP drivers, risk & stress tests."""

    def __init__(self, reports_dir: str | Path = "reports/modeling"):
        self.reports_dir = Path(reports_dir)
        if not (self.reports_dir / "forecast_2027.csv").exists():
            raise FileNotFoundError(
                f"Modeling artifacts not found in {self.reports_dir}. Run: python -m src.modeling.pipeline"
            )
        self.forecast_df = pd.read_csv(self.reports_dir / "forecast_2027.csv")
        self.benchmark_df = pd.read_csv(self.reports_dir / "benchmark_2027.csv")
        self.ablation_df = pd.read_csv(self.reports_dir / "ablation_study.csv")
        self.calibration_df = pd.read_csv(self.reports_dir / "interval_calibration.csv")
        self.risk_df = pd.read_csv(self.reports_dir / "risk_2027.csv")
        self.regional_risk_df = pd.read_csv(self.reports_dir / "regional_risk_2027.csv")
        self.family_loss_df = pd.read_csv(self.reports_dir / "family_loss_2027.csv")
        self.shap_data: dict[str, Any] = json.loads(
            (self.reports_dir / "shap_importance.json").read_text(encoding="utf-8")
        )
        self.stress_data: dict[str, Any] = json.loads(
            (self.reports_dir / "stress_test_2027.json").read_text(encoding="utf-8")
        )
        self.ensemble_weights: dict[str, Any] = json.loads(
            (self.reports_dir / "ensemble_weights.json").read_text(encoding="utf-8")
        )

    def get_forecast(self, city: str, product: str) -> dict[str, Any]:
        sub = self.forecast_df[
            (self.forecast_df["city"] == city) & (self.forecast_df["product"] == product)
        ].sort_values("horizon")
        if sub.empty:
            raise ValueError(f"Unknown (city, product) pair: ({city!r}, {product!r})")
        r52 = self.risk_df[
            (self.risk_df["city"] == city)
            & (self.risk_df["product"] == product)
            & (self.risk_df["horizon"] == 52)
        ]
        risk_info = r52.iloc[0].to_dict() if not r52.empty else None
        return {
            "city": city,
            "product": product,
            "unit": str(sub["unit"].iloc[0]),
            "price_now": float(sub["price_now"].iloc[0]),
            "as_of": str(sub["origin_date"].iloc[0]),
            "trajectory": sub[
                ["horizon", "target_date", "p10", "p50", "p90", "expected_change_pct"]
            ].to_dict("records"),
            "risk_2027": risk_info,
        }

    def get_regional_risk(self) -> list[dict[str, Any]]:
        return self.regional_risk_df.to_dict("records")

    def get_family_loss(
        self, city: str, custom_basket: dict[str, float] | None = None
    ) -> dict[str, Any]:
        if custom_basket is None:
            row = self.family_loss_df[self.family_loss_df["city"] == city]
            if row.empty:
                raise ValueError(f"Unknown city: {city!r}")
            return row.iloc[0].to_dict()

        sub = self.forecast_df[
            (self.forecast_df["city"] == city)
            & (self.forecast_df["horizon"].isin([12, 26, 39, 52]))
        ]
        if sub.empty:
            raise ValueError(f"Unknown city: {city!r}")
        agg = sub.groupby("product", as_index=False)[["price_now", "p10", "p50", "p90"]].mean()
        agg["qty"] = agg["product"].map(custom_basket).fillna(0.0)
        base_m = float((agg["price_now"] * agg["qty"]).sum())
        p10_m = float((agg["p10"] * agg["qty"]).sum())
        p50_m = float((agg["p50"] * agg["qty"]).sum())
        p90_m = float((agg["p90"] * agg["qty"]).sum())
        return {
            "city": city,
            "basket_monthly_quantities": {k: v for k, v in custom_basket.items() if v > 0},
            "baseline_monthly_kzt": round(base_m, 0),
            "forecast_2027_monthly_p10_kzt": round(p10_m, 0),
            "forecast_2027_monthly_p50_kzt": round(p50_m, 0),
            "forecast_2027_monthly_p90_kzt": round(p90_m, 0),
            "annual_loss_p10_kzt": round((p10_m - base_m) * 12.0, 0),
            "annual_loss_p50_kzt": round((p50_m - base_m) * 12.0, 0),
            "annual_loss_p90_kzt": round((p90_m - base_m) * 12.0, 0),
            "basket_inflation_pct": round((p50_m / max(base_m, 1e-6) - 1.0) * 100.0, 2),
        }

    def get_benchmark(self) -> list[dict[str, Any]]:
        return self.benchmark_df.to_dict("records")

    def get_shap_drivers(self, horizon: int) -> dict[str, Any]:
        key = str(horizon)
        if key not in self.shap_data["top_features"]:
            raise ValueError(f"SHAP drivers not available for horizon={horizon}")
        return {
            "horizon": horizon,
            "group_shares_pct": self.shap_data["group_shares_pct"][key],
            "top_features": self.shap_data["top_features"][key],
        }

    def get_stress_tests(self) -> dict[str, Any]:
        return self.stress_data

    @staticmethod
    def default_basket() -> dict[str, float]:
        return dict(FAMILY_BASKET_MONTHLY)
