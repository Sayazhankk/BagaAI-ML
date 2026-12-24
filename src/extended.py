"""National price history and upgraded backward-compatible direct regional forecasts.

Run from project root:
    python -m src.extended

Uses the zero-leakage feature engineering and validation-tuned ensemble from `src.modeling`
while preserving the exact output schema expected by `tests/test_extended.py` and the frontend.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.features import (
    ALL_MODEL_FEATURES,
    add_horizon_features,
    build_feature_panel,
    build_macro_panel,
    compute_macro_drift_return,
)
from src.modeling.models import (
    apply_ensemble,
    fit_model_by_name,
    optimize_ensemble_weights,
    tune_models,
)
from src.modeling.splits import get_horizon_splits

D = Path("data/history")
R = Path("reports/extended")
R.mkdir(exist_ok=True, parents=True)
MOD_DIR = Path("models")
MOD_DIR.mkdir(exist_ok=True, parents=True)


def national():
    """Rebuild and persist monthly national CPI/food inflation history (2010-01 to 2026-11)."""
    panel, growth, ann = build_macro_panel()
    legacy_cols = [
        "cpi",
        "food",
        "usd",
        "source",
        "Crude oil, Brent",
        "Sugar, world",
        "Wheat, US HRW",
        "Sunflower oil",
        "Rice, Thai 5%",
        "Urea",
        "expected_change_pp",
        "next_food_yoy",
    ]
    panel[legacy_cols].to_csv(D / "monthly.csv", float_format="%.6f")
    return panel, growth, ann


def build():
    panel, growth, ann = national()
    f, a, d, _, _ = build_feature_panel()

    def flat(tab: pd.DataFrame) -> pd.Series:
        return tab.stack([0, 1], future_stack=True)

    return f, a, d, ann, panel, flat


def run():
    panel, _, ann = national()
    base_df, price_pivot, raw_prices, _, _ = build_feature_panel()
    last_week = price_pivot.index.max()

    live_base = base_df[base_df["week"].eq(last_week)].sort_values(["city", "product"]).reset_index(drop=True)
    result = live_base[["city", "product", "price"]].copy()
    result["city"] = result["city"].astype(str)
    result["product"] = result["product"].astype(str)
    result["unit"] = result["product"].map(raw_prices.groupby("product")["unit"].first())

    scores = []
    weights_path = Path("reports/modeling/ensemble_weights.json")
    saved_meta = json.loads(weights_path.read_text(encoding="utf-8")) if weights_path.exists() else None

    for h in (1, 4, 12, 26):
        df_h, y, end_dates, target_price = add_horizon_features(base_df, h, price_pivot)
        split = get_horizon_splits(df_h["week"], end_dates, y, h)

        X_tr_full = df_h.loc[split.train_full]
        y_tr_full = y[split.train_full]
        X_te = df_h.loc[split.test]
        p_te = X_te["price"].to_numpy(dtype=np.float64)
        actual_te = target_price[split.test]

        anchor_all = compute_macro_drift_return(df_h, h)
        anchor_val = anchor_all[split.val]
        anchor_te = anchor_all[split.test]

        if saved_meta and str(h) in saved_meta["best_params"] and str(h) in saved_meta["weights"]:
            best_params = saved_meta["best_params"][str(h)]
            w = saved_meta["weights"][str(h)]
        else:
            X_tr_in = df_h.loc[split.tr_inner]
            y_tr_in = y[split.tr_inner]
            X_val = df_h.loc[split.val]
            y_val = y[split.val]
            p_val = X_val["price"].to_numpy(dtype=np.float64)
            best_params, val_preds, _ = tune_models(
                X_tr_in, y_tr_in, X_val, y_val, p_val, ALL_MODEL_FEATURES, seed=42
            )
            w = optimize_ensemble_weights(val_preds, y_val, p_val, anchor_val, h)

        # Out-of-sample 2026 test evaluation
        te_preds = {
            mname: fit_model_by_name(mname, best_params[mname], X_tr_full, y_tr_full, ALL_MODEL_FEATURES, seed=42)
            .predict(X_te[ALL_MODEL_FEATURES])
            for mname in ("Ridge", "CatBoost", "LightGBM", "XGBoost")
        }
        ens_ret_te = apply_ensemble(te_preds, w, anchor_ret=anchor_te)
        pred_price_te = np.maximum(0.01, p_te * (1.0 + ens_ret_te))

        q = pd.DataFrame(
            {
                "week": X_te["week"].to_numpy(),
                "city": X_te["city"].astype(str).to_numpy(),
                "product": X_te["product"].astype(str).to_numpy(),
                "price": p_te,
                "end": end_dates.loc[split.test].to_numpy(),
                "actual": actual_te,
                "prediction": pred_price_te,
            }
        )
        q.to_csv(R / f"test_{h}.csv", index=False, float_format="%.6f")
        err = q["prediction"] - q["actual"]
        s = dict(
            h=h,
            train=int(split.train_full.sum()),
            test=len(q),
            refit=int(np.isfinite(y).sum()),
            mae=float(err.abs().mean()),
            mape=float((100.0 * err.abs() / q["actual"]).mean()),
            naive_mape=float((100.0 * (q["price"] - q["actual"]).abs() / q["actual"]).mean()),
        )
        print(s, flush=True)
        scores.append(s)

        # Refit on all labeled observations through Dec 2026
        all_valid = np.isfinite(y)
        X_all = df_h.loc[all_valid]
        y_all = y[all_valid]
        X_live = df_h.loc[df_h["week"].eq(last_week)].sort_values(["city", "product"]).reset_index(drop=True)
        live_preds = {}
        for mname in ("Ridge", "CatBoost", "LightGBM", "XGBoost"):
            mdl = fit_model_by_name(mname, best_params[mname], X_all, y_all, ALL_MODEL_FEATURES, seed=42)
            live_preds[mname] = mdl.predict(X_live[ALL_MODEL_FEATURES])
            if mname == "CatBoost":
                mdl.save_model(str(MOD_DIR / f"extended_{h}.cbm"))
        anchor_live = compute_macro_drift_return(X_live, h)
        ens_live_ret = apply_ensemble(live_preds, w, anchor_ret=anchor_live)
        result[str(h)] = np.round(np.maximum(0.01, result["price"].to_numpy() * (1.0 + ens_live_ret)), 2)

    result.to_csv(R / "forecast.csv", index=False)
    pd.DataFrame(scores).to_csv(R / "scores.csv", index=False)
    legacy_cols = [
        "cpi",
        "food",
        "usd",
        "source",
        "Crude oil, Brent",
        "Sugar, world",
        "Wheat, US HRW",
        "Sunflower oil",
        "Rice, Thai 5%",
        "Urea",
        "expected_change_pp",
        "next_food_yoy",
    ]
    payload = dict(
        scores=scores,
        latest=str(raw_prices["date"].max().date()),
        count=len(raw_prices),
        rows=result.to_dict("records"),
        annual=ann.to_dict("records"),
        monthly=json.loads(panel[legacy_cols].reset_index().to_json(orient="records", date_format="iso")),
    )
    (R / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run()
