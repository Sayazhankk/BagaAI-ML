"""End-to-end reproducible ML training, evaluation, ablation, CQR, SHAP & 2027 forecasting pipeline.

Run from repository root:
    python -m src.modeling.pipeline
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from .features import (
    ALL_MODEL_FEATURES,
    CAT_FEATURES,
    CITY_EN,
    FEATURE_GROUPS,
    PRODUCT_EN,
    add_horizon_features,
    build_feature_panel,
    compute_macro_drift_return,
)
from .models import (
    apply_ensemble,
    evaluate_predictions,
    fit_cqr_intervals,
    fit_model_by_name,
    optimize_ensemble_weights,
    pinball_loss,
    predict_cqr_prices,
    seasonal_naive_prices,
    tune_models,
)
from .plots import generate_all_plots
from .risk_and_budget import (
    build_family_loss_table,
    build_risk_tables,
    run_stress_tests,
)
from .splits import HORIZONS, get_horizon_splits

OUT_DIR = Path("reports/modeling")
MOD_DIR = Path("models/modeling")


def _feature_to_group(col: str) -> str:
    if col in CAT_FEATURES:
        return "categorical"
    for g, cols in FEATURE_GROUPS.items():
        if col in cols:
            return g
    return "other"


def _compute_shap_summary(
    cb_model: CatBoostRegressor, X_sample: pd.DataFrame, feature_cols: list[str]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute exact TreeSHAP values via CatBoost Pool and aggregate by domain feature group."""
    sample = X_sample[feature_cols]
    if len(sample) > 1500:
        sample = sample.sample(1500, random_state=42)
    pool = Pool(sample, cat_features=CAT_FEATURES)
    sv = cb_model.get_feature_importance(pool, type="ShapValues", thread_count=4)
    mean_abs = np.abs(sv[:, :-1]).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0

    group_totals: dict[str, float] = {}
    feat_rows = []
    for col, val in zip(feature_cols, mean_abs):
        g = _feature_to_group(col)
        group_totals[g] = group_totals.get(g, 0.0) + float(val)
        feat_rows.append(
            {
                "feature": col,
                "group": g,
                "mean_abs_shap": round(float(val), 6),
                "share_pct": round(float(100.0 * val / total), 2),
            }
        )
    feat_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    group_shares = {k: round(100.0 * v / total, 2) for k, v in group_totals.items()}
    return group_shares, feat_rows[:20]


def _run_ablation(
    df_h: pd.DataFrame,
    y: np.ndarray,
    split,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate CatBoost across 6 incremental feature subsets on identical splits."""
    base = CAT_FEATURES + FEATURE_GROUPS["price_history"]
    subsets = [
        ("price_only", base),
        ("+spatial", base + FEATURE_GROUPS["spatial_regional"]),
        ("+seasonality", base + FEATURE_GROUPS["spatial_regional"] + FEATURE_GROUPS["seasonality"]),
        ("+macro_fx", base + FEATURE_GROUPS["spatial_regional"] + FEATURE_GROUPS["seasonality"] + FEATURE_GROUPS["macro_fx"]),
        ("full_with_worldbank", ALL_MODEL_FEATURES),
    ]
    rows = []
    p_te = df_h.loc[split.test, "price"].to_numpy(dtype=np.float64)
    a_te = p_te * (1.0 + y[split.test])
    for name, cols in subsets:
        m = CatBoostRegressor(
            loss_function="MAE",
            iterations=100,
            depth=5,
            learning_rate=0.07,
            l2_leaf_reg=8.0,
            cat_features=CAT_FEATURES,
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ).fit(df_h.loc[split.train_full, cols], y[split.train_full])
        pred_p = np.maximum(0.01, p_te * (1.0 + m.predict(df_h.loc[split.test, cols])))
        ev = evaluate_predictions(a_te, pred_p, p_te)
        rows.append(
            {
                "horizon": split.horizon,
                "feature_set": name,
                "n_features": len(cols),
                "mae": round(ev["mae"], 4),
                "rmse": round(ev["rmse"], 4),
                "mape": round(ev["mape"], 4),
                "smape": round(ev["smape"], 4),
            }
        )
    return rows


def run_pipeline() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MOD_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Building leakage-free feature panel...", flush=True)
    base_df, price_pivot, raw_prices, ann_df, macro_df = build_feature_panel()
    last_week = price_pivot.index.max()
    last_date_str = str(raw_prices["date"].max().date())
    print(f"      Panel: {base_df.shape} | Latest week: {last_week.date()} | Latest raw date: {last_date_str}", flush=True)

    benchmark_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    city_err_rows: list[dict[str, Any]] = []
    prod_err_rows: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    ensemble_weights_all: dict[str, dict[str, float]] = {}
    best_params_all: dict[str, dict[str, Any]] = {}
    shap_groups_all: dict[str, dict[str, float]] = {}
    shap_top_all: dict[str, list[dict[str, Any]]] = {}

    live_X_by_h: dict[int, pd.DataFrame] = {}
    live_models_by_h: dict[int, dict[str, Any]] = {}
    weights_by_h: dict[int, dict[str, float]] = {}
    live_meta_ref: pd.DataFrame | None = None

    print("[2/5] Running 6-horizon temporal benchmark, ensemble, CQR, SHAP & ablation...", flush=True)
    for h in HORIZONS:
        th = time.time()
        df_h, y, end_dates, target_price = add_horizon_features(base_df, h, price_pivot)
        split = get_horizon_splits(df_h["week"], end_dates, y, h)

        X_tr_in = df_h.loc[split.tr_inner]
        y_tr_in = y[split.tr_inner]
        X_val = df_h.loc[split.val]
        y_val = y[split.val]
        p_val = X_val["price"].to_numpy(dtype=np.float64)

        X_tr_full = df_h.loc[split.train_full]
        y_tr_full = y[split.train_full]
        X_te = df_h.loc[split.test]
        y_te = y[split.test]
        p_te = X_te["price"].to_numpy(dtype=np.float64)
        actual_te = target_price[split.test]

        # 1. Compute strictly past-only econometric MacroDrift anchor
        anchor_all = compute_macro_drift_return(df_h, h)
        anchor_val = anchor_all[split.val]
        anchor_te = anchor_all[split.test]

        # 2. Tune base models strictly on inner validation
        best_params, val_preds, _ = tune_models(
            X_tr_in, y_tr_in, X_val, y_val, p_val, ALL_MODEL_FEATURES, seed=42
        )
        best_params_all[str(h)] = best_params

        # 3. Optimize convex ensemble weights on validation MAE with diversity prior
        w = optimize_ensemble_weights(val_preds, y_val, p_val, anchor_val, h)
        ensemble_weights_all[str(h)] = {k: round(v, 4) for k, v in w.items()}
        weights_by_h[h] = w
        ens_val_ret = apply_ensemble(val_preds, w, anchor_ret=anchor_val)

        # 4. Refit tuned models on train_full & evaluate on strict out-of-sample test
        test_preds_ret: dict[str, np.ndarray] = {}
        cb_eval = None
        for mname in ("Ridge", "CatBoost", "LightGBM", "XGBoost"):
            mdl = fit_model_by_name(mname, best_params[mname], X_tr_full, y_tr_full, ALL_MODEL_FEATURES, seed=42)
            pr = mdl.predict(X_te[ALL_MODEL_FEATURES])
            test_preds_ret[mname] = pr
            if mname == "CatBoost":
                cb_eval = mdl

        # Baselines
        sn_te_price = seasonal_naive_prices(X_te, price_pivot, h)
        model_price_preds = {
            "Persistence": p_te.copy(),
            "SeasonalNaive": sn_te_price,
            "MacroDrift": np.maximum(0.01, p_te * (1.0 + anchor_te)),
            "Ridge": np.maximum(0.01, p_te * (1.0 + test_preds_ret["Ridge"])),
            "CatBoost": np.maximum(0.01, p_te * (1.0 + test_preds_ret["CatBoost"])),
            "LightGBM": np.maximum(0.01, p_te * (1.0 + test_preds_ret["LightGBM"])),
            "XGBoost": np.maximum(0.01, p_te * (1.0 + test_preds_ret["XGBoost"])),
            "Ensemble": np.maximum(0.01, p_te * (1.0 + apply_ensemble(test_preds_ret, w, anchor_ret=anchor_te))),
        }

        naive_mape = evaluate_predictions(actual_te, model_price_preds["Persistence"], p_te)["mape"]
        for mname, pp in model_price_preds.items():
            ev = evaluate_predictions(actual_te, pp, p_te)
            benchmark_rows.append(
                {
                    "horizon": h,
                    "model": mname,
                    "train_n": int(split.train_full.sum()),
                    "val_n": int(split.val.sum()),
                    "test_n": int(split.test.sum()),
                    "test_cutoff": split.test_cutoff.date().isoformat(),
                    "mae": round(ev["mae"], 4),
                    "rmse": round(ev["rmse"], 4),
                    "mape": round(ev["mape"], 4),
                    "smape": round(ev["smape"], 4),
                    "directional_accuracy": round(ev["directional_accuracy"], 2),
                    "improvement_vs_naive_pct": round(100.0 * (naive_mape - ev["mape"]) / max(naive_mape, 1e-6), 2),
                }
            )

        # Error breakdown by city & product (Ensemble)
        ens_p = model_price_preds["Ensemble"]
        err_df = pd.DataFrame(
            {
                "city": X_te["city"].astype(str).to_numpy(),
                "product": X_te["product"].astype(str).to_numpy(),
                "price_now": p_te,
                "actual": actual_te,
                "pred": ens_p,
                "naive": p_te,
            }
        )
        for city, g in err_df.groupby("city", sort=True):
            ev_c = evaluate_predictions(g["actual"], g["pred"], g["price_now"])
            ev_n = evaluate_predictions(g["actual"], g["naive"], g["price_now"])
            city_err_rows.append(
                {
                    "horizon": h,
                    "city": city,
                    "city_en": CITY_EN.get(city, city),
                    "n": len(g),
                    "mae": round(ev_c["mae"], 3),
                    "mape": round(ev_c["mape"], 3),
                    "naive_mape": round(ev_n["mape"], 3),
                    "gain_pct": round(100.0 * (ev_n["mape"] - ev_c["mape"]) / max(ev_n["mape"], 1e-6), 2),
                }
            )
        for prod, g in err_df.groupby("product", sort=True):
            ev_p = evaluate_predictions(g["actual"], g["pred"], g["price_now"])
            ev_n = evaluate_predictions(g["actual"], g["naive"], g["price_now"])
            prod_err_rows.append(
                {
                    "horizon": h,
                    "product": prod,
                    "product_en": PRODUCT_EN.get(prod, prod),
                    "n": len(g),
                    "mae": round(ev_p["mae"], 3),
                    "mape": round(ev_p["mape"], 3),
                    "naive_mape": round(ev_n["mape"], 3),
                    "gain_pct": round(100.0 * (ev_n["mape"] - ev_p["mape"]) / max(ev_n["mape"], 1e-6), 2),
                }
            )

        # 5. Conformalized Quantile Regression (80% target coverage, centered around Ensemble)
        cqr = fit_cqr_intervals(
            X_tr_in, y_tr_in, X_val, y_val, X_val["product"], ALL_MODEL_FEATURES,
            ens_val_ret=ens_val_ret, alpha=0.20, seed=42
        )
        p10_te, p90_te, r10_te, r90_te = predict_cqr_prices(
            cqr, X_te, p_te, ens_p, X_te["product"], ALL_MODEL_FEATURES
        )
        cov_80 = float(100.0 * np.mean((actual_te >= p10_te) & (actual_te <= p90_te)))
        width_pct = float(100.0 * np.mean((p90_te - p10_te) / p_te))
        pb10 = pinball_loss(y_te, r10_te, 0.10)
        pb90 = pinball_loss(y_te, r90_te, 0.90)
        calibration_rows.append(
            {
                "horizon": h,
                "target_coverage_pct": 80.0,
                "empirical_coverage_pct": round(cov_80, 2),
                "avg_width_pct": round(width_pct, 2),
                "q_global_adj": round(cqr["q_global"], 5),
                "pinball_p10": round(pb10, 5),
                "pinball_p90": round(pb90, 5),
                "test_n": int(len(actual_te)),
            }
        )

        # 5. SHAP explainability on test set (CatBoost member)
        g_shares, top_feats = _compute_shap_summary(cb_eval, X_te, ALL_MODEL_FEATURES)
        shap_groups_all[str(h)] = g_shares
        shap_top_all[str(h)] = top_feats

        # 6. Feature ablation study on h in (1, 4, 12, 26, 52)
        if h in (1, 4, 12, 26, 52):
            ablation_rows.extend(_run_ablation(df_h, y, split, seed=42))

        # 7. Refit final production models on ALL available labeled data through Dec 2026
        all_valid = np.isfinite(y)
        live_mask = df_h["week"].eq(last_week)
        X_all = df_h.loc[all_valid]
        y_all = y[all_valid]
        X_live = df_h.loc[live_mask].sort_values(["city", "product"]).reset_index(drop=True)
        assert len(X_live) == 300

        refit_models: dict[str, Any] = {}
        live_preds_ret: dict[str, np.ndarray] = {}
        for mname in ("Ridge", "CatBoost", "LightGBM", "XGBoost"):
            mdl = fit_model_by_name(mname, best_params[mname], X_all, y_all, ALL_MODEL_FEATURES, seed=42)
            refit_models[mname] = mdl
            live_preds_ret[mname] = mdl.predict(X_live[ALL_MODEL_FEATURES])

        # Persist final CatBoost & ensemble bundle for this horizon
        refit_models["CatBoost"].save_model(str(MOD_DIR / f"catboost_h{h}.cbm"))
        joblib.dump(
            {
                "horizon": h,
                "models": {k: v for k, v in refit_models.items() if k != "CatBoost"},
                "weights": w,
                "cqr": cqr,
                "feature_cols": ALL_MODEL_FEATURES,
                "params": best_params,
            },
            MOD_DIR / f"bundle_h{h}.joblib",
        )

        p_now_live = X_live["price"].to_numpy(dtype=np.float64)
        anchor_live = compute_macro_drift_return(X_live, h)
        ens_live_ret = apply_ensemble(live_preds_ret, w, anchor_ret=anchor_live)
        p50_live = np.maximum(0.01, p_now_live * (1.0 + ens_live_ret))
        p10_live, p90_live, _, _ = predict_cqr_prices(
            cqr, X_live, p_now_live, p50_live, X_live["product"], ALL_MODEL_FEATURES
        )

        target_dt_str = (last_week + pd.Timedelta(weeks=h)).date().isoformat()
        for i, row in enumerate(X_live.itertuples()):
            forecast_rows.append(
                {
                    "city": str(row.city),
                    "city_en": CITY_EN.get(str(row.city), str(row.city)),
                    "product": str(row.product),
                    "product_en": PRODUCT_EN.get(str(row.product), str(row.product)),
                    "unit": str(row.unit),
                    "origin_date": last_date_str,
                    "horizon": h,
                    "target_date": target_dt_str,
                    "price_now": round(float(p_now_live[i]), 2),
                    "p10": round(float(p10_live[i]), 2),
                    "p50": round(float(p50_live[i]), 2),
                    "p90": round(float(p90_live[i]), 2),
                    "expected_change_pct": round(float(100.0 * (p50_live[i] / p_now_live[i] - 1.0)), 2),
                }
            )

        if h in (26, 52):
            live_X_by_h[h] = X_live
            live_models_by_h[h] = refit_models
            live_meta_ref = X_live[["city", "product", "price"]].copy()

        ens_mape = [r["mape"] for r in benchmark_rows if r["horizon"] == h and r["model"] == "Ensemble"][0]
        drift_mape = [r["mape"] for r in benchmark_rows if r["horizon"] == h and r["model"] == "MacroDrift"][0]
        live_med = float(np.median(ens_live_ret) * 100.0)
        print(
            f"      h={h:2d}w | Naive {naive_mape:.2f}% | Drift {drift_mape:.2f}% -> Ensemble {ens_mape:.2f}% | "
            f"CQR80 cov={cov_80:.1f}% | Live27 med={live_med:+.2f}% | w={ {k: round(v,2) for k,v in w.items() if v>0.01} } | "
            f"{time.time()-th:.1f}s",
            flush=True,
        )

    print("[3/5] Computing risk tiers, household loss, and macro stress tests...", flush=True)
    benchmark_df = pd.DataFrame(benchmark_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    calibration_df = pd.DataFrame(calibration_rows)
    forecast_df = pd.DataFrame(forecast_rows)

    risk_df, regional_df = build_risk_tables(forecast_df, price_pivot)
    family_df = build_family_loss_table(forecast_df)
    stress_data = run_stress_tests(
        live_X_by_h, live_meta_ref, live_models_by_h, weights_by_h, ALL_MODEL_FEATURES
    )

    shap_data = {
        "method": "CatBoost exact TreeSHAP on strict out-of-sample test sets",
        "group_shares_pct": shap_groups_all,
        "top_features": shap_top_all,
    }

    print("[4/5] Writing CSV/JSON reports...", flush=True)
    benchmark_df.to_csv(OUT_DIR / "benchmark_2027.csv", index=False)
    ablation_df.to_csv(OUT_DIR / "ablation_study.csv", index=False)
    calibration_df.to_csv(OUT_DIR / "interval_calibration.csv", index=False)
    pd.DataFrame(city_err_rows).to_csv(OUT_DIR / "city_error_breakdown.csv", index=False)
    pd.DataFrame(prod_err_rows).to_csv(OUT_DIR / "product_error_breakdown.csv", index=False)
    forecast_df.to_csv(OUT_DIR / "forecast_2027.csv", index=False)
    risk_df.to_csv(OUT_DIR / "risk_2027.csv", index=False)
    regional_df.to_csv(OUT_DIR / "regional_risk_2027.csv", index=False)
    family_df.to_csv(OUT_DIR / "family_loss_2027.csv", index=False)
    (OUT_DIR / "ensemble_weights.json").write_text(
        json.dumps({"weights": ensemble_weights_all, "best_params": best_params_all}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "shap_importance.json").write_text(
        json.dumps(shap_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT_DIR / "stress_test_2027.json").write_text(
        json.dumps(stress_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[5/5] Generating publication-quality charts...", flush=True)
    paths = generate_all_plots(
        benchmark_df, ablation_df, shap_data, regional_df, family_df, stress_data, price_pivot, forecast_df
    )
    for p in paths:
        print(f"      saved {p}", flush=True)
    print(f"[done] Full ML pipeline completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_pipeline()
