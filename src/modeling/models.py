"""Candidate models, validation-tuned stacking ensemble, and Conformalized Quantile Regression."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import CAT_FEATURES

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


def evaluate_predictions(
    actual: np.ndarray, pred: np.ndarray, current_price: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, sMAPE, and directional accuracy (%) in price space."""
    actual = np.asarray(actual, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    curr = np.asarray(current_price, dtype=np.float64)
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(100.0 * np.mean(np.abs(err) / np.maximum(actual, 1e-6)))
    smape = float(
        100.0 * np.mean(2.0 * np.abs(err) / np.maximum(np.abs(actual) + np.abs(pred), 1e-6))
    )
    actual_move = actual - curr
    pred_move = pred - curr
    nonzero = actual_move != 0
    if nonzero.any():
        dir_acc = float(100.0 * np.mean(np.sign(pred_move[nonzero]) == np.sign(actual_move[nonzero])))
    else:
        dir_acc = float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "smape": smape,
        "directional_accuracy": dir_acc,
    }


def seasonal_naive_prices(
    df: pd.DataFrame, price_pivot: pd.DataFrame, h: int
) -> np.ndarray:
    """Seasonal naive forecast: price_t * (price_{t+h-52} / price_{t-52}), fallback to price_t."""
    p_now = df["price"].to_numpy(dtype=np.float64)
    mi = pd.MultiIndex.from_arrays(
        [df["week"], df["city"].astype(str), df["product"].astype(str)]
    )
    p_lag52 = price_pivot.shift(52).stack([0, 1], future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    if h == 52:
        # 52 weeks ahead from t is same week of year as t; seasonal ratio cancels to 1, use persistence
        return p_now.copy()
    p_target_lag52 = (
        price_pivot.shift(52 - h).stack([0, 1], future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    )
    ratio = p_target_lag52 / p_lag52
    valid = np.isfinite(ratio) & (ratio > 0.25) & (ratio < 4.0)
    # Use direct lagged target price if ratio missing but lag exists
    out = np.where(valid, p_now * ratio, p_now)
    return out


def _make_ridge(num_cols: list[str], alpha: float) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("reg", Ridge(alpha=alpha))])


def _make_catboost(params: dict[str, Any], seed: int = 42) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="MAE",
        cat_features=CAT_FEATURES,
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
        **params,
    )


def _make_lightgbm(params: dict[str, Any], seed: int = 42) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        random_state=seed,
        n_jobs=4,
        verbose=-1,
        **params,
    )


def _make_xgboost(params: dict[str, Any], seed: int = 42) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:absoluteerror",
        enable_categorical=True,
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
        verbosity=0,
        **params,
    )


RIDGE_GRID = [50.0, 200.0, 1000.0, 5000.0]

CB_GRID = [
    {"depth": 4, "learning_rate": 0.06, "iterations": 90, "l2_leaf_reg": 6.0},
    {"depth": 5, "learning_rate": 0.08, "iterations": 90, "l2_leaf_reg": 6.0},
    {"depth": 5, "learning_rate": 0.06, "iterations": 140, "l2_leaf_reg": 10.0},
    {"depth": 4, "learning_rate": 0.05, "iterations": 150, "l2_leaf_reg": 12.0},
]

LGB_GRID = [
    {"num_leaves": 15, "max_depth": 4, "learning_rate": 0.05, "n_estimators": 100, "min_child_samples": 70, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 8.0},
    {"num_leaves": 20, "max_depth": 5, "learning_rate": 0.05, "n_estimators": 120, "min_child_samples": 60, "colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 10.0},
    {"num_leaves": 12, "max_depth": 4, "learning_rate": 0.04, "n_estimators": 150, "min_child_samples": 90, "colsample_bytree": 0.75, "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 12.0},
]

XGB_GRID = [
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 100, "min_child_weight": 40, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 120, "min_child_weight": 35, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 12.0},
    {"max_depth": 4, "learning_rate": 0.04, "n_estimators": 150, "min_child_weight": 50, "subsample": 0.75, "colsample_bytree": 0.75, "reg_lambda": 15.0},
]


def _val_mae_ret(y_val: np.ndarray, pred_val: np.ndarray, price_val: np.ndarray) -> float:
    return float(np.mean(np.abs((pred_val - y_val) * price_val)))


def tune_models(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    price_val: np.ndarray,
    feature_cols: list[str],
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, float]]:
    """Tune Ridge, CatBoost, LightGBM, XGBoost strictly on validation MAE.

    Returns (best_params, val_preds, val_maes).
    """
    num_cols = [c for c in feature_cols if c not in CAT_FEATURES]
    best_params: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}
    val_maes: dict[str, float] = {}

    # 1. Ridge
    best_loss, best_a, best_p = float("inf"), RIDGE_GRID[0], None
    for alpha in RIDGE_GRID:
        m = _make_ridge(num_cols, alpha).fit(X_tr[feature_cols], y_tr)
        pv = m.predict(X_val[feature_cols])
        loss = _val_mae_ret(y_val, pv, price_val)
        if loss < best_loss:
            best_loss, best_a, best_p = loss, alpha, pv
    best_params["Ridge"] = {"alpha": best_a}
    val_preds["Ridge"] = best_p
    val_maes["Ridge"] = best_loss

    # 2. CatBoost
    best_loss, best_cfg, best_p = float("inf"), CB_GRID[0], None
    for cfg in CB_GRID:
        m = _make_catboost(cfg, seed=seed).fit(X_tr[feature_cols], y_tr)
        pv = m.predict(X_val[feature_cols])
        loss = _val_mae_ret(y_val, pv, price_val)
        if loss < best_loss:
            best_loss, best_cfg, best_p = loss, cfg, pv
    best_params["CatBoost"] = best_cfg
    val_preds["CatBoost"] = best_p
    val_maes["CatBoost"] = best_loss

    # 3. LightGBM
    best_loss, best_cfg, best_p = float("inf"), LGB_GRID[0], None
    for cfg in LGB_GRID:
        m = _make_lightgbm(cfg, seed=seed).fit(X_tr[feature_cols], y_tr)
        pv = m.predict(X_val[feature_cols])
        loss = _val_mae_ret(y_val, pv, price_val)
        if loss < best_loss:
            best_loss, best_cfg, best_p = loss, cfg, pv
    best_params["LightGBM"] = best_cfg
    val_preds["LightGBM"] = best_p
    val_maes["LightGBM"] = best_loss

    # 4. XGBoost
    best_loss, best_cfg, best_p = float("inf"), XGB_GRID[0], None
    for cfg in XGB_GRID:
        m = _make_xgboost(cfg, seed=seed).fit(X_tr[feature_cols], y_tr)
        pv = m.predict(X_val[feature_cols])
        loss = _val_mae_ret(y_val, pv, price_val)
        if loss < best_loss:
            best_loss, best_cfg, best_p = loss, cfg, pv
    best_params["XGBoost"] = best_cfg
    val_preds["XGBoost"] = best_p
    val_maes["XGBoost"] = best_loss

    return best_params, val_preds, val_maes


def fit_model_by_name(
    name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list[str],
    seed: int = 42,
):
    num_cols = [c for c in feature_cols if c not in CAT_FEATURES]
    if name == "Ridge":
        return _make_ridge(num_cols, params["alpha"]).fit(X[feature_cols], y)
    if name == "CatBoost":
        return _make_catboost(params, seed=seed).fit(X[feature_cols], y)
    if name == "LightGBM":
        return _make_lightgbm(params, seed=seed).fit(X[feature_cols], y)
    if name == "XGBoost":
        return _make_xgboost(params, seed=seed).fit(X[feature_cols], y)
    raise ValueError(f"Unknown model name: {name}")


ENSEMBLE_MEMBERS = ["CatBoost", "LightGBM", "XGBoost", "Ridge", "MacroDrift", "Persistence"]


def _horizon_weight_prior(h: int) -> np.ndarray:
    """Domain-informed diversity prior over ENSEMBLE_MEMBERS (never uses test data)."""
    if h <= 4:
        return np.array([0.40, 0.35, 0.20, 0.00, 0.00, 0.05], dtype=np.float64)
    if h <= 12:
        return np.array([0.55, 0.20, 0.15, 0.00, 0.05, 0.05], dtype=np.float64)
    if h <= 26:
        return np.array([0.55, 0.10, 0.05, 0.00, 0.25, 0.05], dtype=np.float64)
    if h <= 39:
        return np.array([0.25, 0.10, 0.05, 0.00, 0.60, 0.00], dtype=np.float64)
    return np.array([0.20, 0.10, 0.05, 0.05, 0.60, 0.00], dtype=np.float64)


def optimize_ensemble_weights(
    val_preds: dict[str, np.ndarray],
    y_val: np.ndarray,
    price_val: np.ndarray,
    anchor_val: np.ndarray,
    h: int,
) -> dict[str, float]:
    """Optimize non-negative convex weights summing to 1 strictly on validation MAE
    with L2 shrinkage toward a horizon-appropriate diversity prior.
    """
    P = np.column_stack(
        [
            val_preds["CatBoost"],
            val_preds["LightGBM"],
            val_preds["XGBoost"],
            val_preds["Ridge"],
            anchor_val,
            np.zeros_like(y_val),  # Persistence shrinkage anchor
        ]
    )
    w_prior = _horizon_weight_prior(h)
    reg = 0.015 if h <= 12 else 0.06
    mean_p = float(np.mean(price_val)) or 1.0

    def objective(w: np.ndarray) -> float:
        blend = P @ w
        norm_mae = float(np.mean(np.abs((blend - y_val) * price_val))) / mean_p
        return norm_mae + reg * float(np.sum((w - w_prior) ** 2))

    res = minimize(
        objective,
        x0=w_prior.copy(),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(ENSEMBLE_MEMBERS),
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-9, "maxiter": 300},
    )
    w = np.clip(res.x if res.success else w_prior, 0.0, 1.0)
    w = w / np.sum(w)
    return {m: float(w[i]) for i, m in enumerate(ENSEMBLE_MEMBERS)}


def apply_ensemble(
    preds_dict: dict[str, np.ndarray],
    weights: dict[str, float],
    anchor_ret: np.ndarray | None = None,
) -> np.ndarray:
    out = np.zeros_like(next(iter(preds_dict.values())), dtype=np.float64)
    for member, w in weights.items():
        if member == "Persistence" or w <= 0.0:
            continue
        if member == "MacroDrift":
            if anchor_ret is not None:
                out += w * anchor_ret
            continue
        out += w * preds_dict[member]
    return out


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def fit_cqr_intervals(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    products_val: pd.Series,
    feature_cols: list[str],
    ens_val_ret: np.ndarray | None = None,
    alpha: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit regularized LightGBM quantile models (10%/90%) and calibrate conformal scores
    centered around the ensemble prediction on validation set.
    """
    q_params = dict(
        num_leaves=15,
        max_depth=4,
        learning_rate=0.05,
        n_estimators=120,
        min_child_samples=80,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    q_lo = LGBMRegressor(objective="quantile", alpha=alpha / 2.0, **q_params).fit(X_tr[feature_cols], y_tr)
    q_hi = LGBMRegressor(objective="quantile", alpha=1.0 - alpha / 2.0, **q_params).fit(X_tr[feature_cols], y_tr)

    lo_val = q_lo.predict(X_val[feature_cols])
    hi_val = q_hi.predict(X_val[feature_cols])
    lo_val, hi_val = np.minimum(lo_val, hi_val), np.maximum(lo_val, hi_val)

    if ens_val_ret is not None:
        # Center the learned quantile spread around the ensemble point forecast
        shift = ens_val_ret - 0.5 * (lo_val + hi_val)
        lo_val = lo_val + shift
        hi_val = hi_val + shift

    scores = np.maximum(lo_val - y_val, y_val - hi_val)
    n_global = len(scores)
    q_level_global = min(1.0, (1.0 - alpha) * (n_global + 1.0) / n_global)
    q_global = float(np.quantile(scores, q_level_global))

    # Per-product finite-sample conformity quantile blended with global for small-sample stability
    q_by_product: dict[str, float] = {}
    prod_arr = products_val.astype(str).to_numpy()
    for p in np.unique(prod_arr):
        ps = scores[prod_arr == p]
        n_p = len(ps)
        if n_p >= 20:
            lvl = min(1.0, (1.0 - alpha) * (n_p + 1.0) / n_p)
            qp = float(np.quantile(ps, lvl))
            shrink = n_p / (n_p + 150.0)
            q_by_product[str(p)] = float(shrink * qp + (1.0 - shrink) * q_global)
        else:
            q_by_product[str(p)] = q_global

    return {
        "q_lo_model": q_lo,
        "q_hi_model": q_hi,
        "q_global": q_global,
        "q_by_product": q_by_product,
        "alpha": alpha,
        "centered": ens_val_ret is not None,
    }


def predict_cqr_prices(
    cqr: dict[str, Any],
    X: pd.DataFrame,
    current_price: np.ndarray,
    p50_price: np.ndarray,
    products: pd.Series,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (p10_price, p90_price, r10_adj, r90_adj) with monotonic clipping."""
    lo_raw = cqr["q_lo_model"].predict(X[feature_cols])
    hi_raw = cqr["q_hi_model"].predict(X[feature_cols])
    lo_raw, hi_raw = np.minimum(lo_raw, hi_raw), np.maximum(lo_raw, hi_raw)

    if cqr.get("centered", False):
        ens_ret = p50_price / np.maximum(current_price, 1e-6) - 1.0
        shift = ens_ret - 0.5 * (lo_raw + hi_raw)
        lo_raw = lo_raw + shift
        hi_raw = hi_raw + shift

    adj = products.astype(str).map(cqr["q_by_product"]).fillna(cqr["q_global"]).to_numpy(dtype=np.float64)
    r10 = lo_raw - adj
    r90 = hi_raw + adj

    p10 = np.maximum(0.01, current_price * (1.0 + r10))
    p90 = np.maximum(p10, current_price * (1.0 + r90))
    # Enforce monotonic p10 <= p50 <= p90
    p10 = np.minimum(p10, p50_price)
    p90 = np.maximum(p90, p50_price)
    return p10, p90, r10, r90
