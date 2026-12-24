"""ML модельдерін оқыту және салыстыру.

Іске қосу:  python -m src.train

Қадамдар: dataset -> тазалау -> feature -> хронологиялық бөлу (70/15/15) ->
гиперпараметрлерді VALIDATION-да таңдау -> train+val-да қайта оқыту -> TEST-те бағалау ->
production үшін барлық деректермен қайта оқыту -> метрика/график/модель сақтау.
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import evaluate as ev
from .data_collection import get_dataset, read_source_info
from .explain import grouped_permutation_importance
from .features import FEATURES, build_features
from .preprocessing import clean

SLUG = {"Ridge": "ridge", "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting"}

GRIDS = {
    "Ridge": (
        lambda **p: make_pipeline(StandardScaler(), Ridge(**p)),
        [{"alpha": a} for a in (0.1, 1, 10, 100, 1000)],
    ),
    "Random Forest": (
        lambda **p: RandomForestRegressor(n_estimators=300, random_state=C.SEED, n_jobs=3, **p),
        [{"max_depth": d, "min_samples_leaf": l} for d in (8, 12, None) for l in (1, 3, 5)],
    ),
    "Gradient Boosting": (
        lambda **p: GradientBoostingRegressor(n_estimators=300, random_state=C.SEED, **p),
        [{"learning_rate": lr, "max_depth": d} for lr in (0.03, 0.1) for d in (2, 3)],
    ),
}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def main(verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    for d in (C.MODELS_DIR, C.REPORTS_DIR, C.FIG_DIR, C.PROC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1) деректер
    raw = get_dataset()
    source = read_source_info()
    df, prep_report = clean(raw)
    df.to_csv(C.CLEAN_CSV, index=False)
    feat = build_features(df)
    log(f"[data] {source['type']} | таза жазба: {len(df)} | feature жолдары: {len(feat)}")

    # 2) бөлу
    tr, va, te, split_info = ev.chronological_split(feat)
    assert tr["Date"].max() < va["Date"].min() <= va["Date"].max() < te["Date"].min()
    Xtr, ytr = tr[FEATURES], tr["Price"]
    Xva, yva = va[FEATURES], va["Price"]
    Xte, yte = te[FEATURES], te["Price"]
    Xtv, ytv = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
    Xall, yall = feat[FEATURES], feat["Price"]

    results: dict[str, dict] = {
        "Naive Baseline": {
            "val_mae": ev.mae(yva, Xva["lag_1"]), "val_mape": ev.mape(yva, Xva["lag_1"]),
            "test_mae": ev.mae(yte, Xte["lag_1"]), "test_mape": ev.mape(yte, Xte["lag_1"]),
            "params": {},
        }
    }
    test_models, test_pred = {}, {}
    bands = {}

    # 3) модельдер
    for name, (make, grid) in GRIDS.items():
        best_v, best_p = None, None
        for p in grid:
            v = ev.mae(yva, make(**p).fit(Xtr, ytr).predict(Xva))
            if best_v is None or v < best_v:
                best_v, best_p = v, p
        m_tv = make(**best_p).fit(Xtv, ytv)  # train+val
        pva = make(**best_p).fit(Xtr, ytr).predict(Xva)
        bands[name] = float(np.quantile(abs(yva-pva)/np.maximum(1,pva),.8))
        pte = m_tv.predict(Xte)
        results[name] = {
            "val_mae": ev.mae(yva, pva), "val_mape": ev.mape(yva, pva),
            "test_mae": ev.mae(yte, pte), "test_mape": ev.mape(yte, pte),
            "params": best_p,
        }
        test_models[name], test_pred[name] = m_tv, pte
        joblib.dump(make(**best_p).fit(Xall, yall), C.MODELS_DIR / f"{SLUG[name]}.joblib")
        log(f"[{name}] val MAE {best_v:.2f} | test MAE {results[name]['test_mae']:.2f} "
            f"| test MAPE {results[name]['test_mape']:.2f}% | {best_p}")

    log(f"[Naive Baseline] test MAE {results['Naive Baseline']['test_mae']:.2f} "
        f"| test MAPE {results['Naive Baseline']['test_mape']:.2f}%")

    # 4) ең жақсы ML моделі — VALIDATION бойынша (test-ке қарап таңдалмайды)
    best = min(GRIDS, key=lambda n: results[n]["val_mae"])
    naive = results["Naive Baseline"]
    for n, r in results.items():
        r["mae_improvement_vs_naive_pct"] = (naive["test_mae"] - r["test_mae"]) / naive["test_mae"] * 100
        r["mape_improvement_vs_naive_pct"] = (naive["test_mape"] - r["test_mape"]) / naive["test_mape"] * 100
    best_on_test = min(results, key=lambda n: results[n]["test_mae"])

    # 5) түсіндіру және қосымша талдау
    importance = grouped_permutation_importance(test_models[best], Xte, yte)
    pred_df = te[["Date", "City", "Product", "Price"]].copy()
    pred_df["Pred"] = test_pred[best]
    pred_df["Naive"] = Xte["lag_1"].to_numpy()
    pred_df.to_csv(C.REPORTS_DIR / "test_predictions.csv", index=False)

    by_product = {p: ev.mae(g["Price"], g["Pred"]) for p, g in pred_df.groupby("Product")}
    by_city = {c: ev.mae(g["Price"], g["Pred"]) for c, g in pred_df.groupby("City")}

    ev.plot_price_trends(df)
    ev.plot_model_comparison(results)
    ev.plot_actual_vs_pred(pred_df, best)
    ev.plot_importance(importance, best)
    ev.plot_seasonality(df)

    metrics = {
        "data_source": source,
        "preprocessing": prep_report,
        "n_records": int(len(df)),
        "n_weeks": int(df["Date"].nunique()),
        "n_cities": int(df["City"].nunique()),
        "n_products": int(df["Product"].nunique()),
        "features": FEATURES,
        "split": split_info,
        "results": results,
        "best_model": best,
        "best_model_on_test": best_on_test,
        "selection_note": "Ең жақсы модель VALIDATION MAE бойынша таңдалды; test тек соңғы бағалауға қолданылды.",
        "feature_importance": importance,
        "mae_by_product": by_product,
        "mae_by_city": by_city,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    C.METRICS_JSON.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8"
    )
    meta = {
        "best_model": best,
        "bands": bands,
        "models": {n: f"{SLUG[n]}.joblib" for n in GRIDS},
    }
    C.META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[done] best (val) = {best}; best (test) = {best_on_test}; {time.time() - t0:.1f}s")
    return metrics


if __name__ == "__main__":
    main()
    from .direct import run
    run()
