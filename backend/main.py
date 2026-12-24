"""Baga AI — FastAPI backend.

Іске қосу:  uvicorn backend.main:app --reload --port 8000
Swagger:    http://localhost:8000/docs
Frontend:   http://localhost:8000/
"""
from __future__ import annotations

import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import config as C
from src.analytics import market_analytics
from src.data_collection import read_source_info
from src.modeling.features import CITY_EN, PRODUCT_EN
from src.modeling.inference import BagaModelSuite
from src.predict import MAX_HORIZON, Forecaster

app = FastAPI(
    title="Baga AI API",
    description="Қазақстандағы азық-түлік бағасын болжау және отбасылық бюджетті жоспарлау.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000","http://127.0.0.1:8000"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def fc() -> Forecaster:
    try:
        return Forecaster()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@lru_cache(maxsize=1)
def suite() -> BagaModelSuite:
    try:
        return BagaModelSuite()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


# ------------------------------------------------------------------ схемалар
class PredictIn(BaseModel):
    city: str
    product: str
    horizon: int = Field(4, ge=1, le=MAX_HORIZON)
    model: str | None = None


class ExplainIn(BaseModel):
    horizon: int = Field(1, ge=1, le=MAX_HORIZON)
    city: str
    product: str
    model: str | None = None


class BudgetItem(BaseModel):
    product: str
    kg: float = Field(ge=0, le=10_000)


class BudgetIn(BaseModel):
    city: str
    budget: float = Field(ge=0, le=1e9)
    items: list[BudgetItem] = Field(min_length=1, max_length=20)
    weeks_ahead: int = Field(0, ge=0, le=MAX_HORIZON)
    model: str | None = None


class FamilyLossIn(BaseModel):
    city: str
    items: dict[str, float] | None = None


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    f = fc()
    return {"status": "ok", "best_model": f.best, "last_date": f.last_date.date().isoformat(),
            "data_source": read_source_info()}


@app.get("/overview")
def overview():
    f=fc()
    return dict(**f.direct,history={city+"_"+product:history(city,product,104)["points"]
        for city in C.CITIES for product in C.PRODUCTS})

@app.get("/history-file/{kind}")
def history_file(kind: str):
    from fastapi.responses import FileResponse
    files = {"monthly": C.DATA_DIR/"history/monthly.csv", "annual": C.DATA_DIR/"history/annual.csv"}
    if kind not in files:
        raise HTTPException(404, "Unknown series")
    return FileResponse(files[kind], filename=kind+".csv")

@app.get("/prices.csv")
def prices():
    from fastapi.responses import FileResponse
    return FileResponse(C.DATA_DIR/"official/prices.csv", filename="prices.csv")

@app.get("/cities")
def cities():
    return [{"id": c, "name_kz": C.CITY_KZ[c]} for c in C.CITIES]


@app.get("/products")
def products():
    return [{"id": p, "name_kz": C.PRODUCT_KZ[p]} for p in C.PRODUCTS]


@app.get("/history")
def history(city: str, product: str, weeks: int = Query(52, ge=4, le=500)):
    f = fc()
    _guard(f.check, city, product)
    g = f.group(city, product).tail(weeks)
    return {"city": city, "product": product,
            "points": [{"date": d.date().isoformat(), "price": float(p)}
                       for d, p in zip(g["Date"], g["Price"])]}


@app.get("/dataset")
def dataset(city: str | None = None, product: str | None = None,
            limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    df = fc().df
    if city:
        _guard(fc().check, city, C.PRODUCTS[0])
        df = df[df["City"] == city]
    if product:
        _guard(fc().check, C.CITIES[0], product)
        df = df[df["Product"] == product]
    df = df.sort_values(["Date", "City", "Product"], ascending=[False, True, True])
    page = df.iloc[offset: offset + limit]
    return {"total": int(len(df)), "offset": offset, "limit": limit,
            "rows": [{"date": r.Date.date().isoformat(), "city": r.City,
                      "product": r.Product, "price": float(r.Price)} for r in page.itertuples()]}


@app.get("/analytics")
def analytics():
    return market_analytics(fc().df)


@app.get("/metrics")
def metrics():
    return fc().metrics


@app.post("/predict")
def predict(body: PredictIn):
    return _guard(fc().forecast, body.city, body.product, body.horizon, body.model)


@app.post("/explain")
def explain(body: ExplainIn):
    return _guard(fc().explain, body.city, body.product, body.model, body.horizon)


@app.post("/budget")
def budget(body: BudgetIn):
    f = fc()
    _guard(f.check, body.city, C.PRODUCTS[0], body.model)
    rows, total, total_now = [], 0.0, 0.0
    for it in body.items:
        _guard(f.check, body.city, it.product)
        now = f.latest_price(body.city, it.product)
        if body.weeks_ahead > 0:
            price = f.forecast(body.city, it.product, body.weeks_ahead, body.model)["forecast"][-1]["price"]
        else:
            price = now
        cost, cost_now = price * it.kg, now * it.kg
        total += cost
        total_now += cost_now
        rows.append({"product": it.product, "name_kz": C.PRODUCT_KZ[it.product], "kg": it.kg,
                     "unit_price": round(price, 1), "unit_price_now": round(now, 1),
                     "cost": round(cost, 0)})
    remaining = body.budget - total
    status = "ok" if remaining >= 0 else "over"
    return {
        "city": body.city, "weeks_ahead": body.weeks_ahead, "budget": body.budget,
        "items": rows, "total": round(total, 0), "total_now": round(total_now, 0),
        "delta_vs_now": round(total - total_now, 0), "remaining": round(remaining, 0),
        "status": status,
        "message_kz": (
            "Жоспарланған шығын бюджетке сәйкес келеді." if status == "ok"
            else f"Бюджеттен {abs(remaining):,.0f} ₸ асып кетті.".replace(",", " ")
        ),
    }


@lru_cache(maxsize=1)
def _v2_history() -> dict:
    """Cached 2024–2026 monthly macro and city-product price history for /v2/overview."""
    import pandas as pd

    macro_df = pd.read_csv(C.DATA_DIR / "history" / "monthly.csv", parse_dates=["date"])
    macro_sub = macro_df[macro_df["date"] >= "2024-01-01"].copy()
    monthly_macro = []
    for _, row in macro_sub.iterrows():
        monthly_macro.append(
            {
                "date": row["date"].strftime("%Y-%m"),
                "cpi": None if pd.isna(row["cpi"]) else round(float(row["cpi"]), 2),
                "food": None if pd.isna(row["food"]) else round(float(row["food"]), 2),
                "usd": None if pd.isna(row["usd"]) else round(float(row["usd"]), 2),
                "brent": None if pd.isna(row["Crude oil, Brent"]) else round(float(row["Crude oil, Brent"]), 2),
            }
        )

    prices_df = pd.read_csv(C.DATA_DIR / "official" / "prices.csv", parse_dates=["date"])
    last_date = str(prices_df["date"].max().date())
    p_sub = prices_df[prices_df["date"] >= "2024-01-01"].copy()
    p_sub["ym"] = p_sub["date"].dt.strftime("%Y-%m")
    months = sorted(p_sub["ym"].unique().tolist())
    agg = p_sub.groupby(["city", "product", "ym"], as_index=False)["price"].mean()
    monthly_prices: dict[str, list[float | None]] = {}
    for (city, prod), g in agg.groupby(["city", "product"]):
        m = dict(zip(g["ym"], g["price"]))
        key = f"{CITY_EN.get(city, city)}|{PRODUCT_EN.get(prod, prod)}"
        monthly_prices[key] = [None if ym not in m else round(float(m[ym]), 2) for ym in months]

    return {
        "last_date": last_date,
        "months": months,
        "monthly_macro": monthly_macro,
        "monthly_prices": monthly_prices,
    }


# ------------------------------------------------------------------ 2027 ML Suite (/v2)
@app.get("/v2/overview")
def v2_overview():
    s = suite()
    hist = _v2_history()
    r52 = s.risk_df[s.risk_df["horizon"] == 52][
        ["city", "product", "risk_score", "risk_tier", "upside_p90_pct"]
    ]
    fc_merged = s.forecast_df.merge(r52, on=["city", "product"], how="left")
    return {
        "last_date": hist["last_date"],
        "months": hist["months"],
        "monthly_macro": hist["monthly_macro"],
        "monthly_prices": hist["monthly_prices"],
        "horizons": sorted(s.forecast_df["horizon"].unique().tolist()),
        "forecast": fc_merged.to_dict("records"),
        "regional_risk": s.get_regional_risk(),
        "family_loss": s.family_loss_df.to_dict("records"),
        "default_basket": s.default_basket(),
        "benchmark": s.get_benchmark(),
        "calibration": s.calibration_df.to_dict("records"),
        "shap": s.shap_data,
        "stress_tests": s.get_stress_tests(),
        "ensemble_weights": s.ensemble_weights.get("weights", {}),
    }


@app.get("/v2/forecast")
def v2_forecast(city: str, product: str):
    return _guard(suite().get_forecast, city, product)


@app.get("/v2/risk")
def v2_risk(horizon: int = Query(52, ge=1, le=52)):
    s = suite()
    items = s.risk_df[s.risk_df["horizon"] == horizon].sort_values("risk_score", ascending=False)
    return {
        "regional_risk": s.get_regional_risk(),
        "top_product_risks": items.head(30).to_dict("records"),
    }


@app.post("/v2/family-loss")
def v2_family_loss(body: FamilyLossIn):
    return _guard(suite().get_family_loss, body.city, body.items)


@app.get("/v2/stress-test")
def v2_stress_test():
    return suite().get_stress_tests()


# ------------------------------------------------------------------ статика (ең соңында)
C.FIG_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=C.REPORTS_DIR), name="reports")
app.mount("/", StaticFiles(directory=C.FRONTEND_DIR, html=True), name="frontend")
