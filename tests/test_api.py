import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_and_lists():
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/cities").json()) == 3
    assert len(client.get("/products").json()) == 5


def test_history_and_dataset():
    r = client.get("/history", params={"city": "Almaty", "product": "Potato", "weeks": 10}).json()
    assert len(r["points"]) == 10
    d = client.get("/dataset", params={"city": "Astana", "limit": 5}).json()
    assert d["total"] == 207 * 5 and len(d["rows"]) == 5


def test_predict_ok_and_invalid():
    r = client.post("/predict", json={"city": "Astana", "product": "Sugar", "horizon": 4})
    assert r.status_code == 200 and len(r.json()["forecast"]) == 4
    assert client.post("/predict", json={"city": "Nowhere", "product": "Sugar"}).status_code == 422
    assert client.post("/predict", json={"city": "Astana", "product": "Sugar", "horizon": 999}).status_code == 422


def test_budget_calculation():
    items = [{"product": "Potato", "kg": 10}, {"product": "Sugar", "kg": 3}]
    r = client.post("/budget", json={"city": "Almaty", "budget": 100000, "items": items}).json()
    expected = sum(i["unit_price"] * i["kg"] for i in r["items"])
    assert abs(r["total"] - expected) <= 1
    assert r["status"] == "ok" and abs(r["remaining"] - (100000 - r["total"])) <= 1
    tiny = client.post("/budget", json={"city": "Almaty", "budget": 100, "items": items}).json()
    assert tiny["status"] == "over" and tiny["remaining"] < 0


def test_budget_future_and_invalid():
    items = [{"product": "Potato", "kg": 5}]
    r = client.post("/budget", json={"city": "Almaty", "budget": 5000, "items": items, "weeks_ahead": 4})
    assert r.status_code == 200 and "delta_vs_now" in r.json()
    assert client.post("/budget", json={"city": "Almaty", "budget": 1, "items": [{"product": "Milk", "kg": 1}]}).status_code == 422
    assert client.post("/budget", json={"city": "Almaty", "budget": 1, "items": [{"product": "Potato", "kg": -5}]}).status_code == 422


def test_explain_metrics_analytics_and_frontend():
    e = client.post("/explain", json={"city": "Almaty", "product": "Onion"}).json()
    assert e["contributions"] and e["global_importance"] and e["disclaimer_kz"]
    assert "results" in client.get("/metrics").json()
    a = client.get("/analytics").json()
    assert set(a["latest"]) == {"Potato", "Onion", "Carrot", "Sugar", "Cabbage"}
    assert client.get("/").status_code == 200
    assert client.get("/three.min.js").status_code == 200


def test_v2_2027_ml_endpoints():
    ov = client.get("/v2/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert data["horizons"] == [1, 4, 12, 26, 39, 52]
    assert len(data["regional_risk"]) == 20
    assert len(data["family_loss"]) == 20
    assert len(data["forecast"]) == 300 * 6
    assert data["last_date"] == "2026-12-15"
    assert len(data["monthly_macro"]) >= 30
    assert len(data["monthly_prices"]) == 300

    fc = client.get("/v2/forecast", params={"city": "Алматы", "product": "Картоп"})
    assert fc.status_code == 200 and len(fc.json()["trajectory"]) == 6
    assert client.get("/v2/forecast", params={"city": "Nowhere", "product": "Картоп"}).status_code == 422

    risk = client.get("/v2/risk")
    assert risk.status_code == 200 and len(risk.json()["regional_risk"]) == 20

    loss_def = client.post("/v2/family-loss", json={"city": "Астана"})
    assert loss_def.status_code == 200 and loss_def.json()["baseline_monthly_kzt"] > 0

    loss_cust = client.post("/v2/family-loss", json={"city": "Астана", "items": {"Картоп": 10, "Нан": 5}})
    assert loss_cust.status_code == 200 and loss_cust.json()["baseline_monthly_kzt"] > 0

    st = client.get("/v2/stress-test")
    assert st.status_code == 200 and "h52" in st.json()["scenarios"]
