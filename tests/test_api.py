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
    assert client.get("/app.js").status_code == 200
