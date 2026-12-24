import json

import pytest

from src import config as C
from src.predict import Forecaster


@pytest.fixture(scope="module")
def fc():
    return Forecaster()


def test_metrics_file_is_consistent():
    m = json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))
    assert m["n_records"] == 3105
    for name in ("Naive Baseline", "Ridge", "Random Forest", "Gradient Boosting"):
        r = m["results"][name]
        assert r["test_mae"] > 0 and r["test_mape"] > 0
    assert m["best_model"] in ("Ridge", "Random Forest", "Gradient Boosting")


def test_prediction_returns_reasonable_values(fc):
    out = fc.forecast("Almaty", "Potato", horizon=6)
    assert len(out["forecast"]) == 6
    last = out["last_price"]
    for f in out["forecast"]:
        assert 0.5 * last < f["price"] < 1.5 * last
        assert f["low"] <= f["price"] <= f["high"]


@pytest.mark.parametrize("model", ["Ridge", "Random Forest", "Gradient Boosting"])
def test_all_models_predict_and_explain(fc, model):
    p = fc.forecast("Shymkent", "Cabbage", 2, model)
    assert p["model"] == model and p["forecast"][0]["price"] > 0
    e = fc.explain("Shymkent", "Cabbage", model)
    # base + үлестер = болжам (аддитивтілік)
    assert abs(e["base_value"] + sum(c["value"] for c in e["contributions"]) - e["prediction"]) < 0.5


def test_invalid_inputs(fc):
    with pytest.raises(ValueError):
        fc.forecast("Paris", "Potato")
    with pytest.raises(ValueError):
        fc.forecast("Almaty", "Milk")
    with pytest.raises(ValueError):
        fc.forecast("Almaty", "Potato", horizon=0)
    with pytest.raises(ValueError):
        fc.forecast("Almaty", "Potato", model="Magic")
