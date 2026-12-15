import pytest
from fastapi.testclient import TestClient

from api import service
from api.main import app
from src.inference.assessment import assess
from src.inference.predictor import ArtifactsUnavailable

client = TestClient(app, raise_server_exceptions=False)


def rows(sample, n):
    d = sample.head(n).astype(object)
    return d.where(d.notna(), None).to_dict("records")


def test_health_info_schema(predictor):
    assert client.get("/health").json()["model_ready"] is True
    i = client.get("/model-info").json()
    assert i["model_version"] == predictor.version and i["test_metrics"]["loans"] > 1000
    assert len(client.get("/schema").json()["fields"]) == 17 and client.get("/docs").status_code == 200


def test_same_customer_same_answer_in_form_batch_and_api(customer, predictor, assumptions, policies, sample):
    import pandas as pd
    form = assess(predictor, pd.DataFrame([customer]), assumptions, policies["Balanced"])[0].iloc[0]
    api = client.post("/predict", json={"customer": customer}).json()
    other = client.post("/predict-batch", json={"customers": [*rows(sample, 5), customer]}).json()["results"][-1]
    for k in ("predicted_pd", "expected_credit_loss", "expected_profit"):
        assert api["assessment"][k] == pytest.approx(form[k], rel=1e-9) and other[k] == pytest.approx(form[k], rel=1e-9)
    assert api["assessment"]["policy_status"] == form["policy_status"] and api["increasing"] and api["explanation"]


def test_validation_errors(customer):
    for bad in ({"fico_score": 950}, {"annual_inc": -5}, {"purpose": "yacht"}, {"default_probability": .1}, {"dti": "abc"}):
        assert client.post("/predict", json={"customer": {**customer, **bad}}).status_code == 422
    c = dict(customer)
    c.pop("fico_score")
    assert client.post("/predict", json={"customer": c}).status_code == 422
    assert client.post("/predict-batch", json={"customers": []}).status_code == 422


def test_batch_reports_duplicates(customer):
    r = client.post("/predict-batch", json={"customers": [customer, customer]}).json()
    assert len(r["results"]) == 1 and "duplicate" in r["invalid"][0]["problem"]


def test_what_if(customer):
    r = client.post("/what-if", json={"customer": customer, "changes": {"loan_amnt": 8000}}).json()
    assert r["change"]["predicted_pd"] < 0 and r["change"]["expected_credit_loss"] < 0
    assert client.post("/what-if", json={"customer": customer, "changes": {"nope": 1}}).status_code == 422


def test_portfolio_optimize_stress(sample):
    c = rows(sample, 200)
    p = client.post("/portfolio", json={"customers": c}).json()
    assert p["kpis"]["customers"] == 200 and len(p["policies"]) == 3
    o = client.post("/optimize", json={"customers": c, "budget": 500000, "max_portfolio_pd": .1}).json()
    assert o["proven_optimal"] and o["capital_allocated"] <= 500000 and o["portfolio_pd"] <= .1 and len(o["selected_ids"]) == o["selected"]
    s = client.post("/stress-test", json={"customers": c, "scenarios": [{"name": "x", "pd_multiplier": 2}]}).json()
    assert s["scenarios"][0]["expected_profit_change"] < 0


def test_body_limit():
    assert client.post("/predict", content=b"x" * 10_000_001).status_code == 413


def test_missing_model_returns_503(monkeypatch, customer):
    def fail():
        raise ArtifactsUnavailable("No trained model found.")
    monkeypatch.setattr(service, "_load", fail)
    assert client.post("/predict", json={"customer": customer}).status_code == 503
    assert client.get("/health").json()["model_ready"] is False
