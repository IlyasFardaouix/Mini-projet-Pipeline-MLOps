from fastapi.testclient import TestClient
import pandas as pd

from app import app
from heart_risk.artifacts import load_bundle


def test_predict_returns_probability_and_three_factors(trained_run, monkeypatch):
    output, manifest = trained_run
    monkeypatch.setenv("HEART_RISK_MANIFEST", str(output / "latest_run.json"))
    load_bundle.cache_clear()
    sample = pd.read_csv(output / "holdout_samples.csv").iloc[0].drop("target").to_dict()
    response = TestClient(app).post("/predict", json=sample)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert 0 <= payload["risk_probability"] <= 1
    assert payload["model_run_id"] == manifest["run_id"]
    assert payload["explanation_unit"] == "log-odds"
    assert len(payload["top_factors"]) == 3
    assert [x["feature"] for x in payload["top_factors"]] == sorted(
        [x["feature"] for x in payload["top_factors"]],
        key=lambda name: (-abs(next(x["shap_log_odds"] for x in payload["top_factors"] if x["feature"] == name)), name),
    )
    bad = sample | {"cp": 9}
    assert TestClient(app).post("/predict", json=bad).status_code == 422
