"""FastAPI inference service: probability and three local TreeSHAP factors."""

from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from heart_risk.artifacts import load_bundle
from heart_risk.data import FEATURES, feature_frame
from heart_risk.explain import base_value, check_additivity, shap_matrix, top_factors

app = FastAPI(title="Heart Risk XAI", version="0.1.0", description="Démonstrateur pédagogique, non validé pour l'usage clinique.")


class PatientFeatures(BaseModel):
    age: float = Field(ge=0, le=120)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(ge=50, le=300)
    chol: float = Field(ge=0, le=1000)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(ge=20, le=300)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=-5, le=15)
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3] | None = None
    thal: Literal[3, 6, 7] | None = None


@app.get("/health")
def health() -> dict:
    try:
        bundle = load_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Artefacts indisponibles: {type(exc).__name__}") from exc
    return {"status": "ready", "run_id": bundle.run_id}


@app.post("/predict")
def predict(patient: PatientFeatures) -> dict:
    try:
        bundle = load_bundle()
        row = feature_frame(pd.DataFrame([patient.model_dump()]))
        values = shap_matrix(bundle.explainer, row)
        check_additivity(bundle.model, bundle.explainer, row, values)
        probability = float(bundle.model.predict_proba(row)[0, 1])
        return {
            "risk_probability": probability,
            "risk_class": int(probability >= 0.5),
            "threshold": 0.5,
            "base_value_log_odds": base_value(bundle.explainer),
            "top_factors": top_factors(values, row),
            "model_run_id": bundle.run_id,
            "explanation_unit": "log-odds",
            "clinical_use": "educational_only",
        }
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=f"Artefacts ou explication invalides: {exc}") from exc
