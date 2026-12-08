"""SHAP checks and stable factor ranking in raw XGBoost margin space."""

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import FEATURES


def shap_matrix(explainer: object, features: pd.DataFrame) -> np.ndarray:
    values = np.asarray(explainer(features).values, dtype=float)
    if values.shape != (len(features), len(FEATURES)):
        raise ValueError(f"Forme SHAP inattendue: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("SHAP contient une valeur non finie")
    return values


def base_value(explainer: object) -> float:
    value = np.asarray(explainer.expected_value, dtype=float)
    if value.size != 1:
        raise ValueError("Une seule sortie binaire SHAP est attendue")
    return float(value.reshape(-1)[0])


def check_additivity(model: object, explainer: object, features: pd.DataFrame, values: np.ndarray, atol: float = 1e-5) -> None:
    from_model = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    from_shap = expit(base_value(explainer) + values.sum(axis=1))
    if not np.allclose(from_model, from_shap, atol=atol, rtol=0):
        raise ValueError(f"Incohérence modèle/SHAP: écart max {np.max(np.abs(from_model - from_shap)):.6g}")


def global_ranking(values: np.ndarray) -> list[str]:
    importance = np.abs(values).mean(axis=0)
    return [FEATURES[i] for i in sorted(range(len(FEATURES)), key=lambda i: (-importance[i], FEATURES[i]))]


def top_factors(values: np.ndarray, features: pd.DataFrame, k: int = 3) -> list[dict]:
    row = values[0]
    selected = sorted(range(len(FEATURES)), key=lambda i: (-abs(row[i]), FEATURES[i]))[:k]
    result = []
    for i in selected:
        value = features.iloc[0, i]
        result.append({
            "feature": FEATURES[i],
            "value": None if pd.isna(value) else float(value),
            "shap_log_odds": float(row[i]),
            "direction": "augmente" if row[i] > 0 else "diminue" if row[i] < 0 else "neutre",
        })
    return result
