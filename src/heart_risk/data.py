"""Cleveland data schema and deterministic loading."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
)
TARGET = "num"
COLUMNS = (*FEATURES, TARGET)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "processed.cleveland.data"


def load_cleveland(path: str | Path = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Read UCI's processed Cleveland file; classes 1-4 mean disease present."""
    frame = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    if len(frame) != 303 or frame.shape[1] != 14:
        raise ValueError("Le fichier Cleveland doit contenir 303 lignes et 14 colonnes")
    features = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise").astype(float)
    if features.loc[:, list(FEATURES[:-2])].isna().any().any():
        raise ValueError("Valeur manquante inattendue hors ca/thal")
    if not np.isfinite(features.to_numpy()[~np.isnan(features.to_numpy())]).all():
        raise ValueError("Valeur non finie dans les features")
    raw_target = pd.to_numeric(frame[TARGET], errors="raise")
    if raw_target.isna().any() or not raw_target.isin(range(5)).all():
        raise ValueError("La cible doit appartenir à 0..4")
    target = (raw_target > 0).astype(int).rename("target")
    return features, target


def feature_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Validate and order inference columns exactly as at training time."""
    missing = set(FEATURES) - set(rows.columns)
    extra = set(rows.columns) - set(FEATURES)
    if missing or extra:
        raise ValueError(f"Colonnes manquantes={sorted(missing)}, supplémentaires={sorted(extra)}")
    result = rows.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise").astype(float)
    values = result.to_numpy()
    if np.isinf(values).any() or np.isnan(values[:, :-2]).any():
        raise ValueError("Valeur non finie ou manquante inattendue")
    return result
