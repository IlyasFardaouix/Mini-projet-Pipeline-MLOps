"""Load the paired, immutable model and explainer from the same MLflow run."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mlflow
import mlflow.shap
import mlflow.xgboost

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Bundle:
    model: object
    explainer: object
    run_id: str
    manifest: dict


@lru_cache(maxsize=4)
def load_bundle(manifest_path: str | None = None) -> Bundle:
    path = Path(manifest_path or os.environ.get("HEART_RISK_MANIFEST", PROJECT_ROOT / "artifacts" / "latest_run.json"))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(manifest["tracking_uri"])
    model = mlflow.xgboost.load_model(manifest["model_uri"])
    # MLflow SHAP artifacts are pickle-based: only use a trusted manifest/store.
    explainer = mlflow.shap.load_explainer(manifest["explainer_uri"])
    return Bundle(model=model, explainer=explainer, run_id=manifest["run_id"], manifest=manifest)
