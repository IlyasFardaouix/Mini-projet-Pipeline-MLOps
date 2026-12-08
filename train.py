"""Train the educational Cleveland classifier and version its paired SHAP explainer."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.shap
import mlflow.xgboost
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from heart_risk.data import DEFAULT_DATA, FEATURES, load_cleveland
from heart_risk.explain import check_additivity, global_ranking, shap_matrix

ROOT = Path(__file__).resolve().parent


def train(data_path: Path = DEFAULT_DATA, output_dir: Path = ROOT / "artifacts", tracking_uri: str | None = None, seed: int = 42) -> dict:
    data_path = Path(data_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri or f"sqlite:///{(ROOT / 'mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment("heart-risk-cleveland")

    X, y = load_cleveland(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    model = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=1.0, colsample_bytree=1.0, objective="binary:logistic",
        eval_metric="logloss", random_state=seed, n_jobs=1, tree_method="hist",
    )
    model.fit(X_train, y_train)
    explainer = shap.TreeExplainer(
        model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    train_shap = shap_matrix(explainer, X_train)
    test_shap = shap_matrix(explainer, X_test)
    check_additivity(model, explainer, X_test, test_shap)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "sensitivity": float(recall_score(y_test, predictions)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
    }
    ranking = global_ranking(train_shap)
    importance = np.abs(train_shap).mean(axis=0)

    with mlflow.start_run(run_name=f"xgboost-tree-shap-seed-{seed}") as run:
        run_id = run.info.run_id
        mlflow.log_params({
            "seed": seed, "test_size": 0.25, "n_estimators": 120,
            "max_depth": 3, "learning_rate": 0.05,
            "shap_output": "raw_log_odds", "threshold": 0.5,
            "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        })
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"dataset": "UCI processed Cleveland", "purpose": "educational_only", "explainer": "TreeExplainer"})
        signature = infer_signature(X_train, model.predict_proba(X_train)[:, 1])
        model_info = mlflow.xgboost.log_model(model, name="model", signature=signature)
        # SHAP 0.51's generic serializer writes TreeExplainer.data even when
        # None, but its loader does not consume that field. It also serializes
        # the internal TreeEnsemble, which TreeExplainer.__init__ cannot accept.
        # Save the original XGBClassifier and omit the unused data field;
        # loading reconstructs the same TreeExplainer from that model.
        if explainer.data is not None:
            raise ValueError("Le mode tree_path_dependent doit avoir data=None")
        internal_model = explainer.model
        explainer.model = model
        del explainer.data
        try:
            explainer_info = mlflow.shap.log_explainer(
                explainer, name="explainer", serialize_model_using_mlflow=False,
            )
        finally:
            explainer.model = internal_model
            explainer.data = None

        reference = pd.DataFrame(train_shap, columns=[f"shap_{name}" for name in FEATURES])
        reference_path = output_dir / "baseline_shap.csv"
        reference.to_csv(reference_path, index=False)
        mlflow.log_artifact(str(reference_path), artifact_path="monitoring")
        train_features_path = output_dir / "training_samples.csv"
        X_train.to_csv(train_features_path, index=False)
        mlflow.log_artifact(str(train_features_path), artifact_path="validation")

        holdout = X_test.reset_index(drop=True).copy()
        holdout["target"] = y_test.reset_index(drop=True)
        holdout_path = output_dir / "holdout_samples.csv"
        holdout.to_csv(holdout_path, index=False)
        mlflow.log_artifact(str(holdout_path), artifact_path="validation")
        expected = output_dir / "shap_consistency.npz"
        np.savez_compressed(expected, values=test_shap, ranking=np.asarray(ranking))
        mlflow.log_artifact(str(expected), artifact_path="validation")

        summary = {
            "run_id": run_id, "sample_count": len(X), "train_count": len(X_train),
            "test_count": len(X_test), "metrics": metrics, "global_ranking": ranking,
            "mean_absolute_shap_log_odds": {name: float(importance[i]) for i, name in enumerate(FEATURES)},
            "shap_space": "raw log-odds", "target": "num > 0",
        }
        summary_path = output_dir / "global_shap_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(summary_path), artifact_path="explanations")

        figure, axis = plt.subplots(figsize=(8, 5))
        ordered = list(reversed(ranking))
        axis.barh(ordered, [importance[FEATURES.index(name)] for name in ordered], color="#226b82")
        axis.set_xlabel("Moyenne |SHAP| (log-odds)")
        axis.set_title("Importance globale des facteurs - jeu d'entraînement")
        figure.tight_layout()
        plot_path = output_dir / "global_shap.png"
        figure.savefig(plot_path, dpi=160)
        plt.close(figure)
        mlflow.log_artifact(str(plot_path), artifact_path="explanations")

        manifest = {
            "run_id": run_id, "tracking_uri": mlflow.get_tracking_uri(),
            "model_uri": model_info.model_uri,
            "explainer_uri": explainer_info.model_uri,
            "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "feature_order": list(FEATURES),
        }
        (output_dir / "latest_run.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps({"manifest": str(output_dir / "latest_run.json"), **summary}, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.data, args.output_dir, args.tracking_uri, args.seed)
