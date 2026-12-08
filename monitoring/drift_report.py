"""Compare current TreeSHAP distributions with the training reference."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heart_risk.artifacts import load_bundle  # noqa: E402
from heart_risk.data import FEATURES, feature_frame  # noqa: E402
from heart_risk.explain import global_ranking, shap_matrix  # noqa: E402


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using fixed reference quantile bins and smoothing."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if len(reference) < 2 or len(current) < 2 or not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("PSI exige au moins deux valeurs finies par série")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        # Constant reference: a shifted current distribution must still be detected.
        center = edges[0]
        edges = np.array([-np.inf, center - 1e-12, center + 1e-12, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]
    # Pseudocounts avoid log(0) and keep the statistic finite for sparse windows.
    ref_pct = (ref_counts + 0.5) / (len(reference) + 0.5 * len(ref_counts))
    cur_pct = (cur_counts + 0.5) / (len(current) + 0.5 * len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_statistics(reference: pd.DataFrame, current: pd.DataFrame, psi_threshold: float = 0.2, ks_alpha: float = 0.05) -> dict:
    if list(reference.columns) != list(current.columns):
        raise ValueError("Colonnes SHAP de référence et courantes différentes")
    if len(reference) < 20 or len(current) < 20:
        raise ValueError("Au moins 20 lignes sont nécessaires dans chaque fenêtre")
    features = {}
    for column in reference.columns:
        ref = reference[column].to_numpy(dtype=float)
        cur = current[column].to_numpy(dtype=float)
        test = ks_2samp(ref, cur, method="auto")
        psi_value = psi(ref, cur)
        features[column.removeprefix("shap_")] = {
            "psi": psi_value, "ks_statistic": float(test.statistic),
            "ks_p_value": float(test.pvalue),
            "psi_alert": bool(psi_value >= psi_threshold),
            "ks_alert": bool(test.pvalue < ks_alpha),
        }
    return {
        "reference_count": len(reference), "current_count": len(current),
        "psi_threshold": psi_threshold, "ks_alpha": ks_alpha,
        "any_psi_alert": any(item["psi_alert"] for item in features.values()),
        "any_ks_alert": any(item["ks_alert"] for item in features.values()),
        "features": features,
    }


def create_report(current_path: Path, manifest_path: Path, output_dir: Path, label_column: str | None = None, psi_threshold: float = 0.2, ks_alpha: float = 0.05) -> dict:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(manifest_path).resolve()
    bundle = load_bundle(str(manifest_path))
    raw = pd.read_csv(current_path)
    labels = None
    if label_column:
        if label_column not in raw.columns:
            raise ValueError(f"Colonne cible absente: {label_column}")
        labels = pd.to_numeric(raw.pop(label_column), errors="raise")
        if not labels.isin([0, 1]).all():
            raise ValueError("Les étiquettes courantes doivent être 0/1")
    X = feature_frame(raw)
    current_values = shap_matrix(bundle.explainer, X)
    columns = [f"shap_{name}" for name in FEATURES]
    current = pd.DataFrame(current_values, columns=columns)
    reference = pd.read_csv(manifest_path.parent / "baseline_shap.csv")
    result = drift_statistics(reference, current, psi_threshold, ks_alpha)
    result["run_id"] = bundle.run_id
    result["shap_space"] = "raw log-odds"
    reference_ranking = global_ranking(reference.to_numpy())
    current_ranking = global_ranking(current_values)
    result["reference_top_3"] = reference_ranking[:3]
    result["current_top_3"] = current_ranking[:3]
    result["top_3_overlap"] = len(set(reference_ranking[:3]) & set(current_ranking[:3])) / 3
    if labels is not None:
        probabilities = bundle.model.predict_proba(X)[:, 1]
        predicted = (probabilities >= 0.5).astype(int)
        result["performance"] = {
            "accuracy": float(accuracy_score(labels, predicted)),
            "sensitivity": float(recall_score(labels, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.nunique() == 2 else None,
        }

    from evidently import Report
    from evidently.presets import DataDriftPreset

    # Evidently 0.7: current first, reference second.
    evaluation = Report([DataDriftPreset(method="psi")]).run(current, reference)
    evaluation.save_html(str(output_dir / "evidently_shap_drift.html"))
    (output_dir / "drift_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True, help="CSV avec les 13 features Cleveland")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts" / "latest_run.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--label-column", default=None, help="Colonne 0/1 pour les métriques supervisées")
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--fail-on-drift", action="store_true")
    args = parser.parse_args()
    report = create_report(args.current, args.manifest, args.output_dir, args.label_column, args.psi_threshold, args.ks_alpha)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.fail_on_drift and report["any_psi_alert"]:
        raise SystemExit(2)
