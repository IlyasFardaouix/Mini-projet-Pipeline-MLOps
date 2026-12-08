"""Simulate a progressive oldpeak shift and compare SHAP alerts with decision changes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from heart_risk.artifacts import load_bundle  # noqa: E402
from heart_risk.data import FEATURES, feature_frame  # noqa: E402
from heart_risk.explain import check_additivity, shap_matrix  # noqa: E402
from monitoring.drift_report import drift_statistics  # noqa: E402


def run_experiment(
    manifest_path: Path = ROOT / "artifacts" / "latest_run.json",
    output_dir: Path = ROOT / "reports",
    shift_step: float = 0.2,
    steps: int = 20,
    psi_threshold: float = 0.2,
    flip_threshold: float = 0.1,
) -> dict:
    """Use paired holdout rows, with fixed thresholds and no synthetic ground truth."""
    if not np.isfinite(shift_step) or shift_step <= 0:
        raise ValueError("shift_step doit être strictement positif et fini")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps doit être un entier positif")
    if not np.isfinite(psi_threshold) or psi_threshold <= 0:
        raise ValueError("psi_threshold doit être strictement positif et fini")
    if not np.isfinite(flip_threshold) or not 0 < flip_threshold <= 1:
        raise ValueError("flip_threshold doit être dans ]0, 1]")

    manifest_path = Path(manifest_path).resolve()
    bundle = load_bundle(str(manifest_path))
    holdout_path = manifest_path.parent / "holdout_samples.csv"
    # Modified records have no verified labels: never reuse target as ground truth.
    baseline = feature_frame(pd.read_csv(holdout_path).drop(columns="target"))
    columns = [f"shap_{name}" for name in FEATURES]
    reference = pd.DataFrame(shap_matrix(bundle.explainer, baseline), columns=columns)
    baseline_probabilities = bundle.model.predict_proba(baseline)[:, 1]
    baseline_decisions = baseline_probabilities >= 0.5
    windows = []
    for step in range(steps + 1):
        shift = step * shift_step
        current = baseline.copy()
        current["oldpeak"] += shift
        if not np.isfinite(current["oldpeak"]).all():
            raise ValueError("Le décalage oldpeak produit des valeurs non finies")
        values = shap_matrix(bundle.explainer, current)
        check_additivity(bundle.model, bundle.explainer, current, values)
        statistics = drift_statistics(
            reference, pd.DataFrame(values, columns=columns), psi_threshold=psi_threshold,
        )
        probabilities = bundle.model.predict_proba(current)[:, 1]
        decisions = probabilities >= 0.5
        flip_count = int(np.count_nonzero(decisions != baseline_decisions))
        windows.append({
            "step": step,
            "oldpeak_shift": float(shift),
            "max_shap_psi": max(item["psi"] for item in statistics["features"].values()),
            "shap_psi_alert": statistics["any_psi_alert"],
            "psi_alert_features": [name for name, item in statistics["features"].items() if item["psi_alert"]],
            "decision_flip_count": flip_count,
            "decision_flip_rate": flip_count / len(baseline),
            "positive_prediction_rate": float(decisions.mean()),
            "mean_probability": float(probabilities.mean()),
            "mean_absolute_probability_change": float(np.abs(probabilities - baseline_probabilities).mean()),
            "shap_statistics": statistics["features"],
        })

    first_alert = next((row["step"] for row in windows if row["shap_psi_alert"]), None)
    first_flip = next((row["step"] for row in windows if row["decision_flip_count"] > 0), None)
    first_threshold = next((row["step"] for row in windows if row["decision_flip_rate"] >= flip_threshold), None)
    result = {
        "run_id": bundle.run_id,
        "holdout_sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
        "scenario": "synthetic_additive_oldpeak_shift",
        "reference": "same unmodified holdout rows; not the training monitoring reference",
        "sample_count": len(baseline),
        "config": {"shift_step": shift_step, "steps": steps, "psi_threshold": psi_threshold,
                   "flip_threshold": flip_threshold, "decision_threshold": 0.5},
        "first_shap_alert_step": first_alert,
        "first_decision_flip_step": first_flip,
        "first_flip_threshold_step": first_threshold,
        # Positive lead means earlier; null means at least one event was not observed.
        "lead_steps_before_first_flip": first_flip - first_alert if first_alert is not None and first_flip is not None else None,
        "lead_steps_before_flip_threshold": first_threshold - first_alert if first_alert is not None and first_threshold is not None else None,
        "limitations": "Synthetic paired windows, not chronological patient observations. No clinical performance or prospective early-warning claim. Steps are not units of time.",
        "windows": windows,
    }
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "shift_experiment.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    csv_rows = [
        {**{key: value for key, value in row.items() if key not in {"shap_statistics", "psi_alert_features"}},
         "psi_alert_features": ";".join(row["psi_alert_features"])}
        for row in windows
    ]
    pd.DataFrame(csv_rows).to_csv(output_dir / "shift_windows.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts" / "latest_run.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--shift-step", type=float, default=0.2, help="Décalage oldpeak ajouté par étape")
    parser.add_argument("--steps", type=int, default=20, help="Nombre d'étapes après la référence inchangée")
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--flip-threshold", type=float, default=0.1, help="Proportion de décisions modifiées, dans ]0, 1]")
    args = parser.parse_args()
    try:
        result = run_experiment(args.manifest, args.output_dir, args.shift_step, args.steps, args.psi_threshold, args.flip_threshold)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({key: value for key, value in result.items() if key != "windows"}, ensure_ascii=False, indent=2))
