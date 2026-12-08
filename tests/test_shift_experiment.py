import json

import numpy as np
import pandas as pd
import pytest

from heart_risk.artifacts import load_bundle
from heart_risk.data import feature_frame
from monitoring.shift_experiment import run_experiment


def test_progressive_shift_uses_paired_holdout_and_actual_decisions(trained_run, tmp_path):
    output, manifest = trained_run
    source = output / "holdout_samples.csv"
    original_bytes = source.read_bytes()
    result = run_experiment(output / "latest_run.json", tmp_path)
    assert result["run_id"] == manifest["run_id"]
    assert result["sample_count"] == 76
    assert len(result["windows"]) == 21
    baseline, last = result["windows"][0], result["windows"][-1]
    assert baseline["max_shap_psi"] == 0
    assert not baseline["shap_psi_alert"]
    assert baseline["decision_flip_count"] == 0
    assert baseline["mean_absolute_probability_change"] == 0
    assert last["shap_psi_alert"]
    assert last["decision_flip_count"] > 0

    # Check the recorded flips directly against the deployed model on paired rows.
    bundle = load_bundle(str(output / "latest_run.json"))
    X = feature_frame(pd.read_csv(source).drop(columns="target"))
    original_decisions = bundle.model.predict_proba(X)[:, 1] >= 0.5
    X["oldpeak"] += last["oldpeak_shift"]
    changed_decisions = bundle.model.predict_proba(X)[:, 1] >= 0.5
    assert last["decision_flip_count"] == np.count_nonzero(original_decisions != changed_decisions)
    assert last["decision_flip_rate"] == np.mean(original_decisions != changed_decisions)
    assert source.read_bytes() == original_bytes
    assert json.loads((tmp_path / "shift_experiment.json").read_text(encoding="utf-8")) == result
    saved = pd.read_csv(tmp_path / "shift_windows.csv")
    assert len(saved) == 21
    assert saved.iloc[-1]["decision_flip_count"] == last["decision_flip_count"]


def test_unreached_thresholds_are_not_reported_as_early_warnings(trained_run, tmp_path):
    output, _ = trained_run
    result = run_experiment(output / "latest_run.json", tmp_path, steps=1, psi_threshold=100, flip_threshold=1)
    assert result["first_shap_alert_step"] is None
    assert result["first_flip_threshold_step"] is None
    assert result["lead_steps_before_first_flip"] is None
    assert result["lead_steps_before_flip_threshold"] is None


def test_invalid_simulation_settings_fail_before_loading_artifacts(tmp_path):
    for settings in ({"shift_step": float("nan")}, {"steps": 0}, {"psi_threshold": 0}, {"flip_threshold": 1.1}):
        with pytest.raises(ValueError):
            run_experiment(tmp_path / "missing.json", tmp_path, **settings)
