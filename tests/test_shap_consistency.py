"""Required gate: loaded explainer reproduces saved values and global ranking."""

import numpy as np
import pandas as pd

from heart_risk.artifacts import load_bundle
from heart_risk.data import FEATURES, feature_frame
from heart_risk.explain import check_additivity, global_ranking, shap_matrix


def test_loaded_shap_values_and_ranking_match_training(trained_run):
    output, manifest = trained_run
    bundle = load_bundle(str(output / "latest_run.json"))
    validation = pd.read_csv(output / "holdout_samples.csv")
    X = feature_frame(validation.drop(columns="target"))
    saved = np.load(output / "shap_consistency.npz")
    actual = shap_matrix(bundle.explainer, X)
    np.testing.assert_allclose(actual, saved["values"], rtol=1e-5, atol=1e-5)
    assert actual.shape == (len(X), len(FEATURES))
    check_additivity(bundle.model, bundle.explainer, X, actual)
    training = feature_frame(pd.read_csv(output / "training_samples.csv"))
    training_values = shap_matrix(bundle.explainer, training)
    baseline = pd.read_csv(output / "baseline_shap.csv")
    np.testing.assert_allclose(training_values, baseline.to_numpy(), rtol=1e-5, atol=1e-5)
    assert global_ranking(training_values) == saved["ranking"].tolist()
    assert bundle.run_id == manifest["run_id"]
