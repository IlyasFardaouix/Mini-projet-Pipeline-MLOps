import numpy as np
import pandas as pd

from monitoring.drift_report import create_report, drift_statistics, psi


def test_psi_and_ks_detect_shift():
    reference = np.linspace(-2, 2, 100)
    assert psi(reference, reference) == 0.0
    assert psi(reference, reference + 3) > 0.2
    ref = pd.DataFrame({"shap_age": reference})
    cur = pd.DataFrame({"shap_age": reference + 3})
    report = drift_statistics(ref, cur)
    assert report["any_psi_alert"] and report["any_ks_alert"]


def test_evidently_and_json_are_written(trained_run, tmp_path):
    output, manifest = trained_run
    report = create_report(
        output / "holdout_samples.csv", output / "latest_run.json",
        tmp_path / "reports", label_column="target",
    )
    assert report["run_id"] == manifest["run_id"]
    assert len(report["features"]) == 13
    assert "roc_auc" in report["performance"]
    assert (tmp_path / "reports" / "drift_report.json").is_file()
    assert (tmp_path / "reports" / "evidently_shap_drift.html").is_file()
