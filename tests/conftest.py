import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import train


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("trained_run")
    output = workspace / "artifacts"
    tracking_uri = f"sqlite:///{(workspace / 'mlflow.db').as_posix()}"
    manifest = train(output_dir=output, tracking_uri=tracking_uri)
    return output, manifest
