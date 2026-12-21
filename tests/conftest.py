import shutil
from pathlib import Path

import pytest

from dondie import create_app
from dondie.model import ARTIFACT_FILES

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def data_file():
    return ROOT / "data/raw/heart_failure_clinical_records_dataset.csv"


@pytest.fixture()
def patient():
    return {
        "age": 65, "ejection_fraction": 30, "serum_creatinine": 1.6,
        "creatinine_phosphokinase": 250, "platelets": 263000,
        "diabetes": 0, "high_blood_pressure": 1,
    }


@pytest.fixture()
def artifacts(tmp_path):
    """A copy of the committed artifacts that a test may overwrite."""
    for name in ARTIFACT_FILES:
        shutil.copy2(ROOT / "artifacts" / name, tmp_path)
    return tmp_path


@pytest.fixture()
def client():
    return create_app(ARTIFACTS_DIR=ROOT / "artifacts", ADMIN_TOKEN="test-token", TESTING=True).test_client()
