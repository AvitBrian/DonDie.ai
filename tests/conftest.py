import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dondie import create_app  # noqa: E402
from dondie.config import Config  # noqa: E402

DATA = ROOT / "data/raw/heart_failure_clinical_records_dataset.csv"

VALID_PATIENT = {
    "age": 65, "ejection_fraction": 30, "serum_creatinine": 1.6,
    "creatinine_phosphokinase": 250, "platelets": 263000,
    "diabetes": 0, "high_blood_pressure": 1,
}


@pytest.fixture()
def app():
    config = Config(ARTIFACTS_DIR=ROOT / "artifacts", ADMIN_TOKEN="test-token", TESTING=True)
    return create_app(config)


@pytest.fixture()
def client(app):
    return app.test_client()
