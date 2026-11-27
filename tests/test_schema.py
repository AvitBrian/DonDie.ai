import pandas as pd
import pytest

from dondie.schema import FEATURE_NAMES, ValidationError, parse_patient, validate_dataset
from tests.conftest import DATA, VALID_PATIENT


def test_valid_patient_parses_to_floats():
    values = parse_patient({k: str(v) for k, v in VALID_PATIENT.items()})
    assert set(values) == set(FEATURE_NAMES)
    assert all(isinstance(v, float) for v in values.values())


@pytest.mark.parametrize("field,value,expected", [
    ("age", "", "required"),
    ("age", "abc", "number"),
    ("ejection_fraction", "95", "between"),
    ("diabetes", "2", "yes or no"),
])
def test_invalid_patient_reports_field(field, value, expected):
    data = {**VALID_PATIENT, field: value}
    with pytest.raises(ValidationError) as err:
        parse_patient(data)
    assert expected in err.value.errors[field]


def test_follow_up_time_is_not_a_feature():
    assert "time" not in FEATURE_NAMES


def test_dataset_validation_accepts_reference_data():
    df = validate_dataset(pd.read_csv(DATA))
    assert len(df) == 299


def test_dataset_validation_rejects_missing_columns():
    df = pd.read_csv(DATA).drop(columns=["platelets"])
    with pytest.raises(ValidationError) as err:
        validate_dataset(df)
    assert "platelets" in err.value.errors["file"]
