import pandas as pd
import pytest

from dondie.schema import FEATURE_NAMES, ValidationError, parse_patient, validate_dataset


def test_valid_patient_parses_to_floats(patient):
    values = parse_patient({k: str(v) for k, v in patient.items()})
    assert set(values) == set(FEATURE_NAMES)
    assert all(isinstance(v, float) for v in values.values())


def test_invalid_patient_reports_each_field(patient):
    bad = {"age": "", "serum_creatinine": "abc", "ejection_fraction": "95", "diabetes": "2"}
    with pytest.raises(ValidationError) as err:
        parse_patient({**patient, **bad})
    messages = err.value.errors
    assert set(messages) == set(bad)
    assert "required" in messages["age"]
    assert "number" in messages["serum_creatinine"]
    assert "between" in messages["ejection_fraction"]
    assert "yes or no" in messages["diabetes"]


def test_dataset_validation_rejects_missing_columns(data_file):
    df = pd.read_csv(data_file).drop(columns=["platelets"])
    with pytest.raises(ValidationError) as err:
        validate_dataset(df)
    assert "platelets" in err.value.errors["file"]
