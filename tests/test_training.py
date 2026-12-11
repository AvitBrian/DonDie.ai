import numpy as np
import pandas as pd

from dondie.training import choose_threshold, classification_metrics, train, without_patients
from tests.conftest import DATA


def test_choose_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    cut = choose_threshold(y, proba, recall_target=0.85)
    assert (proba[y == 1] >= cut).mean() >= 0.85


def test_npv_counts_predicted_survivors():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.9], threshold=0.25)
    assert m["npv"] == 1.0 and m["recall"] == 1.0 and m["flagged"] == 0.5


def test_logistic_training_records_threshold_and_test_metrics():
    result = train(pd.read_csv(DATA), kind="logistic")
    assert result.metrics["model"]["kind"] == "logistic"
    assert 0 < result.metrics["threshold"]["value"] < 1
    assert result.metrics["test"]["npv"] is not None
    assert len(result.test_frame) == 60


def test_without_patients_drops_matching_rows():
    df = pd.read_csv(DATA)
    patients = df.sample(20, random_state=0)
    rest = without_patients(df, patients)
    assert len(rest) == len(df) - 20
    assert rest.index.intersection(patients.index).empty
