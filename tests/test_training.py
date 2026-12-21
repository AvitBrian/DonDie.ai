import numpy as np
import pandas as pd

from dondie.model import risk_band
from dondie.training import choose_threshold, classification_metrics, trade_off, train, without_patients


def test_choose_threshold_is_the_highest_cut_meeting_the_recall_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    cut = choose_threshold(y, proba, recall_target=0.85)
    assert (proba[y == 1] >= cut).mean() >= 0.85
    assert (proba[y == 1] > cut).mean() < 0.85


def test_choose_threshold_keeps_a_death_just_above_a_rounded_cut():
    assert choose_threshold(np.array([1, 1, 1, 0]), np.array([0.30004, 0.5, 0.9, 0.1]), 1.0) == 0.30004


def test_npv_counts_predicted_survivors():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.9]), threshold=0.25)
    assert m["npv"] == 1.0 and m["recall"] == 1.0 and m["flagged"] == 0.5


def test_trade_off_marks_the_chosen_cut():
    rows = trade_off(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.9]), chosen=0.25)
    assert [r["threshold"] for r in rows] == [0.2, 0.25, 0.3, 0.4, 0.5]
    assert [r["chosen"] for r in rows] == [False, True, False, False, False]


def test_risk_band_edges():
    assert [risk_band(p) for p in (0.329, 0.33, 0.669, 0.67)] == ["Low", "Moderate", "Moderate", "High"]


def test_logistic_training_records_threshold_and_test_metrics(data_file):
    result = train(pd.read_csv(data_file), kind="logistic")
    assert result.metrics["model"]["kind"] == "logistic"
    assert 0 < result.metrics["threshold"]["value"] < 1
    assert len(result.test_frame) == 60


def test_without_patients_drops_matching_rows(data_file):
    df = pd.read_csv(data_file)
    patients = df.sample(20, random_state=0)
    rest = without_patients(df, patients)
    assert len(rest) == len(df) - 20
    assert rest.index.intersection(patients.index).empty
