import io
import sys

import pytest

from dondie import create_app
from dondie.config import Config
from tests.conftest import DATA, ROOT, VALID_PATIENT


def test_health(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_form_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Estimate risk" in response.data
    assert b"Risk analysis" in response.data
    assert b"js/assess.js" in response.data


def test_predict_shows_risk(client):
    response = client.post("/predict", data=VALID_PATIENT)
    assert response.status_code == 200
    assert b"risk" in response.data


def test_predict_rejects_bad_input(client):
    response = client.post("/predict", data={**VALID_PATIENT, "ejection_fraction": "500"})
    assert response.status_code == 422
    assert b"Must be between" in response.data


def test_api_predict(client):
    response = client.post("/api/v1/predict", json=VALID_PATIENT)
    body = response.get_json()
    assert response.status_code == 200
    assert 0 <= body["probability"] <= 1
    assert body["flagged"] == (body["probability"] >= body["threshold"])
    assert body["risk"] in {"Low", "Moderate", "High"}


def test_api_validation_errors(client):
    response = client.post("/api/v1/predict", json={"age": 70})
    assert response.status_code == 422
    assert "ejection_fraction" in response.get_json()["fields"]


def test_evaluate_with_reference_csv(client):
    data = {"datafile": (io.BytesIO(DATA.read_bytes()), "patients.csv")}
    response = client.post("/evaluate", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Results on 299 uploaded patients" in response.data
    assert b"<svg" in response.data


def test_retrain_requires_token(client):
    data = {"token": "wrong", "datafile": (io.BytesIO(DATA.read_bytes()), "patients.csv")}
    response = client.post("/retrain", data=data, content_type="multipart/form-data")
    assert response.status_code == 403


def test_retrain_disabled_without_token():
    app = create_app(Config(ARTIFACTS_DIR=ROOT / "artifacts", ADMIN_TOKEN=None))
    response = app.test_client().get("/retrain")
    assert b"Retraining is turned off" in response.data


def test_network_loads_from_weights_when_model_file_is_unreadable(monkeypatch, tmp_path):
    keras = pytest.importorskip("keras")
    import pandas as pd

    from dondie.model import ModelService
    from dondie.schema import FEATURE_NAMES
    from dondie.training import build_model, build_preprocessor

    df = pd.read_csv(DATA)
    pre = build_preprocessor().fit(df[list(FEATURE_NAMES)])
    ModelService(tmp_path, autoload=False).save_and_swap(
        build_model(len(FEATURE_NAMES)), pre, {"model": {"kind": "network"}, "threshold": {"value": 0.4}})

    def unreadable(*args, **kwargs):
        raise TypeError("model file saved by a newer Keras")

    monkeypatch.setattr(keras.models, "load_model", unreadable)
    service = ModelService(tmp_path)
    assert service.ready and service.kind == "network"
    assert 0 <= service.predict(VALID_PATIENT).probability <= 1


def test_evaluate_current_model_on_held_out_set(client):
    response = client.post("/evaluate", data={"action": "current"})
    assert response.status_code == 200
    assert b"held-out patients" in response.data
    assert b"ROC curve" in response.data
    assert b"Choosing the cut-off" in response.data


def test_about_shows_cross_validation_chart(client):
    response = client.get("/about")
    assert b"5-fold cross-validation" in response.data


def test_retrain_with_token_compares_and_swaps(tmp_path):
    _copy_artifacts(tmp_path)
    app = create_app(Config(ARTIFACTS_DIR=tmp_path, ADMIN_TOKEN="t"))
    data = {"token": "t", "datafile": (io.BytesIO(DATA.read_bytes()), "patients.csv")}
    response = app.test_client().post("/retrain", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"New model in use" in response.data or b"Current model kept" in response.data


def _copy_artifacts(folder):
    import shutil

    for f in (ROOT / "artifacts").iterdir():
        if f.is_file():
            shutil.copy2(f, folder / f.name)


def test_api_predict_without_model_returns_503(tmp_path):
    app = create_app(Config(ARTIFACTS_DIR=tmp_path, ADMIN_TOKEN=None))
    response = app.test_client().post("/api/v1/predict", json=VALID_PATIENT)
    assert response.status_code == 503
    assert response.get_json() == {"error": "The model is not loaded."}


def test_retrain_compares_on_patients_neither_model_trained_on(tmp_path):
    import pandas as pd

    _copy_artifacts(tmp_path)
    current_held_out = pd.read_csv(tmp_path / "test_set.csv")
    app = create_app(Config(ARTIFACTS_DIR=tmp_path, ADMIN_TOKEN="t"))
    data = {"token": "t", "datafile": (io.BytesIO(DATA.read_bytes()), "patients.csv")}
    response = app.test_client().post("/retrain", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    # The current model's 60 held-out patients are left out of the new model's 299 - 60 training rows
    # and are the patients both models are scored on.
    rows = len(pd.read_csv(DATA)) - len(current_held_out)
    assert f"Trained on {rows} rows and scored on {len(current_held_out)} held-out".encode() in response.data


def test_failed_save_keeps_current_model(tmp_path):
    import pytest

    from dondie.model import STAGING_PREFIX, ModelService

    _copy_artifacts(tmp_path)
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    service = ModelService(tmp_path)
    current_model = service.model

    class ModelThatFailsToSave:
        def __reduce__(self):
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        service.save_and_swap(ModelThatFailsToSave(), service.preprocessor, {"model": {"kind": "forest"}})

    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before
    assert not list(tmp_path.glob(f"{STAGING_PREFIX}*"))
    assert service.model is current_model
    assert ModelService(tmp_path).ready


def test_app_runs_without_tensorflow(monkeypatch):
    from dondie.model import ModelService

    monkeypatch.setitem(sys.modules, "keras", None)
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    service = ModelService(ROOT / "artifacts")
    assert service.ready and service.kind == "forest"
    assert 0 <= service.predict(VALID_PATIENT).probability <= 1
