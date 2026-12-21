import io
import json

import pandas as pd
import pytest

from dondie import create_app
from dondie.model import ModelService, save
from dondie.training import train


def _upload(data_file, **form):
    return {**form, "datafile": (io.BytesIO(data_file.read_bytes()), "patients.csv")}


def test_predict_shows_risk(client, patient):
    response = client.post("/predict", data=patient)
    assert response.status_code == 200
    assert b"risk" in response.data


def test_predict_rejects_bad_input(client, patient):
    response = client.post("/predict", data={**patient, "ejection_fraction": "500"})
    assert response.status_code == 422
    assert b"Must be between" in response.data


def test_api_predict(client, patient):
    response = client.post("/api/v1/predict", json=patient)
    body = response.get_json()
    assert response.status_code == 200
    assert 0 <= body["probability"] <= 1
    assert body["flagged"] == (body["probability"] >= body["threshold"])
    assert body["risk"] in {"Low", "Moderate", "High"}


def test_api_validation_errors(client):
    response = client.post("/api/v1/predict", json={"age": 70})
    assert response.status_code == 422
    assert "ejection_fraction" in response.get_json()["fields"]


def test_evaluate_with_uploaded_csv(client, data_file):
    response = client.post("/evaluate", data=_upload(data_file), content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Results on 299 uploaded patients" in response.data


def test_evaluate_current_model_on_held_out_set(client):
    response = client.post("/evaluate", data={"action": "current"})
    assert response.status_code == 200
    assert b"Results on 60 held-out patients" in response.data


def test_about_page_renders(client):
    response = client.get("/about")
    assert response.status_code == 200
    assert b"data:image/svg+xml;base64," in response.data


def test_retrain_requires_token(client, data_file):
    response = client.post("/retrain", data=_upload(data_file, token="wrong"), content_type="multipart/form-data")
    assert response.status_code == 403


def test_retrain_disabled_without_token():
    response = create_app(ADMIN_TOKEN=None).test_client().get("/retrain")
    assert b"Retraining is turned off" in response.data


def test_retrain_compares_on_patients_neither_model_trained_on(artifacts, data_file):
    held_out = pd.read_csv(artifacts / "test_set.csv")
    client = create_app(ARTIFACTS_DIR=artifacts, ADMIN_TOKEN="t").test_client()
    response = client.post("/retrain", data=_upload(data_file, token="t"), content_type="multipart/form-data")
    assert response.status_code == 200
    rows = len(pd.read_csv(data_file)) - len(held_out)
    assert f"Trained on {rows} rows and scored on {len(held_out)} held-out".encode() in response.data
    assert b"New model in use" in response.data
    assert (artifacts / "history").is_dir()


def test_save_backs_up_and_loads_back(artifacts, data_file, patient):
    result = train(pd.read_csv(data_file), kind="logistic", seed=7)
    save(artifacts, result)
    service = ModelService(artifacts)
    assert service.metrics == json.loads(json.dumps(result.metrics))
    assert service.predict(patient).probability == pytest.approx(result.model.predict_proba(
        pd.DataFrame([patient])[list(result.metrics["features"])])[0, 1])
    assert len(list((artifacts / "history").iterdir())) == 1


def test_failed_save_keeps_current_model(artifacts, data_file):
    before = {f.name: f.read_bytes() for f in artifacts.iterdir()}
    service = ModelService(artifacts)
    current_model = service.model

    class ModelThatFailsToSave:
        def __reduce__(self):
            raise OSError("disk full")

    result = train(pd.read_csv(data_file), kind="logistic")
    result.model = ModelThatFailsToSave()
    with pytest.raises(OSError, match="disk full"):
        service.save_and_swap(result)

    assert {f.name: f.read_bytes() for f in artifacts.iterdir()} == before
    assert service.model is current_model
