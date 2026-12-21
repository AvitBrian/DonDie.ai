from __future__ import annotations

import hmac
import logging

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .charts import Series, cv_chart, data_uri, distribution_chart, roc_chart
from .model import ModelService
from .schema import FEATURES, TARGET, ValidationError, parse_patient, validate_dataset
from .training import MODEL_LABELS, classification_metrics, risk, trade_off, train, without_patients

bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)


def service() -> ModelService:
    return current_app.extensions["model_service"]


def _read_csv_upload() -> pd.DataFrame:
    file = request.files.get("datafile")
    if file is None or not file.filename:
        raise ValidationError({"file": "Choose a CSV file to upload."})
    if not file.filename.lower().endswith(".csv"):
        raise ValidationError({"file": "The file must be a .csv."})
    try:
        return pd.read_csv(file)
    except ValueError as exc:
        raise ValidationError({"file": f"Could not read the CSV ({exc.__class__.__name__})."}) from exc


@bp.get("/")
def index():
    return render_template("predict.html", features=FEATURES, values={}, errors={})


@bp.post("/predict")
def predict():
    try:
        patient = parse_patient(request.form)
    except ValidationError as err:
        return render_template("predict.html", features=FEATURES, values=request.form, errors=err.errors), 422
    result = service().predict(patient)
    log.info("prediction risk=%s", result.risk)  # no patient values in logs
    return render_template("result.html", result=result, patient=patient, features=FEATURES)


@bp.route("/evaluate", methods=["GET", "POST"])
def evaluate():
    if request.method == "GET":
        return render_template("evaluate.html")
    if request.form.get("action") == "current":
        df, source = service().held_out(), "held_out"
    else:
        try:
            df, source = validate_dataset(_read_csv_upload()), "upload"
        except ValidationError as err:
            return render_template("evaluate.html", errors=err.errors), 422
    y = df[TARGET].to_numpy()
    proba, cut = service().score(df)
    metrics = classification_metrics(y, proba, cut)
    return render_template(
        "evaluate.html", source=source, metrics=metrics, trade_off=trade_off(y, proba, cut),
        roc=data_uri(roc_chart([Series("Current model", y, proba, metrics)])),
        distribution=data_uri(distribution_chart(y, proba, cut)))


@bp.route("/retrain", methods=["GET", "POST"])
def retrain():
    token = current_app.config["ADMIN_TOKEN"]
    if request.method == "GET" or not token:
        return render_template("retrain.html", enabled=bool(token), errors={})
    if not hmac.compare_digest(request.form.get("token", ""), token):
        return render_template("retrain.html", enabled=True, errors={"token": "Admin token is incorrect."}), 403

    # Both models are scored on patients neither trained on. The current model never saw its own held-out
    # patients, so those are removed from the upload before the new model is trained and used for the
    # comparison. An upload that repeats the current model's training data would otherwise favour it.
    held_out = service().held_out()
    try:
        df = validate_dataset(without_patients(validate_dataset(_read_csv_upload()), held_out))
    except ValidationError as err:
        return render_template("retrain.html", enabled=True, errors=err.errors), 422

    metrics = service().metrics
    candidate = train(df, kind=metrics["model"]["kind"], recall_target=metrics["threshold"]["recall_target"])
    y = held_out[TARGET].to_numpy()
    (current_proba, current_cut), new_proba = service().score(held_out), risk(candidate.model, held_out)
    current = classification_metrics(y, current_proba, current_cut)
    new = classification_metrics(y, new_proba, candidate.metrics["threshold"]["value"])
    promoted = new["roc_auc"] >= current["roc_auc"]
    if promoted:
        candidate.metrics["dataset"] = {"rows": len(df), "source": "upload via /retrain"}
        service().save_and_swap(candidate)
    log.info("retrain promoted=%s new_auc=%s current_auc=%s", promoted, new["roc_auc"], current["roc_auc"])
    roc = roc_chart([Series("Current model", y, current_proba, current), Series("New model", y, new_proba, new)],
                    title="Current and new model on the same held-out patients")
    outcome = {"promoted": promoted, "new": new, "current": current, "rows": len(df), "held_out": len(held_out),
               "roc": data_uri(roc)}
    return render_template("retrain.html", enabled=True, outcome=outcome, errors={})


@bp.get("/about")
def about():
    cv = service().metrics.get("cross_validation")
    return render_template("about.html", features=FEATURES, labels=MODEL_LABELS, cv_chart=cv and data_uri(cv_chart(cv)))


@bp.post("/api/v1/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the patient's values."), 400
    try:
        patient = parse_patient(payload)
    except ValidationError as err:
        return jsonify(error="validation_failed", fields=err.errors), 422
    return jsonify(service().predict(patient).as_dict())


@bp.get("/healthz")
def healthz():
    return jsonify(status="ok")


@bp.app_errorhandler(RequestEntityTooLarge)
def too_large(_):
    mb = current_app.config["MAX_CONTENT_LENGTH"] // 2**20
    return render_template("error.html", code=413, message=f"That file is larger than {mb} MB."), 413


@bp.app_errorhandler(HTTPException)
def http_error(err):
    if request.path.startswith("/api/"):
        return jsonify(error=err.name), err.code
    return render_template("error.html", code=err.code, message=err.description), err.code
