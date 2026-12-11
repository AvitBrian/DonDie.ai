"""Clinician form, batch evaluation, guarded retraining, model card, JSON API and health check."""

from __future__ import annotations

import hmac
import logging

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .charts import Series, cv_chart, distribution_chart, roc_chart
from .model import ModelService
from .schema import FEATURE_NAMES, FEATURES, TARGET, ValidationError, parse_patient, validate_dataset
from .training import (
    DEFAULT_RECALL_TARGET,
    MODEL_LABELS,
    TrainResult,
    classification_metrics,
    trade_off,
    train,
    without_patients,
)

bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)


def service() -> ModelService:
    """The app's shared model service, created in `create_app`."""
    return current_app.extensions["model_service"]


def _read_csv_upload() -> pd.DataFrame:
    """The uploaded `datafile` as a DataFrame; ValidationError if it is missing or unreadable."""
    file = request.files.get("datafile")
    if file is None or not file.filename:
        raise ValidationError({"file": "Choose a CSV file to upload."})
    if not file.filename.lower().endswith(".csv"):
        raise ValidationError({"file": "The file must be a .csv."})
    try:
        return pd.read_csv(file)
    except Exception as exc:  # malformed CSV
        raise ValidationError({"file": f"Could not read the CSV ({exc.__class__.__name__})."}) from exc


@bp.get("/")
def index():
    return render_template("predict.html", features=FEATURES, values={}, errors={})


@bp.post("/predict")
def predict():
    if not service().ready:
        return render_template("error.html", code=503,
                               message="The model is not loaded. Check the server log for the reason."), 503
    try:
        patient = parse_patient(request.form)
    except ValidationError as err:
        return render_template("predict.html", features=FEATURES, values=request.form, errors=err.errors), 422
    result = service().predict(patient)
    log.info("prediction risk=%s", result.risk)  # no patient values in logs
    return render_template("result.html", result=result, patient=patient, features=FEATURES)


@bp.route("/evaluate", methods=["GET", "POST"])
def evaluate():
    held_out = service().held_out()
    held_out_n = None if held_out is None else len(held_out)
    page = {"metrics": None, "errors": {}, "charts": None, "source": None, "trade_off": None,
            "held_out_n": held_out_n}
    if request.method == "GET":
        return render_template("evaluate.html", **page)
    if not service().ready:
        return render_template("error.html", code=503, message="The model is not loaded."), 503
    try:
        df, source = _patients_to_evaluate(held_out)
    except ValidationError as err:
        page["errors"] = err.errors
        return render_template("evaluate.html", **page), 422
    page["source"] = source
    page.update(_score_current_model(df))
    return render_template("evaluate.html", **page)


def _patients_to_evaluate(held_out: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """The saved held-out patients or a validated upload, with "held_out" or "upload" as the source."""
    if request.form.get("action") != "current":
        return validate_dataset(_read_csv_upload()), "upload"
    if held_out is None:
        message = "No held-out test set was saved with this model. Retrain it to create one."
        raise ValidationError({"file": message})
    return held_out, "held_out"


def _score_current_model(df: pd.DataFrame) -> dict:
    """Metrics, the cut-off table and both charts for the current model on labelled patients."""
    proba = service().predict_proba(df)
    y = df[TARGET].astype(int).values
    cut = service().threshold
    charts = {
        "roc": roc_chart([Series("Current model", y, proba, cut)]),
        "distribution": distribution_chart(y, proba, threshold=cut),
    }
    return {"metrics": classification_metrics(y, proba, cut), "trade_off": trade_off(y, proba, cut), "charts": charts}


def _token_ok(supplied: str | None) -> bool:
    """Constant-time comparison with the configured admin token; always False when none is set."""
    expected = current_app.config.get("ADMIN_TOKEN")
    return bool(expected) and bool(supplied) and hmac.compare_digest(supplied, expected)


@bp.route("/retrain", methods=["GET", "POST"])
def retrain():
    enabled = bool(current_app.config.get("ADMIN_TOKEN"))
    if request.method == "GET" or not enabled:
        return render_template("retrain.html", enabled=enabled, outcome=None, errors={})
    if not _token_ok(request.form.get("token")):
        return render_template("retrain.html", enabled=True, outcome=None,
                               errors={"token": "Admin token is incorrect."}), 403

    # Both models are scored on patients neither trained on. The current model never saw its own held-out
    # patients, so those are removed from the upload before the new model is trained and used for the
    # comparison. An upload that repeats the current model's training data would otherwise favour it.
    current_held_out = service().held_out() if service().ready else None
    try:
        df = validate_dataset(_read_csv_upload())
        if current_held_out is not None:
            df = validate_dataset(without_patients(df, current_held_out))
    except ValidationError as err:
        return render_template("retrain.html", enabled=True, outcome=None, errors=err.errors), 422

    # The new model keeps the current model's kind and recall target.
    recall_target = service().metrics.get("threshold", {}).get("recall_target", DEFAULT_RECALL_TARGET)
    candidate = train(df, kind=service().kind, recall_target=recall_target)
    if current_held_out is not None:
        comparison = current_held_out
    else:
        # No current model, or one saved without its held-out patients: use the new model's own.
        comparison = candidate.test_frame
    new, current, series = _compare_models(candidate, comparison)
    promoted = _should_promote(new, current)
    if promoted:
        candidate.metrics["dataset"] = {"rows": int(len(df)), "source": "upload via /retrain"}
        service().save_and_swap(candidate.model, candidate.preprocessor, candidate.metrics, candidate.test_frame)
    current_auc = current["roc_auc"] if current else None
    log.info("retrain promoted=%s new_auc=%s current_auc=%s", promoted, new["roc_auc"], current_auc)
    outcome = {
        "promoted": promoted,
        "new": new,
        "current": current,
        "rows": len(df),
        "held_out": len(comparison),
        "roc": roc_chart(series, title="Current and new model on the same held-out patients"),
    }
    return render_template("retrain.html", enabled=True, outcome=outcome, errors={})


def _compare_models(candidate: TrainResult, patients: pd.DataFrame) -> tuple[dict, dict | None, list[Series]]:
    """Metrics of the new model and, if one is loaded, the current model on the same patients, plus ROC series.

    Each model is scored at its own cut-off.
    """
    y = patients[TARGET].astype(int).values
    new_features = candidate.preprocessor.transform(patients[list(FEATURE_NAMES)])
    new_proba = candidate.model.predict(new_features, verbose=0).ravel()
    new = classification_metrics(y, new_proba, candidate.metrics["threshold"]["value"])
    current = None
    series = []
    if service().ready:
        current_proba = service().predict_proba(patients)
        current = classification_metrics(y, current_proba, service().threshold)
        series.append(Series("Current model", y, current_proba, service().threshold))
    series.append(Series("New model", y, new_proba, new["threshold"]))
    return new, current, series


def _should_promote(new: dict, current: dict | None) -> bool:
    """Use the new model unless the current one has a higher ROC-AUC (a missing AUC counts as 0)."""
    if current is None:
        return True
    return (new["roc_auc"] or 0) >= (current["roc_auc"] or 0)


@bp.get("/about")
def about():
    metrics = service().metrics
    cv = metrics.get("cross_validation") if metrics else None
    cv_svg = cv_chart(cv, MODEL_LABELS) if cv else None
    return render_template("about.html", metrics=metrics, features=FEATURES, labels=MODEL_LABELS, cv_svg=cv_svg)


@bp.post("/api/v1/predict")
def api_predict():
    if not service().ready:
        return jsonify(error="The model is not loaded."), 503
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
    if service().ready:
        return jsonify(status="ok"), 200
    return jsonify(status="model_not_loaded"), 503


def register_error_handlers(app):
    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return render_template("error.html", code=413, message=f"That file is larger than {mb} MB."), 413

    @app.errorhandler(HTTPException)
    def http_error(err):
        if request.path.startswith("/api/"):
            return jsonify(error=err.name), err.code
        return render_template("error.html", code=err.code, message=err.description), err.code

    @app.errorhandler(Exception)
    def unexpected(err):
        log.exception("Unhandled error")
        if request.path.startswith("/api/"):
            return jsonify(error="internal_error"), 500
        return render_template("error.html", code=500, message="Something went wrong on our side."), 500
