"""HTTP routes: the clinician form, batch evaluation, guarded retraining,
a model card page, a JSON API and a health check."""

from __future__ import annotations

import hmac
import logging

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .charts import Series, cv_chart, distribution_chart, roc_chart
from .model import ModelService
from .schema import FEATURE_NAMES, FEATURES, TARGET, ValidationError, parse_patient, validate_dataset
from .training import MODEL_LABELS, classification_metrics, trade_off, train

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
    page = {"metrics": None, "errors": {}, "charts": None, "source": None, "trade_off": None,
            "held_out_n": None if held_out is None else len(held_out)}
    if request.method == "GET":
        return render_template("evaluate.html", **page)
    if not service().ready:
        return render_template("error.html", code=503, message="The model is not loaded."), 503
    if request.form.get("action") == "current":
        if held_out is None:
            page["errors"] = {"file": "No held-out test set was saved with this model. Retrain it to create one."}
            return render_template("evaluate.html", **page), 422
        df, page["source"] = held_out, "held_out"
    else:
        try:
            df = validate_dataset(_read_csv_upload())
        except ValidationError as err:
            page["errors"] = err.errors
            return render_template("evaluate.html", **page), 422
        page["source"] = "upload"
    proba = service().predict_proba(df)
    y = df[TARGET].astype(int).values
    cut = service().threshold
    page["metrics"] = classification_metrics(y, proba, cut)
    page["trade_off"] = trade_off(y, proba, cut)
    page["charts"] = {"roc": roc_chart([Series("Current model", y, proba, cut)]),
                      "distribution": distribution_chart(y, proba, threshold=cut)}
    return render_template("evaluate.html", **page)


def _token_ok(supplied: str | None) -> bool:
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
    try:
        df = validate_dataset(_read_csv_upload())
    except ValidationError as err:
        return render_template("retrain.html", enabled=True, outcome=None, errors=err.errors), 422

    current_target = service().metrics.get("threshold", {}).get("recall_target", 0.85)
    candidate = train(df, kind=service().kind, recall_target=current_target)
    held = candidate.test_frame
    y = held[TARGET].astype(int).values
    new_proba = candidate.model.predict(candidate.preprocessor.transform(held[list(FEATURE_NAMES)]), verbose=0)
    new_proba = new_proba.ravel()
    new = candidate.metrics["test"]
    current, series = None, []
    if service().ready:
        current_proba = service().predict_proba(held)
        current = classification_metrics(y, current_proba, service().threshold)
        series.append(Series("Current model", y, current_proba, service().threshold))
    series.append(Series("New model", y, new_proba, new["threshold"]))
    promoted = current is None or (new["roc_auc"] or 0) >= (current["roc_auc"] or 0)
    if promoted:
        candidate.metrics["dataset"] = {"rows": int(len(df)), "source": "upload via /retrain"}
        service().save_and_swap(candidate.model, candidate.preprocessor, candidate.metrics, held)
    log.info("retrain promoted=%s new_auc=%s current_auc=%s", promoted, new["roc_auc"],
             current["roc_auc"] if current else None)
    outcome = {"promoted": promoted, "new": new, "current": current, "rows": len(df), "held_out": len(held),
               "roc": roc_chart(series, title="Current and new model on the same held-out patients")}
    return render_template("retrain.html", enabled=True, outcome=outcome, errors={})


@bp.get("/about")
def about():
    metrics = service().metrics
    cv = metrics.get("cross_validation") if metrics else None
    return render_template("about.html", metrics=metrics, features=FEATURES, labels=MODEL_LABELS,
                           cv_svg=cv_chart(cv, MODEL_LABELS) if cv else None)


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
    ready = service().ready
    return jsonify(status="ok" if ready else "model_not_loaded"), 200 if ready else 503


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
