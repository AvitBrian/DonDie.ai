"""Loads the model and preprocessor, serves predictions and swaps in a retrained model at runtime."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# TensorFlow reads these once, when Keras is first imported, so they are set before anything can import it:
# hide its start-up logging and run on the CPU.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import joblib
import numpy as np
import pandas as pd

from .schema import FEATURE_NAMES

KERAS_FILE = "model.keras"  # neural network
WEIGHTS_FILE = "model.weights.h5"  # neural-network fallback that loads across Keras 3 versions
SKLEARN_FILE = "model.joblib"  # logistic regression or random forest
PREPROCESSOR_FILE = "preprocessor.joblib"
METRICS_FILE = "metrics.json"
TEST_FILE = "test_set.csv"  # held-out patients the current model never trained on
MODEL_FILES = (KERAS_FILE, WEIGHTS_FILE, SKLEARN_FILE)
ALL_FILES = (*MODEL_FILES, PREPROCESSOR_FILE, METRICS_FILE, TEST_FILE)

log = logging.getLogger(__name__)

RISK_BANDS = ((0.33, "Low"), (0.67, "Moderate"), (1.01, "High"))


def risk_band(probability: float) -> str:
    """The Low / Moderate / High label shown next to a probability."""
    for upper, label in RISK_BANDS:
        if probability < upper:
            return label
    return "High"


@dataclass(frozen=True)
class Prediction:
    probability: float
    risk: str
    threshold: float

    @property
    def percent(self) -> float:
        return round(self.probability * 100, 1)

    @property
    def flagged(self) -> bool:
        return self.probability >= self.threshold

    def as_dict(self) -> dict:
        return {
            "probability": round(self.probability, 4),
            "percent": self.percent,
            "risk": self.risk,
            "flagged": self.flagged,
            "threshold": self.threshold,
        }


def _model_kind(metrics: dict) -> str:
    """The model kind recorded in metrics.json; files from before the kind was recorded are networks."""
    return metrics.get("model", {}).get("kind", "network")


class ModelService:
    """Thread-safe holder for the current model, preprocessor, threshold and metrics."""

    def __init__(self, artifacts_dir: Path, autoload: bool = True):
        self.artifacts_dir = Path(artifacts_dir)
        self._lock = threading.RLock()
        self.model = None
        self.preprocessor = None
        self.metrics: dict = {}
        if autoload:
            self.load()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    @property
    def kind(self) -> str:
        return _model_kind(self.metrics)

    @property
    def threshold(self) -> float:
        return float(self.metrics.get("threshold", {}).get("value", 0.5))

    def load(self) -> None:
        """Load the saved artifacts. On failure the service stays not ready and the reason is logged."""
        metrics_path = self.artifacts_dir / METRICS_FILE
        pre_path = self.artifacts_dir / PREPROCESSOR_FILE
        if not pre_path.exists():
            return
        with self._lock:
            self.metrics = {}
            if metrics_path.exists():
                self.metrics = json.loads(metrics_path.read_text())
            try:
                self.preprocessor = joblib.load(pre_path)
                if self.kind == "network":
                    self.model = self._load_network()
                else:
                    self.model = joblib.load(self.artifacts_dir / SKLEARN_FILE)
            except Exception:
                log.exception("Could not load the %s model. Retrain with `python scripts/train.py`.", self.kind)
                self.model = None
                self.preprocessor = None

    def _load_network(self):
        """Files saved by a newer Keras can carry settings older versions reject; then load the weights."""
        import keras

        try:
            return keras.models.load_model(self.artifacts_dir / KERAS_FILE, compile=False)
        except Exception as exc:
            weights = self.artifacts_dir / WEIGHTS_FILE
            if not weights.exists():
                raise
            log.warning("Keras %s could not read %s (%s); loading weights instead.",
                        keras.__version__, KERAS_FILE, exc.__class__.__name__)
            from .training import build_model

            model = build_model(len(FEATURE_NAMES))
            model.load_weights(weights)
            return model

    def _frame(self, rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
        """Only the model's feature columns, in model order."""
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        return frame[list(FEATURE_NAMES)]

    def predict_proba(self, rows: list[dict] | pd.DataFrame) -> np.ndarray:
        """P(death) for each row."""
        if not self.ready:
            raise RuntimeError("Model artifacts are not loaded. Run scripts/train.py first.")
        with self._lock:
            X = self.preprocessor.transform(self._frame(rows))
            return np.asarray(self.model.predict(X, verbose=0)).ravel()

    def predict(self, patient: dict) -> Prediction:
        probability = float(self.predict_proba([patient])[0])
        return Prediction(probability, risk_band(probability), self.threshold)

    def held_out(self) -> pd.DataFrame | None:
        """The test split saved with the current model, or None if there is none."""
        path = self.artifacts_dir / TEST_FILE
        return pd.read_csv(path) if path.exists() else None

    def save_and_swap(self, model, preprocessor, metrics: dict,
                      test_frame: pd.DataFrame | None = None) -> Path | None:
        """Back up the current artifacts, write the new ones, and switch to them."""
        with self._lock:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            backup = self._back_up()
            self._write(model, preprocessor, metrics, test_frame)
            self.model = model
            self.preprocessor = preprocessor
            self.metrics = metrics
            return backup

    def _back_up(self) -> Path | None:
        """Copy the current artifacts to history/<UTC time>/ and remove the old model files."""
        existing = [name for name in ALL_FILES if (self.artifacts_dir / name).exists()]
        if not existing:
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = self.artifacts_dir / "history" / stamp
        backup.mkdir(parents=True, exist_ok=True)
        for name in existing:
            shutil.copy2(self.artifacts_dir / name, backup / name)
            # A new model of another kind would otherwise leave the old kind's file next to it.
            if name in MODEL_FILES:
                (self.artifacts_dir / name).unlink()
        return backup

    def _write(self, model, preprocessor, metrics: dict, test_frame: pd.DataFrame | None) -> None:
        if _model_kind(metrics) == "network":
            model.save(self.artifacts_dir / KERAS_FILE)
            model.save_weights(self.artifacts_dir / WEIGHTS_FILE)
        else:
            joblib.dump(model, self.artifacts_dir / SKLEARN_FILE)
        joblib.dump(preprocessor, self.artifacts_dir / PREPROCESSOR_FILE)
        (self.artifacts_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2))
        if test_frame is not None:
            test_frame.to_csv(self.artifacts_dir / TEST_FILE, index=False)
