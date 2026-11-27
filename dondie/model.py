"""Loads the trained model and preprocessor, serves predictions, and swaps in a
retrained model safely while the app is running."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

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
ALL_FILES = (KERAS_FILE, WEIGHTS_FILE, SKLEARN_FILE, PREPROCESSOR_FILE, METRICS_FILE, TEST_FILE)

log = logging.getLogger(__name__)

RISK_BANDS = ((0.33, "Low"), (0.67, "Moderate"), (1.01, "High"))


def risk_band(probability: float) -> str:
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
        """True when the risk is at or above the model's decision cut-off."""
        return self.probability >= self.threshold

    def as_dict(self) -> dict:
        return {"probability": round(self.probability, 4), "percent": self.percent, "risk": self.risk,
                "flagged": self.flagged, "threshold": self.threshold}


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
        return self.metrics.get("model", {}).get("kind", "network")

    @property
    def threshold(self) -> float:
        return float(self.metrics.get("threshold", {}).get("value", 0.5))

    def load(self) -> None:
        metrics_path = self.artifacts_dir / METRICS_FILE
        pre_path = self.artifacts_dir / PREPROCESSOR_FILE
        if not pre_path.exists():
            return
        with self._lock:
            self.metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            try:
                self.preprocessor = joblib.load(pre_path)
                if self.kind == "network":
                    self.model = self._load_network()
                else:
                    self.model = joblib.load(self.artifacts_dir / SKLEARN_FILE)
            except Exception:
                log.exception("Could not load the %s model. Retrain with `python scripts/train.py`.", self.kind)
                self.model = self.preprocessor = None

    def _load_network(self):
        """Load the Keras file; if this Keras version cannot read it (files saved by a newer
        Keras can carry settings older versions reject), rebuild the network and load the weights."""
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
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        return frame[list(FEATURE_NAMES)]

    def predict_proba(self, rows: list[dict] | pd.DataFrame) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("Model artifacts are not loaded. Run scripts/train.py first.")
        with self._lock:
            X = self.preprocessor.transform(self._frame(rows))
            return np.asarray(self.model.predict(X, verbose=0)).ravel()

    def predict(self, patient: dict) -> Prediction:
        probability = float(self.predict_proba([patient])[0])
        return Prediction(probability, risk_band(probability), self.threshold)

    def held_out(self) -> pd.DataFrame | None:
        """The current model's held-out test patients, if they were saved with it."""
        path = self.artifacts_dir / TEST_FILE
        return pd.read_csv(path) if path.exists() else None

    def save_and_swap(self, model, preprocessor, metrics: dict,
                      test_frame: pd.DataFrame | None = None) -> Path | None:
        """Back up the current artifacts, write the new ones, and switch to them."""
        with self._lock:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            existing = [n for n in ALL_FILES if (self.artifacts_dir / n).exists()]
            backup = None
            if existing:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = self.artifacts_dir / "history" / stamp
                backup.mkdir(parents=True, exist_ok=True)
                for name in existing:
                    shutil.copy2(self.artifacts_dir / name, backup / name)
                    if name in (KERAS_FILE, WEIGHTS_FILE, SKLEARN_FILE):
                        (self.artifacts_dir / name).unlink()  # backed up; avoid stale model files
            if metrics.get("model", {}).get("kind", "network") == "network":
                model.save(self.artifacts_dir / KERAS_FILE)
                model.save_weights(self.artifacts_dir / WEIGHTS_FILE)
            else:
                joblib.dump(model, self.artifacts_dir / SKLEARN_FILE)
            joblib.dump(preprocessor, self.artifacts_dir / PREPROCESSOR_FILE)
            (self.artifacts_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2))
            if test_frame is not None:
                test_frame.to_csv(self.artifacts_dir / TEST_FILE, index=False)
            self.model, self.preprocessor, self.metrics = model, preprocessor, metrics
            return backup
