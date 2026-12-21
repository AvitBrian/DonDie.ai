from __future__ import annotations

import bisect
import json
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .training import TrainResult, risk

MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
TEST_FILE = "test_set.csv"  # held-out patients the current model never trained on
ARTIFACT_FILES = (MODEL_FILE, METRICS_FILE, TEST_FILE)

RISK_CUTS = (0.33, 0.67)
RISK_LABELS = ("Low", "Moderate", "High")


def risk_band(probability: float) -> str:
    return RISK_LABELS[bisect.bisect(RISK_CUTS, probability)]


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
            "threshold": round(self.threshold, 4),
        }


def save(artifacts_dir: Path, result: TrainResult) -> None:
    """Back up the current artifacts, then move the new ones into place.

    The new files are written in full before any current file is touched, so a failed write leaves the
    current model in place.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=artifacts_dir) as staging:
        joblib.dump(result.model, Path(staging, MODEL_FILE))
        Path(staging, METRICS_FILE).write_text(json.dumps(result.metrics, indent=2))
        result.test_frame.to_csv(Path(staging, TEST_FILE), index=False)
        if (artifacts_dir / MODEL_FILE).exists():
            backup = artifacts_dir / "history" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup.mkdir(parents=True, exist_ok=True)
            for name in ARTIFACT_FILES:
                shutil.copy2(artifacts_dir / name, backup / name)
        for name in ARTIFACT_FILES:
            os.replace(Path(staging, name), artifacts_dir / name)


class ModelService:
    """Thread-safe holder for the current model and its metrics."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self._lock = threading.Lock()
        self.model = joblib.load(self.artifacts_dir / MODEL_FILE)
        self.metrics = json.loads((self.artifacts_dir / METRICS_FILE).read_text())

    def score(self, patients: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Risk for each patient and the cut-off, both from the same model even during a swap."""
        with self._lock:
            return risk(self.model, patients), self.metrics["threshold"]["value"]

    def predict(self, patient: dict) -> Prediction:
        proba, threshold = self.score(pd.DataFrame([patient]))
        return Prediction(float(proba[0]), risk_band(proba[0]), threshold)

    def held_out(self) -> pd.DataFrame:
        return pd.read_csv(self.artifacts_dir / TEST_FILE)

    def save_and_swap(self, result: TrainResult) -> None:
        with self._lock:
            save(self.artifacts_dir, result)
            self.model = result.model
            self.metrics = result.metrics
