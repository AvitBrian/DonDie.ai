"""The cut-off is chosen on the validation split, not fixed at 50%, so the test split stays untouched."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .schema import FEATURE_NAMES, TARGET

MODEL_LABELS = {"logistic": "Logistic regression", "forest": "Random forest"}
MODEL_KINDS = tuple(MODEL_LABELS)
DEFAULT_RECALL_TARGET = 0.85
TRADE_OFF_CUTOFFS = (0.2, 0.3, 0.4, 0.5)
CV_METRICS = ("roc_auc", "recall", "npv", "precision", "accuracy", "flagged")


@dataclass
class TrainResult:
    model: Pipeline
    metrics: dict
    test_frame: pd.DataFrame = field(repr=False)


def build_model(kind: str, seed: int) -> Pipeline:
    estimators = {
        "logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
        "forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1),
    }
    return make_pipeline(StandardScaler(), estimators[kind])


def risk(model: Pipeline, patients: pd.DataFrame) -> np.ndarray:
    """Predicted probability of death for each patient."""
    return model.predict_proba(patients[list(FEATURE_NAMES)])[:, 1]


def choose_threshold(y_true, probabilities, recall_target: float = DEFAULT_RECALL_TARGET) -> float:
    """Highest cut-off (fewest false alarms) that still flags at least `recall_target` of the deaths."""
    _, tpr, thresholds = roc_curve(y_true, probabilities, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= recall_target)])


def _rounded(value) -> float:
    return round(float(value), 4)


def classification_metrics(y_true, probabilities, threshold: float) -> dict:
    y_pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": len(y_true),
        "accuracy": _rounded(accuracy_score(y_true, y_pred)),
        # A high cut-off can flag nobody and a low one everybody, leaving precision or NPV without patients.
        "precision": _rounded(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _rounded(recall_score(y_true, y_pred)),
        "npv": _rounded(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "specificity": _rounded(recall_score(y_true, y_pred, pos_label=0)),
        "flagged": _rounded(y_pred.mean()),
        "f1": _rounded(f1_score(y_true, y_pred)),
        "roc_auc": _rounded(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": _rounded(threshold),
    }


def trade_off(y_true, probabilities, chosen: float) -> list[dict]:
    return [{**classification_metrics(y_true, probabilities, cut), "chosen": cut == chosen}
            for cut in sorted({*TRADE_OFF_CUTOFFS, chosen})]


def split(df: pd.DataFrame, seed: int = 42):
    X = df[list(FEATURE_NAMES)]
    y = df[TARGET].astype(int)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    # 25% of the remaining 80% is 20% of all rows.
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def without_patients(df: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    columns = [*FEATURE_NAMES, TARGET]
    rows = pd.MultiIndex.from_frame(df[columns].astype(float))
    excluded = pd.MultiIndex.from_frame(patients[columns].astype(float))
    return df[~rows.isin(excluded)]


def _fit(kind: str, X_fit, y_fit, X_val, y_val, seed: int, recall_target: float) -> tuple[Pipeline, float]:
    """Fit on the training rows and choose the cut-off on the validation rows."""
    model = build_model(kind, seed).fit(X_fit, y_fit)
    return model, choose_threshold(y_val, risk(model, X_val), recall_target)


def train(df: pd.DataFrame, kind: str = "forest", seed: int = 42,
          recall_target: float = DEFAULT_RECALL_TARGET) -> TrainResult:
    X_train, X_val, X_test, y_train, y_val, y_test = split(df, seed)
    model, threshold = _fit(kind, X_train, y_train, X_val, y_val, seed, recall_target)
    test_proba = risk(model, X_test)
    metrics = {
        "model": {"kind": kind, "label": MODEL_LABELS[kind]},
        "threshold": {"value": threshold, "recall_target": recall_target, "chosen_on": "validation split"},
        "test": classification_metrics(y_test, test_proba, threshold),
        "trade_off": trade_off(y_test, test_proba, threshold),
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "features": list(FEATURE_NAMES),
        "seed": seed,
    }
    return TrainResult(model, metrics, X_test.assign(**{TARGET: y_test}))


def cross_validate(df: pd.DataFrame, folds: int = 5, seed: int = 42,
                   recall_target: float = DEFAULT_RECALL_TARGET) -> dict:
    """Each fold chooses its threshold on a validation slice of its training rows, as `train` does."""
    X = df[list(FEATURE_NAMES)]
    y = df[TARGET].astype(int)
    fold_metrics: dict[str, list[dict]] = {kind: [] for kind in MODEL_KINDS}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fold, (train_rows, test_rows) in enumerate(splitter.split(X, y)):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X.iloc[train_rows], y.iloc[train_rows], test_size=0.25, stratify=y.iloc[train_rows], random_state=seed)
        for kind in MODEL_KINDS:
            model, cut = _fit(kind, X_fit, y_fit, X_val, y_val, seed + fold, recall_target)
            fold_metrics[kind].append(classification_metrics(y.iloc[test_rows], risk(model, X.iloc[test_rows]), cut))

    summary: dict = {"folds": folds, "seed": seed, "recall_target": recall_target, "models": {}}
    for kind, results in fold_metrics.items():
        summary["models"][kind] = {metric: _mean_and_std(results, metric) for metric in CV_METRICS}
    return summary


def _mean_and_std(results: list[dict], metric: str) -> dict:
    values = [result[metric] for result in results]
    return {"mean": _rounded(np.mean(values)), "std": _rounded(np.std(values))}


def best_kind(cv: dict) -> str:
    models = cv["models"]
    # The simpler model comes first, and max() keeps the first of equal values, so a tie goes to it.
    return max(models, key=lambda kind: models[kind]["roc_auc"]["mean"])
