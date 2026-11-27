"""Training, decision-threshold selection and evaluation, shared by
`scripts/train.py` and the retrain page so both produce the same kind of model
and the same metrics.

Three model kinds are supported:

- ``network``  the original Keras network (64 -> 32 -> 1, dropout, L2, SMOTE)
- ``logistic`` logistic regression with balanced class weights
- ``forest``   random forest with balanced class weights

The decision threshold is not fixed at 50%. It is chosen on the validation
split as the highest cut-off that still catches the target share of deaths
(recall), so the test split stays untouched for reporting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .schema import FEATURE_NAMES, TARGET

MODEL_KINDS = ("network", "logistic", "forest")
MODEL_LABELS = {"network": "Neural network", "logistic": "Logistic regression", "forest": "Random forest"}
DEFAULT_RECALL_TARGET = 0.85
DEFAULT_THRESHOLD = 0.5
TRADE_OFF_CUTOFFS = (0.2, 0.3, 0.4, 0.5)


@dataclass
class TrainResult:
    model: object
    preprocessor: ColumnTransformer
    metrics: dict
    test_frame: pd.DataFrame = field(repr=False)


class ProbaModel:
    """Gives scikit-learn classifiers the same `predict(X, verbose=0)` shape as Keras,
    returning the probability of death as a column."""

    def __init__(self, estimator):
        self.estimator = estimator

    def predict(self, X, verbose: int = 0):  # noqa: ARG002 - matches the Keras signature
        return self.estimator.predict_proba(X)[:, 1:2]


def build_preprocessor(features: list[str] | tuple[str, ...] = FEATURE_NAMES) -> ColumnTransformer:
    """Mean-impute then standardise every numeric feature."""
    return ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="mean")),
                           ("scaler", StandardScaler())]), list(features))]
    )


def build_model(n_features: int, seed: int = 42):
    """Small fully connected network with L2 and dropout (the original DonDie design)."""
    import keras
    from keras import layers, regularizers

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
        layers.Dropout(0.5),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def _fit(kind: str, X_train, y_train, X_val, y_val, seed: int):
    """Fit one model of the given kind on already-preprocessed arrays."""
    if kind == "network":
        import keras

        Xs, ys = SMOTE(random_state=seed).fit_resample(X_train, y_train)
        model = build_model(Xs.shape[1], seed)
        model.fit(Xs, ys, validation_data=(X_val, y_val), epochs=2000, batch_size=32, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=50,
                                                           restore_best_weights=True)])
        return model
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        return ProbaModel(LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_train, y_train))
    if kind == "forest":
        from sklearn.ensemble import RandomForestClassifier

        forest = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                        random_state=seed, n_jobs=-1)
        return ProbaModel(forest.fit(X_train, y_train))
    raise ValueError(f"Unknown model kind {kind!r}; choose one of {', '.join(MODEL_KINDS)}.")


def _proba(model, X) -> np.ndarray:
    return np.asarray(model.predict(X, verbose=0)).ravel()


def choose_threshold(y_true, probabilities, recall_target: float = DEFAULT_RECALL_TARGET) -> float:
    """Highest cut-off that still flags at least `recall_target` of the deaths.

    A higher cut-off means fewer false alarms, so we take the highest one that
    meets the target."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).ravel()
    deaths = probabilities[y_true == 1]
    if len(deaths) == 0:
        return DEFAULT_THRESHOLD
    for cut in sorted(set(np.round(probabilities, 4)), reverse=True):
        if (deaths >= cut).mean() >= recall_target:
            return float(cut)
    return float(probabilities.min())


def classification_metrics(y_true, probabilities, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Binary-classification metrics at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).ravel()
    y_pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "npv": round(float(tn / (tn + fn)), 4) if (tn + fn) else None,
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else None,
        "flagged": round(float(y_pred.mean()), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4) if len(set(y_true)) > 1 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": round(float(threshold), 4),
    }


def trade_off(y_true, probabilities, chosen: float | None = None) -> list[dict]:
    """Metrics at a few standard cut-offs, plus the chosen one, sorted low to high."""
    cuts = set(TRADE_OFF_CUTOFFS)
    if chosen is not None:
        cuts.add(round(float(chosen), 4))
    rows = []
    for cut in sorted(cuts):
        m = classification_metrics(y_true, probabilities, cut)
        m["chosen"] = chosen is not None and abs(cut - chosen) < 1e-9
        rows.append(m)
    return rows


def split(df: pd.DataFrame, seed: int = 42):
    """Stratified 60/20/20 train/validation/test split."""
    X, y = df[list(FEATURE_NAMES)], df[TARGET].astype(int)
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def train(df: pd.DataFrame, kind: str = "forest", seed: int = 42,
          recall_target: float = DEFAULT_RECALL_TARGET) -> TrainResult:
    """Fit on the training split, choose the threshold on the validation split, and
    report metrics on the untouched test split."""
    X_train, X_val, X_test, y_train, y_val, y_test = split(df, seed)
    preprocessor = build_preprocessor()
    Xt = preprocessor.fit_transform(X_train)
    Xv = preprocessor.transform(X_val)
    Xs = preprocessor.transform(X_test)

    model = _fit(kind, Xt, y_train, Xv, y_val, seed)
    threshold = choose_threshold(y_val, _proba(model, Xv), recall_target)
    test_proba = _proba(model, Xs)
    metrics = {
        "model": {"kind": kind, "label": MODEL_LABELS[kind]},
        "threshold": {"value": round(threshold, 4), "recall_target": recall_target,
                      "chosen_on": "validation split"},
        "test": classification_metrics(y_test, test_proba, threshold),
        "trade_off": trade_off(y_test, test_proba, threshold),
        "split": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test))},
        "features": list(FEATURE_NAMES),
        "seed": seed,
    }
    test_frame = X_test.assign(**{TARGET: y_test.values})
    return TrainResult(model, preprocessor, metrics, test_frame)


def cross_validate(df: pd.DataFrame, kinds: tuple[str, ...] = MODEL_KINDS, folds: int = 5, seed: int = 42,
                   recall_target: float = DEFAULT_RECALL_TARGET) -> dict:
    """Stratified k-fold estimate for each model kind. Inside every fold the
    threshold is chosen on a validation slice of the training rows, exactly as in
    `train`, so the scores are honest."""
    X, y = df[list(FEATURE_NAMES)], df[TARGET].astype(int)
    runs: dict[str, list[dict]] = {k: [] for k in kinds}
    for i, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)):
        X_fit, X_val, y_fit, y_val = train_test_split(X.iloc[tr], y.iloc[tr], test_size=0.25,
                                                      stratify=y.iloc[tr], random_state=seed)
        pre = build_preprocessor()
        Xf, Xv, Xt = pre.fit_transform(X_fit), pre.transform(X_val), pre.transform(X.iloc[te])
        for kind in kinds:
            model = _fit(kind, Xf, y_fit, Xv, y_val, seed + i)
            cut = choose_threshold(y_val, _proba(model, Xv), recall_target)
            runs[kind].append(classification_metrics(y.iloc[te], _proba(model, Xt), cut))

    summary: dict = {"folds": folds, "seed": seed, "recall_target": recall_target, "models": {}}
    for kind, results in runs.items():
        summary["models"][kind] = {
            metric: {"mean": round(float(np.mean([r[metric] for r in results])), 4),
                     "std": round(float(np.std([r[metric] for r in results])), 4)}
            for metric in ("roc_auc", "recall", "npv", "precision", "accuracy", "flagged")
        }
    return summary


def best_kind(cv: dict) -> str:
    """The kind with the highest mean ROC-AUC; ties go to the simpler model."""
    order = ("logistic", "forest", "network")
    models = cv["models"]
    return max((k for k in order if k in models), key=lambda k: (models[k]["roc_auc"]["mean"], -order.index(k)))
