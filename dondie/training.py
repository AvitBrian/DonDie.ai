"""Training, threshold selection and evaluation, shared by scripts/train.py and the retrain page.

The cut-off is chosen on the validation split, not fixed at 50%, so the test split stays untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Set before Keras is first imported, as in model.py: quieter TensorFlow start-up, CPU only.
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
CV_METRICS = ("roc_auc", "recall", "npv", "precision", "accuracy", "flagged")


@dataclass
class TrainResult:
    model: object
    preprocessor: ColumnTransformer
    metrics: dict
    test_frame: pd.DataFrame = field(repr=False)


class ProbaModel:
    """Gives scikit-learn classifiers Keras's `predict(X, verbose=0)`, returning P(death) as a column."""

    def __init__(self, estimator):
        self.estimator = estimator

    def predict(self, X, verbose: int = 0):  # noqa: ARG002 - matches the Keras signature
        return self.estimator.predict_proba(X)[:, 1:2]


def build_preprocessor(features: list[str] | tuple[str, ...] = FEATURE_NAMES) -> ColumnTransformer:
    """Fill missing values with the column mean, then standardise every feature."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([("num", numeric, list(features))])


def build_model(n_features: int, seed: int = 42):
    """The original DonDie network."""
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
        return _fit_network(X_train, y_train, X_val, y_val, seed)
    if kind == "logistic":
        return _fit_logistic(X_train, y_train)
    if kind == "forest":
        return _fit_forest(X_train, y_train, seed)
    raise ValueError(f"Unknown model kind {kind!r}; choose one of {', '.join(MODEL_KINDS)}.")


def _fit_network(X_train, y_train, X_val, y_val, seed: int):
    """Oversample deaths with SMOTE, then train until the validation loss stops improving."""
    import keras

    X_resampled, y_resampled = SMOTE(random_state=seed).fit_resample(X_train, y_train)
    model = build_model(X_resampled.shape[1], seed)
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True)
    model.fit(
        X_resampled, y_resampled,
        validation_data=(X_val, y_val),
        epochs=2000, batch_size=32, verbose=0,
        callbacks=[early_stopping],
    )
    return model


def _fit_logistic(X_train, y_train) -> ProbaModel:
    from sklearn.linear_model import LogisticRegression

    logistic = LogisticRegression(class_weight="balanced", max_iter=1000)
    return ProbaModel(logistic.fit(X_train, y_train))


def _fit_forest(X_train, y_train, seed: int) -> ProbaModel:
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1)
    return ProbaModel(forest.fit(X_train, y_train))


def _proba(model, X) -> np.ndarray:
    """P(death) as a flat array, for both Keras models and `ProbaModel`."""
    return np.asarray(model.predict(X, verbose=0)).ravel()


def choose_threshold(y_true, probabilities, recall_target: float = DEFAULT_RECALL_TARGET) -> float:
    """Highest cut-off (fewest false alarms) that still flags at least `recall_target` of the deaths."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).ravel()
    deaths = probabilities[y_true == 1]
    if len(deaths) == 0:
        return DEFAULT_THRESHOLD
    for cut in sorted(set(np.round(probabilities, 4)), reverse=True):
        if (deaths >= cut).mean() >= recall_target:
            return float(cut)
    return float(probabilities.min())


def _rounded(value) -> float:
    return round(float(value), 4)


def _share(part, whole) -> float | None:
    """part / whole, rounded; None when there is nothing to divide by."""
    if not whole:
        return None
    return _rounded(part / whole)


def classification_metrics(y_true, probabilities, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Metrics for flagging every patient whose probability is at or above `threshold`."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).ravel()
    y_pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    # ROC-AUC is undefined when only one outcome is present.
    roc_auc = None
    if len(set(y_true)) > 1:
        roc_auc = _rounded(roc_auc_score(y_true, probabilities))
    return {
        "n": int(len(y_true)),
        "accuracy": _rounded(accuracy_score(y_true, y_pred)),
        "precision": _rounded(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _rounded(recall_score(y_true, y_pred, zero_division=0)),
        "npv": _share(tn, tn + fn),
        "specificity": _share(tn, tn + fp),
        "flagged": _rounded(y_pred.mean()),
        "f1": _rounded(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": _rounded(threshold),
    }


def trade_off(y_true, probabilities, chosen: float | None = None) -> list[dict]:
    """Metrics at a few standard cut-offs, plus the chosen one, sorted low to high."""
    cuts = set(TRADE_OFF_CUTOFFS)
    if chosen is not None:
        cuts.add(round(float(chosen), 4))
    rows = []
    for cut in sorted(cuts):
        row = classification_metrics(y_true, probabilities, cut)
        row["chosen"] = chosen is not None and abs(cut - chosen) < 1e-9
        rows.append(row)
    return rows


def split(df: pd.DataFrame, seed: int = 42):
    """Stratified 60/20/20 train/validation/test split."""
    X = df[list(FEATURE_NAMES)]
    y = df[TARGET].astype(int)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    # 25% of the remaining 80% is 20% of all rows.
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def without_patients(df: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """Rows of `df` that are not among `patients`, matched on every feature and the outcome."""
    columns = [*FEATURE_NAMES, TARGET]
    rows = pd.MultiIndex.from_frame(df[columns].astype(float))
    excluded = pd.MultiIndex.from_frame(patients[columns].astype(float))
    return df[~rows.isin(excluded)]


def train(df: pd.DataFrame, kind: str = "forest", seed: int = 42,
          recall_target: float = DEFAULT_RECALL_TARGET) -> TrainResult:
    """Fit on train, choose the threshold on validation, report on the untouched test split."""
    X_train, X_val, X_test, y_train, y_val, y_test = split(df, seed)
    preprocessor = build_preprocessor()
    train_matrix = preprocessor.fit_transform(X_train)
    val_matrix = preprocessor.transform(X_val)
    test_matrix = preprocessor.transform(X_test)

    model = _fit(kind, train_matrix, y_train, val_matrix, y_val, seed)
    threshold = choose_threshold(y_val, _proba(model, val_matrix), recall_target)
    test_proba = _proba(model, test_matrix)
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
    """Each fold chooses its threshold on a validation slice of its training rows, as `train` does."""
    X = df[list(FEATURE_NAMES)]
    y = df[TARGET].astype(int)
    fold_metrics: dict[str, list[dict]] = {kind: [] for kind in kinds}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fold, (train_rows, test_rows) in enumerate(splitter.split(X, y)):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X.iloc[train_rows], y.iloc[train_rows], test_size=0.25, stratify=y.iloc[train_rows], random_state=seed)
        preprocessor = build_preprocessor()
        fit_matrix = preprocessor.fit_transform(X_fit)
        val_matrix = preprocessor.transform(X_val)
        test_matrix = preprocessor.transform(X.iloc[test_rows])
        for kind in kinds:
            model = _fit(kind, fit_matrix, y_fit, val_matrix, y_val, seed + fold)
            cut = choose_threshold(y_val, _proba(model, val_matrix), recall_target)
            fold_metrics[kind].append(classification_metrics(y.iloc[test_rows], _proba(model, test_matrix), cut))

    summary: dict = {"folds": folds, "seed": seed, "recall_target": recall_target, "models": {}}
    for kind, results in fold_metrics.items():
        summary["models"][kind] = {metric: _mean_and_std(results, metric) for metric in CV_METRICS}
    return summary


def _mean_and_std(results: list[dict], metric: str) -> dict:
    values = [result[metric] for result in results]
    return {"mean": _rounded(np.mean(values)), "std": _rounded(np.std(values))}


def best_kind(cv: dict) -> str:
    """The kind with the highest mean ROC-AUC; ties go to the simpler model."""
    simplest_first = ("logistic", "forest", "network")
    models = cv["models"]
    candidates = [kind for kind in simplest_first if kind in models]
    # max() returns the first of several equal values, so a tie goes to the simpler model.
    return max(candidates, key=lambda kind: models[kind]["roc_auc"]["mean"])
