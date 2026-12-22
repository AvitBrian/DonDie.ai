"""Charts for the web pages and the README, drawn with matplotlib."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from matplotlib import cycler
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import RocCurveDisplay

from .training import MODEL_LABELS

BACKGROUND = "#1f2d28"
MUTED = "#a3b2a9"
STYLE = ["dark_background", {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "axes.edgecolor": MUTED,
    "axes.prop_cycle": cycler(color=["#6aa6f0", "#f4924c", "#3fd0b0"]),
    "font.size": 9,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
    "svg.hashsalt": "dondie",
}]
CV_LABELS = {"roc_auc": "ROC-AUC", "recall": "Deaths caught", "npv": "Survivors right",
             "precision": "Precision", "accuracy": "Accuracy"}


@dataclass
class Series:
    label: str
    y_true: np.ndarray
    proba: np.ndarray
    metrics: dict  # classification_metrics at the model's cut-off, marked on the curve


def data_uri(fig: Figure) -> str:
    """The figure as an SVG `data:` URI for an <img> tag."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    return "data:image/svg+xml;base64," + base64.b64encode(buffer.getvalue()).decode()


def roc_chart(series: list[Series], title: str | None = None) -> Figure:
    fig = Figure(figsize=(4.4, 4))
    ax = fig.subplots()
    for s in series:
        curve = RocCurveDisplay.from_predictions(s.y_true, s.proba, name=s.label, ax=ax)
        ax.plot(1 - s.metrics["specificity"], s.metrics["recall"], "o", color=curve.line_.get_color())
    ax.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1))
    ax.set(title=title, xlabel="False positive rate (survivors flagged)", ylabel="True positive rate (deaths caught)")
    return fig


def distribution_chart(y_true: np.ndarray, proba: np.ndarray, threshold: float,
                       title: str | None = None) -> Figure:
    fig = Figure(figsize=(4.4, 4))
    ax = fig.subplots()
    ax.hist([proba[y_true == 0], proba[y_true == 1]], bins=10, range=(0, 1), label=["Survived", "Died"])
    ax.axvline(threshold, linestyle="--", color=MUTED, label=f"Cut-off {threshold:.0%}")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title=title, xlabel="Predicted risk", ylabel="Patients")
    ax.legend()
    return fig


def cv_chart(cv: dict) -> Figure:
    fig = Figure(figsize=(6, 3.6))
    ax = fig.subplots()
    rows = np.arange(len(CV_LABELS))
    height = 0.8 / len(cv["models"])
    for i, (kind, scores) in enumerate(cv["models"].items()):
        ax.barh(rows + i * height, [scores[m]["mean"] for m in CV_LABELS], height,
                xerr=[scores[m]["std"] for m in CV_LABELS], label=MODEL_LABELS[kind], ecolor=MUTED)
    ax.set(title=f"{cv['folds']}-fold cross-validation", xlim=(0, 1),
           yticks=rows + height * (len(cv["models"]) - 1) / 2, yticklabels=CV_LABELS.values())
    ax.invert_yaxis()
    ax.legend(ncols=len(cv["models"]), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig
