#!/usr/bin/env python3
"""Regenerate the README figures in docs/figures/ from the current artifacts.

The other model kind is retrained on the same split so both ROC curves use the same held-out patients.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib import style

from dondie.charts import STYLE, Series, cv_chart, distribution_chart, roc_chart
from dondie.model import ModelService
from dondie.schema import TARGET
from dondie.training import MODEL_LABELS, classification_metrics, risk, train

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data/raw/heart_failure_clinical_records_dataset.csv"


def main() -> None:
    style.use(STYLE)
    out = ROOT / "docs/figures"
    service = ModelService(ROOT / "artifacts")
    metrics = service.metrics
    held = service.held_out()
    y = held[TARGET].to_numpy()

    series = []
    for kind, label in MODEL_LABELS.items():
        if kind == metrics["model"]["kind"]:
            model, cut, label = service.model, metrics["threshold"]["value"], f"{label} (in use)"
        else:
            other = train(pd.read_csv(DATA_FILE), kind=kind, seed=metrics["seed"],
                          recall_target=metrics["threshold"]["recall_target"])
            model, cut = other.model, other.metrics["threshold"]["value"]
        proba = risk(model, held)
        series.append(Series(label, y, proba, classification_metrics(y, proba, cut)))

    proba, threshold = service.score(held)
    figures = {
        "roc_curve.svg": roc_chart(series, title=f"ROC curves on {len(held)} held-out patients"),
        "risk_distribution.svg": distribution_chart(
            y, proba, threshold, title="Predicted risk by outcome, held-out patients"),
        "cross_validation.svg": cv_chart(metrics["cross_validation"]),
    }
    for name, fig in figures.items():
        fig.savefig(out / name, metadata={"Date": None})
    print("Wrote", ", ".join(p.name for p in sorted(out.glob("*.svg"))))


if __name__ == "__main__":
    main()
