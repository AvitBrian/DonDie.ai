#!/usr/bin/env python3
"""Regenerate the README figures in docs/figures/ from the current artifacts.

    python scripts/make_figures.py

Draws the ROC curves of all three model kinds on the current model's held-out
patients (each trained on the same training split), the predicted-risk
distribution of the model in use, and the cross-validation comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from dondie.charts import Series, cv_chart, distribution_chart, roc_chart  # noqa: E402
from dondie.model import ModelService  # noqa: E402
from dondie.schema import FEATURE_NAMES, TARGET  # noqa: E402
from dondie.training import MODEL_KINDS, MODEL_LABELS, train  # noqa: E402


def main() -> int:
    out = ROOT / "docs/figures"
    out.mkdir(parents=True, exist_ok=True)
    service = ModelService(ROOT / "artifacts")
    held = service.held_out()
    if not service.ready or held is None:
        print("Train first: python scripts/train.py")
        return 1
    metrics = service.metrics
    seed = metrics.get("seed", 42)
    target = metrics.get("threshold", {}).get("recall_target", 0.85)
    df = pd.read_csv(ROOT / "data/raw/heart_failure_clinical_records_dataset.csv")

    series = []
    for kind in MODEL_KINDS:
        if kind == service.kind:
            model, pre, cut = service.model, service.preprocessor, service.threshold
        else:
            result = train(df, kind=kind, seed=seed, recall_target=target)
            model, pre, cut = result.model, result.preprocessor, result.metrics["threshold"]["value"]
        proba = model.predict(pre.transform(held[list(FEATURE_NAMES)]), verbose=0).ravel()
        label = MODEL_LABELS[kind] + (" (in use)" if kind == service.kind else "")
        series.append(Series(label, held[TARGET].values, proba, cut))

    (out / "roc_curve.svg").write_text(roc_chart(series, title=f"ROC curves on {len(held)} held-out patients"))
    y, proba = held[TARGET].values, service.predict_proba(held)
    (out / "risk_distribution.svg").write_text(distribution_chart(
        y, proba, title="Predicted risk by outcome, held-out patients", threshold=service.threshold))
    cv = metrics.get("cross_validation")
    if cv:
        (out / "cross_validation.svg").write_text(cv_chart(cv, MODEL_LABELS))
    print("Wrote", ", ".join(p.name for p in sorted(out.glob("*.svg"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
