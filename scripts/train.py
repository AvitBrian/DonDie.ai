#!/usr/bin/env python3
"""Train the DonDie model from a CSV and write artifacts plus metrics.

    python scripts/train.py                          # compare both models, keep the best
    python scripts/train.py --model logistic         # force one model kind
    python scripts/train.py --recall-target 0.9      # catch at least 90% of deaths

Steps: 5-fold cross-validation of every model kind, pick the one with the best
mean ROC-AUC (unless --model is given), train it on the training split, choose
its decision cut-off on the validation split, and report on the test split.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dondie.model import save
from dondie.schema import TARGET, validate_dataset
from dondie.training import DEFAULT_RECALL_TARGET, MODEL_KINDS, best_kind, cross_validate, train

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/heart_failure_clinical_records_dataset.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--model", choices=("auto", *MODEL_KINDS), default="auto")
    parser.add_argument("--recall-target", type=float, default=DEFAULT_RECALL_TARGET,
                        help="share of deaths the cut-off must catch on the validation split (default 0.85)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds")
    args = parser.parse_args()

    df = validate_dataset(pd.read_csv(args.data))
    print(f"Loaded {len(df)} rows from {args.data}")

    print(f"Cross-validating {', '.join(MODEL_KINDS)} over {args.cv} folds...")
    cv = cross_validate(df, folds=args.cv, seed=args.seed, recall_target=args.recall_target)
    for kind, m in cv["models"].items():
        print(f"  {kind:9s} ROC-AUC {m['roc_auc']['mean']:.3f} ± {m['roc_auc']['std']:.3f}   "
              f"deaths caught {m['recall']['mean']:.0%}   survivors right {m['npv']['mean']:.0%}")

    kind = best_kind(cv) if args.model == "auto" else args.model
    print(f"Training {kind}...")
    result = train(df, kind=kind, seed=args.seed, recall_target=args.recall_target)
    result.metrics.update({
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {"file": args.data.name, "rows": len(df), "positive_rate": round(float(df[TARGET].mean()), 4)},
        "selection": "highest mean cross-validated ROC-AUC" if args.model == "auto" else "chosen with --model",
        "cross_validation": cv,
    })
    save(args.out, result)
    print(json.dumps({"model": kind, "threshold": result.metrics["threshold"], "test": result.metrics["test"]},
                     indent=2))


if __name__ == "__main__":
    main()
