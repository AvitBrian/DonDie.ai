#!/usr/bin/env python3
"""Train the DonDie model from a CSV and write artifacts plus metrics.

    python scripts/train.py                          # compare all models, keep the best
    python scripts/train.py --model logistic         # force one model kind
    python scripts/train.py --recall-target 0.9      # catch at least 90% of deaths

Steps: 5-fold cross-validation of every model kind, pick the one with the best
mean ROC-AUC (unless --model is given), train it on the training split, choose
its decision cut-off on the validation split, and report on the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from dondie.model import ModelService  # noqa: E402
from dondie.schema import TARGET, validate_dataset  # noqa: E402
from dondie.training import DEFAULT_RECALL_TARGET, MODEL_KINDS, best_kind, cross_validate, train  # noqa: E402


def choose_kind(requested: str, cv: dict | None) -> str:
    """The --model choice, or with "auto" the cross-validation winner (logistic if cross-validation was skipped)."""
    if requested != "auto":
        return requested
    if cv:
        return best_kind(cv)
    return "logistic"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/heart_failure_clinical_records_dataset.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--model", choices=("auto",) + MODEL_KINDS, default="auto")
    parser.add_argument("--recall-target", type=float, default=DEFAULT_RECALL_TARGET,
                        help="share of deaths the cut-off must catch on the validation split (default 0.85)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds (0 to skip)")
    args = parser.parse_args()

    df = validate_dataset(pd.read_csv(args.data))
    print(f"Loaded {len(df)} rows from {args.data}")

    cv = None
    if args.cv:
        print(f"Cross-validating {', '.join(MODEL_KINDS)} over {args.cv} folds...")
        cv = cross_validate(df, folds=args.cv, seed=args.seed, recall_target=args.recall_target)
        for kind, m in cv["models"].items():
            print(f"  {kind:9s} ROC-AUC {m['roc_auc']['mean']:.3f} ± {m['roc_auc']['std']:.3f}   "
                  f"deaths caught {m['recall']['mean']:.0%}   survivors right {m['npv']['mean']:.0%}")

    kind = choose_kind(args.model, cv)
    print(f"Training {kind}...")
    result = train(df, kind=kind, seed=args.seed, recall_target=args.recall_target)
    if args.model == "auto":
        selection = "highest mean cross-validated ROC-AUC"
    else:
        selection = "chosen with --model"
    metrics = {
        **result.metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"file": args.data.name, "rows": int(len(df)),
                    "positive_rate": round(float(df[TARGET].mean()), 4)},
        "selection": selection,
    }
    if cv:
        metrics["cross_validation"] = cv

    ModelService(args.out, autoload=False).save_and_swap(result.model, result.preprocessor, metrics,
                                                          result.test_frame)
    print(json.dumps({"model": kind, "threshold": metrics["threshold"], "test": metrics["test"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
