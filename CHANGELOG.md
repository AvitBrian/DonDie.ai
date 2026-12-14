# Changelog

## Unreleased

### Changed
- TensorFlow moved to `requirements-train.txt`. The app and the Docker image no longer install it; only training and a neural-network model need it.

## v2.0.0

### Breaking changes
- The model no longer uses the follow-up period (`time`), which leaked the outcome. It now takes seven inputs; predictions and metrics differ from v1.
- The app is now a package started with `flask --app wsgi run` or `gunicorn wsgi:app`, instead of `python app.py`.
- Model files moved to `artifacts/` (`model.joblib`, `preprocessor.joblib`, `metrics.json`).

### Added
- Model selection: a neural network, logistic regression and random forest are cross-validated on the same folds and the best by ROC-AUC is used (currently the random forest). `scripts/train.py --model` forces one.
- Decision cut-off tuned on the validation split to catch at least 85% of deaths (`--recall-target`), instead of a fixed 50%. On the held-out test set, predicted survivors who survived rose from 76% to 89%, and deaths caught from 47% to 84%, compared with the v1 network at a 50% cut-off.
- Cut-off trade-off table on the Evaluate page, the cut-off marked on the charts, and a flagged / not flagged line on the result page.
- New metrics: predicted survivors who survived (NPV), specificity and share flagged.
- Reproducible training script (`scripts/train.py`) with 5-fold cross-validation and a logistic-regression baseline, written to `artifacts/metrics.json`.
- JSON API (`POST /api/v1/predict`) and health check (`GET /healthz`).
- Performance charts (ROC curve, predicted-risk distribution, cross-validation comparison) on the web pages and in the README, drawn as plain SVG.
- One-click evaluation of the current model on its saved held-out patients (`artifacts/test_set.csv`).
- Side-by-side metrics and ROC curves for the current and new model when retraining.
- "How it works" page and a model card (`docs/model-card.md`).
- Input validation with clinical units and ranges for the form, the API and CSV uploads.
- Test suite, GitHub Actions CI, and a non-root Docker image with a health check.

### Changed
- Redesigned interface: one compact assessment form, a result page with a risk scale and out-of-range flags, and clearer test and retrain pages.
- Retraining now requires an admin token, compares the new model with the current one on the same held-out rows, keeps the new one only if it is at least as good, backs up the old one, and takes effect without a restart.
- Dependencies trimmed to direct requirements.

### Fixed
- After retraining, the app kept serving the old model until it was restarted.
- Removed a committed configuration file containing credentials, and cached build files.
