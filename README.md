# DonDie

DonDie estimates the risk of death for a patient with heart failure from seven routine clinical values: ejection fraction, serum creatinine, creatinine phosphokinase, platelets, age, diabetes and high blood pressure. It is a Flask web app that compares a neural network, a logistic regression and a random forest, uses the best one with a cut-off tuned to catch most deaths, and adds a JSON API, an evaluation page with charts, and a guarded retraining page.

> **Research prototype.** DonDie is trained on 299 patients from one hospital and has not been validated anywhere else. It is not a medical device and must not be used for clinical decisions.

![Assessment form](docs/screenshots/predict.png)

## Results

DonDie compares three models on the same 5-fold stratified cross-validation and uses the one with the best average ROC-AUC. Inside every fold, the decision cut-off is chosen on validation patients to catch at least 85% of deaths, so the scores are honest.

| Model | ROC-AUC | Deaths caught | Predicted survivors who survived | Patients flagged |
|---|---|---|---|---|
| Neural network | 0.76 ± 0.06 | 77% | 85% | 55% |
| Logistic regression | 0.77 ± 0.06 | 79% | 87% | 59% |
| Random forest (in use) | 0.79 ± 0.07 | 78% | 87% | 51% |

**On its own 60 held-out test patients**, the random forest with its 37% cut-off caught 84% of deaths (16 of 19), and 89% of the patients it predicted to survive did survive (24 of 27). The cost is false alarms: it flagged 55% of patients, and 48% of those flagged died. With the original network at a fixed 50% cut-off, the same test patients gave 47% of deaths caught (9 of 19) and 76% of predicted survivors surviving (32 of 42).

The three models are close, which says the limit is the data: 299 patients and seven values. Adding serum sodium was tested and did not help. Full details are in the [model card](docs/model-card.md).

<p>
  <img src="docs/figures/roc_curve.svg" alt="ROC curves of the three models on 60 held-out patients, with each model's cut-off marked" width="400">
  <img src="docs/figures/risk_distribution.svg" alt="Predicted risk for held-out patients who survived and who died, with the cut-off marked" width="400">
</p>

![Cross-validated metrics for the three models](docs/figures/cross_validation.svg)

**Why these numbers are lower than in v1.** v1 used the follow-up period (`time`) as an input. Patients who died had short follow-ups, so that column leaked the outcome and inflated accuracy, and a clinician would not know it when assessing a patient. It has been removed.

![Result page](docs/screenshots/result.png)

## Features

- **Assess a patient:** a form with units, typical ranges and input checks; the result shows the estimated risk, a Low / Moderate / High band, and which values sit outside typical ranges.
- **Evaluate:** one click scores the current model on the patients held back when it was trained; you can also upload a labelled CSV. Results include ROC-AUC, accuracy, recall, precision, F1, an ROC curve, the spread of predicted risk for survivors and deaths, and a confusion matrix.
- **Retrain:** upload a labelled CSV to train a new model. DonDie scores the new and current models on the same held-out rows and switches only if the new one is at least as good. The page shows both models' metrics and ROC curves side by side. The previous model is backed up and the swap happens without a restart. This page is off unless `DONDIE_ADMIN_TOKEN` is set.
- **JSON API:** `POST /api/v1/predict` and `GET /healthz`.

## Quick start

Works on Python 3.9 and later; 3.12 is recommended (`brew install python@3.12` on macOS).

```bash
git clone https://github.com/AvitBrian/DonDie.ai.git
cd DonDie.ai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # optional: set DONDIE_ADMIN_TOKEN to enable retraining
flask --app wsgi run --debug    # http://127.0.0.1:5000
```

With Docker:

```bash
docker build -t dondie .
docker run --rm -p 8000:8000 --env-file .env dondie   # http://127.0.0.1:8000
```

The image runs as a non-root user, serves the app with Gunicorn and has a health check on `/healthz`.

## API

```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 65, "ejection_fraction": 30, "serum_creatinine": 1.6,
       "creatinine_phosphokinase": 250, "platelets": 263000,
       "diabetes": 0, "high_blood_pressure": 1}'
```

```json
{"percent": 74.8, "probability": 0.748, "risk": "High"}
```

Invalid input returns `422` with a message for each field.

## Training

```bash
python scripts/train.py            # compares the three models, trains the best, writes artifacts/
python scripts/train.py --model logistic --recall-target 0.9   # force a model and a stricter target
python scripts/make_figures.py     # redraws the charts in docs/figures/
```

This writes the model (`model.joblib` for logistic regression or random forest; `model.keras` and `model.weights.h5` for the network), `artifacts/preprocessor.joblib`, `artifacts/metrics.json` and `artifacts/test_set.csv` (the held-out patients used by the Evaluate page). If the network is in use and your Keras version cannot read `model.keras`, the app rebuilds it and loads `model.weights.h5` instead. The notebook in `notebooks/` shows the original exploration.

## Project structure

```
DonDie.ai/
├── dondie/                 # application package
│   ├── __init__.py         # app factory
│   ├── config.py           # settings from environment variables
│   ├── schema.py           # features, units, ranges and validation
│   ├── model.py            # loads the model, predicts, swaps after retraining
│   ├── training.py         # training, metrics, cross-validation, baseline
│   ├── charts.py           # SVG charts for the web pages and README
│   ├── routes.py           # web pages and API
│   ├── templates/
│   └── static/
├── artifacts/              # trained model, preprocessor and metrics
├── data/raw/               # Heart Failure Clinical Records dataset
├── notebooks/              # exploration
├── scripts/               # train.py and make_figures.py
├── tests/                  # pytest suite
├── docs/                   # model card, figures and screenshots
├── wsgi.py                 # entry point for Flask and Gunicorn
└── Dockerfile
```

## Development

```bash
pytest -q                  # tests
ruff check .               # lint
python scripts/train.py    # retrain from data/raw
```

## Data

Heart Failure Clinical Records, UCI Machine Learning Repository: 299 patients treated at the Faisalabad Institute of Cardiology, Pakistan, in 2015. Chicco, D. and Jurman, G. (2020). *Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone.* BMC Medical Informatics and Decision Making, 20, 16.
