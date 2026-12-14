# DonDie

DonDie estimates the risk of death for a heart failure patient from seven routine clinical values. It is a Flask app with an assessment form, an API and an evaluation page.

It is a research prototype trained on 299 patients from one hospital, not a medical device.

![Assessment form](docs/screenshots/predict.png)
![Result page](docs/screenshots/result.png)

## Results

Three models on the same 5-fold cross-validation, each set to catch at least 85% of deaths:

| Model | ROC-AUC | Deaths caught | Predicted survivors who survived | Patients flagged |
|---|---|---|---|---|
| Neural network | 0.76 ± 0.06 | 77% | 85% | 55% |
| Logistic regression | 0.77 ± 0.06 | 79% | 87% | 59% |
| Random forest (in use) | 0.79 ± 0.07 | 78% | 87% | 51% |

On 60 held-out patients, the random forest caught 16 of 19 deaths, and 89% of the patients it predicted to survive did. The cost is false alarms: it flagged 55% of patients. The three models score about the same, so more data would help more than a different model.

<p>
  <img src="docs/figures/roc_curve.svg" alt="ROC curves of the three models on 60 held-out patients, with each model's cut-off marked" width="400">
  <img src="docs/figures/risk_distribution.svg" alt="Predicted risk for held-out patients who survived and who died, with the cut-off marked" width="400">
</p>

## How it works

- Inputs: ejection fraction, serum creatinine, creatinine phosphokinase, platelets, age, diabetes and high blood pressure.
- The result shows the risk, a Low / Moderate / High band, and which values are outside typical ranges.
- Retraining, off unless `DONDIE_ADMIN_TOKEN` is set, only replaces the model if the new one scores at least as well.

## Run it

```bash
git clone https://github.com/AvitBrian/DonDie.ai.git
cd DonDie.ai
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt   # the app, training (with TensorFlow) and the tests
cp .env.example .env            # set SECRET_KEY; set DONDIE_ADMIN_TOKEN to turn on retraining
flask --app wsgi run --debug    # http://127.0.0.1:5000
pytest -q
```

Or with Docker:

```bash
docker build -t dondie .
docker run --rm -p 8000:8000 --env-file .env dondie   # http://127.0.0.1:8000
```

The image installs only `requirements.txt`, without TensorFlow, so it serves the random forest or logistic model; a neural network needs `requirements-train.txt`.

To retrain from the command line:

```bash
python scripts/train.py                                        # compares the three models and keeps the best
python scripts/train.py --model logistic --recall-target 0.9   # pick a model and a stricter target
python scripts/make_figures.py                                 # redraw the charts in docs/figures
```

The API:

```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 65, "ejection_fraction": 30, "serum_creatinine": 1.6,
       "creatinine_phosphokinase": 250, "platelets": 263000,
       "diabetes": 0, "high_blood_pressure": 1}'
# {"percent": 74.8, "probability": 0.748, "risk": "High"}
```

Invalid input returns `422` with a message for each field; `GET /healthz` checks the app is up. Every script lists its options with `--help`. The [model card](docs/model-card.md) has the full evaluation.

## Credits

Data: Heart Failure Clinical Records, UCI Machine Learning Repository (299 patients, Faisalabad Institute of Cardiology, Pakistan, 2015). Chicco, D. and Jurman, G. (2020), BMC Medical Informatics and Decision Making, 20, 16.
