# Model card: DonDie

## Purpose

Estimate the probability that a patient with heart failure dies during follow-up, from seven routine values, and flag patients above a decision cut-off. Built as a learning project and research prototype. **Not for clinical use.**

## Data

- Heart Failure Clinical Records (UCI), 299 patients, Faisalabad Institute of Cardiology, Pakistan, 2015.
- Outcome: `DEATH_EVENT` (96 deaths, 32%).
- Inputs: `ejection_fraction`, `serum_creatinine`, `creatinine_phosphokinase`, `platelets`, `age`, `diabetes`, `high_blood_pressure`.
- Excluded: `time` (follow-up period; leaks the outcome and is unknown at assessment), `sex`, `smoking`, `anaemia`. Adding `serum_sodium` was tested with repeated 5-fold cross-validation and did not improve ROC-AUC (logistic regression 0.772 → 0.773; random forest 0.794 → 0.789), so it is left out.

## Models compared

| Kind | Details |
|---|---|
| Neural network | Dense 64 → 32 → 1, ReLU, dropout 0.5, L2 0.01, Adam; SMOTE on the training rows; early stopping on validation loss |
| Logistic regression | Balanced class weights |
| Random forest | 400 trees, minimum 5 samples per leaf, balanced class weights |

All use mean imputation and standard scaling fitted on the training rows. The model with the best mean cross-validated ROC-AUC is used: currently the **random forest**.

## Decision cut-off

Chosen on the validation split as the highest cut-off that catches at least 85% of deaths. Current value: **37%**. Missing a death is treated as worse than a false alarm. The Low / Moderate / High bands on the result page (33% and 67%) are reading aids, separate from this cut-off.

## Performance

5-fold stratified cross-validation, cut-off chosen inside each fold (mean ± standard deviation):

| Metric | Neural network | Logistic regression | Random forest |
|---|---|---|---|
| ROC-AUC | 0.76 ± 0.06 | 0.77 ± 0.06 | 0.79 ± 0.07 |
| Deaths caught (recall) | 0.77 ± 0.17 | 0.79 ± 0.16 | 0.78 ± 0.15 |
| Predicted survivors who survived (NPV) | 0.85 ± 0.08 | 0.87 ± 0.09 | 0.87 ± 0.07 |
| Flagged who died (precision) | 0.47 ± 0.07 | 0.44 ± 0.02 | 0.50 ± 0.04 |
| Accuracy | 0.63 ± 0.10 | 0.60 ± 0.04 | 0.67 ± 0.04 |
| Share flagged | 0.55 ± 0.17 | 0.59 ± 0.14 | 0.51 ± 0.12 |

Held-out test set of the model in use (60 patients, split 60/20/20 with seed 42): ROC-AUC 0.76, deaths caught 84%, predicted survivors who survived 89%, flagged who died 48%, share flagged 55%.

![ROC curves on held-out patients](figures/roc_curve.svg)

![Cross-validated metrics](figures/cross_validation.svg)

## Limitations

- One hospital, one country, 299 patients; no external validation.
- Probabilities are not calibrated.
- A single 60-patient test split varies a lot with the random seed; prefer the cross-validated figures.
- No per-patient explanation. The result page compares values with typical adult ranges, which is not the model's reasoning.
- The three models score within a few points of each other, which suggests the data, not the model choice, is the limit.

## Retraining safeguards

Retraining requires an admin token, validates the uploaded columns and values, trains the same kind of model with the same recall target, evaluates the new and current models on the same held-out rows, promotes the new one only if its ROC-AUC is at least as high, and backs up the previous artifacts to `artifacts/history/`.
