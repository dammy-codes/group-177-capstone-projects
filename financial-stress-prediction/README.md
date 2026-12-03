# Mobile Money Financial Stress Prediction

## Project goal

Use six months of mobile-money transaction summaries to estimate whether a customer will experience liquidity stress in the next 30 days. The label is `liquidity_stress_next_30d` (1 = stress, 0 = no stress).

## What this repository contains

- `train_model.py` — code that prepares the features, validates a classifier, fits it on all labeled training rows, and writes test-set probabilities.
- `requirements.txt` — core Python package versions used.
- `validation_metrics.json` — aggregate results from the held-out validation split.

The customer transaction files, row-level test predictions, and saved model binary are intentionally not included. Do not commit them to a public repository unless your instructor and the dataset owner explicitly allow it. Keep the input files locally under `data/` and generated outputs under `output/`; both paths are ignored by Git.

## Model and validation

The submitted solution uses CatBoost for a binary classification task. It keeps categorical customer-profile fields as categories and engineers summary/trend features across the monthly transaction columns. As specified in the data dictionary, M6 is oldest and M1 is most recent, so trend features run from M6 toward M1. `ID` is excluded from training and retained only to match predictions to test rows.

A stratified random 80/20 split of the 40,000 labeled examples was used for validation (8,000 validation rows). The positive class rate was 15%. Results:

| Metric | Validation result | Interpretation |
|---|---:|---|
| Log Loss | 0.2692 | Lower is better; assesses probability quality. |
| ROC-AUC | 0.8864 | Higher is better; assesses ranking of stressed customers. |
| Brier score | 0.0804 | Lower is better; probability squared-error measure. |

The test set has 30,000 rows. The validation split is random, not time-based, because snapshot dates were not supplied. These results should not be treated as proof of future-period performance.

## Run locally

Use Python and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Place the provided files at `data/train.csv` and `data/test.csv`, then run:

```bash
python train_model.py --train data/train.csv --test data/test.csv --outdir output
```

This creates `output/predictions.csv` (ID plus estimated stress probability), `output/model.cbm`, `output/feature_importance.csv`, and `output/validation_metrics.json`.

## What to explain in the project presentation

1. The target is a probability of a future label, not a diagnosis of a person's finances.
2. The model learns associations from historical labeled examples; it does not prove that any transaction pattern causes stress.
3. Log Loss and ROC-AUC measure different things, so report both rather than choosing a hard 0/1 cutoff for this leaderboard task.
4. Before real-world use, test on a later time period, check calibration and error rates across relevant customer groups, and use scores only for carefully governed supportive outreach—not as the sole basis for denying services or other adverse decisions.
