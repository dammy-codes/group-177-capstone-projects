# Group 177 — Financial Stress Prediction

This repository contains Group 177’s mobile-money financial stress prediction project.

## Project objective

The project uses six months of mobile-money transaction summaries to estimate the probability that a customer record will receive the financial-stress label within the next 30 days. The target is `liquidity_stress_next_30d` (`1` = stress label, `0` = no stress label).

## Project contents

The Financial Stress project folder contains the EDA and model-training notebooks, the reusable Python training script, requirements, validation results, and the training data. See the project folder’s README for full details and instructions.
## Data checks and modelling 
The training dataset contains 40,000 rows. Our checks found no missing cells, duplicate rows, duplicate IDs, or infinite numeric values. The stress label represents 15% of the training rows.
We trained a CatBoost classifier and evaluated it on a stratified random 80/20 holdout from the labeled training data. Validation results:
- Log Loss: 0.2693
- ROC-AUC: 0.8864
- Brier score: 0.0804
These metrics describe performance on the validation split. They do not prove performance on future data.
## Data and responsible use
 The training data is included for the course project. The test file and generated customer-level predictions are not included in this public repository. 
This is a learning prototype.
