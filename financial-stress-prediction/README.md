# Financial Stress Prediction
## Project goal
Estimate the probability that a customer will have the positive financial-stress label within the next 30 days, using six months of mobile-money transaction summaries.
## Project files
- `train_model.py` — prepares features, validates and trains the CatBoost model, and creates test predictions.
- `01_eda_cleaning.ipynb` — data-quality checks, cleaning decisions, and exploratory charts.
- `requirements.txt` — Python packages used by the project.
- `validation_metrics.json` — held-out validation results.
- `data/train.csv.gz` — compressed training data.
- The test file is not in this repository.
## Data cleaning and EDA
The training file has 40,000 rows and 184 columns. Checks found no missing cells, duplicate rows, duplicate IDs, or infinite numeric values, so no rows needed to be removed and no missing values needed to be filled. The target contains 6,000 stress labels (15%) and 34,000 non-stress labels (85%). The notebook includes charts comparing selected features and profile groups by target. It documents that `ID` is excluded from model inputs and that M6 is the oldest month and M1 the most recent.
Run `01_eda_cleaning.ipynb` from this project folder to review the checks and charts.
## Model and validation
The model was evaluated on a stratified random 80/20 split of the labeled data. Validation results:
- Log Loss: 0.2692
- ROC-AUC: 0.8864
- Brier score: 0.0804
This was a random split, not a later-time-period test. These results do not prove future performance.
## Run the model
Install the packages in `requirements.txt`. Keep the authorized test CSV locally at `data/test.csv`, then run:
```bash
python train_model.py --train data/train.csv.gz --test data/test.csv --outdir output
