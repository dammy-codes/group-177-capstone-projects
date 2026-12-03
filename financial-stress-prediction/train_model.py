#!/usr/bin/env python3
"""Train and validate a mobile-money financial-stress classifier.

Usage:
  .venv/bin/python train_model.py --train /path/Train.csv --test /path/Test.csv --outdir .

Creates validation_metrics.json, predictions.csv, feature_importance.csv, and model.cbm.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split

TARGET = "liquidity_stress_next_30d"
ID = "ID"


def add_monthly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize six-month trajectories in chronological order (M6 oldest, M1 newest)."""
    monthly: dict[str, dict[int, str]] = {}
    for col in df.columns:
        match = re.fullmatch(r"m([1-6])_(.+)", col)
        if match and pd.api.types.is_numeric_dtype(df[col]):
            month, family = int(match.group(1)), match.group(2)
            monthly.setdefault(family, {})[month] = col

    engineered: dict[str, np.ndarray] = {}
    for family, month_map in monthly.items():
        months = [m for m in range(6, 0, -1) if m in month_map]
        cols = [month_map[m] for m in months]
        if len(cols) < 3:
            continue
        vals = df[cols].to_numpy(dtype=float)
        prefix = f"trend_{family}"
        engineered[f"{prefix}_mean"] = np.mean(vals, axis=1)
        engineered[f"{prefix}_std"] = np.std(vals, axis=1)
        engineered[f"{prefix}_min"] = np.min(vals, axis=1)
        engineered[f"{prefix}_max"] = np.max(vals, axis=1)
        engineered[f"{prefix}_zero_months"] = np.sum(vals == 0, axis=1)
        xx = np.asarray([7 - m for m in months], dtype=float)
        centered = xx - xx.mean()
        engineered[f"{prefix}_slope_old_to_recent"] = (vals @ centered) / np.sum(centered**2)
        oldest, recent = vals[:, 0], vals[:, -1]
        engineered[f"{prefix}_recent_minus_oldest"] = recent - oldest
        engineered[f"{prefix}_recent_over_oldest"] = recent / (np.abs(oldest) + 1.0)
        if vals.shape[1] >= 6:
            engineered[f"{prefix}_recent3_minus_oldest3"] = vals[:, -3:].mean(axis=1) - vals[:, :3].mean(axis=1)
            engineered[f"{prefix}_recent_vs_6m_mean"] = recent - vals.mean(axis=1)
    return pd.concat([df, pd.DataFrame(engineered, index=df.index)], axis=1)


def prepare(train: pd.DataFrame, test: pd.DataFrame):
    drop = {ID, TARGET}
    train_ids = train[ID].copy() if ID in train else pd.Series(np.arange(len(train)), name=ID)
    test_ids = test[ID].copy() if ID in test else pd.Series(np.arange(len(test)), name=ID)
    y = pd.to_numeric(train[TARGET], errors="raise").astype(int)
    raw_train = train.drop(columns=[c for c in drop if c in train])
    raw_test = test.drop(columns=[c for c in drop if c in test])
    absent = sorted(set(raw_train.columns) - set(raw_test.columns))
    extra = sorted(set(raw_test.columns) - set(raw_train.columns))
    if absent or extra:
        raise ValueError(f"Train/test feature mismatch. Missing in test={absent}; extra in test={extra}")
    raw_test = raw_test[raw_train.columns]
    combined = pd.concat([raw_train, raw_test], ignore_index=True)
    combined = add_monthly_features(combined)
    n = len(train)
    X_train = combined.iloc[:n].copy()
    X_test = combined.iloc[n:].copy()
    cat_cols = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    for c in cat_cols:
        X_train[c] = X_train[c].astype("string").fillna("__MISSING__").astype(str)
        X_test[c] = X_test[c].astype("string").fillna("__MISSING__").astype(str)
    for c in X_train.columns:
        if c not in cat_cols:
            X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
            X_test[c] = pd.to_numeric(X_test[c], errors="coerce")
            med = X_train[c].replace([np.inf, -np.inf], np.nan).median()
            if pd.isna(med):
                med = 0.0
            X_train[c] = X_train[c].replace([np.inf, -np.inf], np.nan).fillna(med)
            X_test[c] = X_test[c].replace([np.inf, -np.inf], np.nan).fillna(med)
    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols]
    return X_train, y, X_test, train_ids, test_ids, cat_idx


def new_model(iterations: int, seed: int = 2026) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=iterations,
        depth=7,
        learning_rate=0.04,
        loss_function="Logloss",
        eval_metric="AUC",
        l2_leaf_reg=5.0,
        random_strength=0.5,
        random_seed=seed,
        verbose=200,
        allow_writing_files=False,
        thread_count=-1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    X, y, X_test, train_ids, test_ids, cat_idx = prepare(train, test)
    if y.nunique() != 2:
        raise ValueError(f"Expected binary target; found {y.value_counts().to_dict()}")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y
    )

    validation_model = new_model(1600, args.seed)
    validation_model.fit(
        X_fit, y_fit, cat_features=cat_idx,
        eval_set=(X_val, y_val), early_stopping_rounds=120,
        use_best_model=True,
    )
    val_prob = validation_model.predict_proba(X_val)[:, 1]
    metrics = {
        "validation_method": "single stratified random 80/20 holdout",
        "random_seed": args.seed,
        "n_train": int(len(X)),
        "n_validation": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_features_after_engineering": int(X.shape[1]),
        "positive_rate_train": float(y.mean()),
        "positive_rate_validation": float(y_val.mean()),
        "validation_log_loss": float(log_loss(y_val, val_prob, labels=[0, 1])),
        "validation_roc_auc": float(roc_auc_score(y_val, val_prob)),
        "validation_brier_score": float(brier_score_loss(y_val, val_prob)),
        "best_iteration": int(validation_model.best_iteration_),
        "validation_confusion_at_0.5": confusion_matrix(y_val, val_prob >= 0.5, labels=[0, 1]).tolist(),
    }
    print("\nValidation metrics:\n" + json.dumps(metrics, indent=2))

    # Refit on every labeled row using the holdout-selected tree count.
    n_trees = max(1, validation_model.best_iteration_ + 1)
    final_model = new_model(n_trees, args.seed)
    final_model.set_params(verbose=False)
    final_model.fit(X, y, cat_features=cat_idx)
    test_prob = final_model.predict_proba(X_test)[:, 1]
    pd.DataFrame({ID: test_ids, TARGET: test_prob}).to_csv(outdir / "predictions.csv", index=False)
    final_model.save_model(str(outdir / "model.cbm"))
    pd.DataFrame({
        "feature": X.columns,
        "importance": final_model.get_feature_importance(),
    }).sort_values("importance", ascending=False).to_csv(outdir / "feature_importance.csv", index=False)
    metrics["test_prediction_mean"] = float(test_prob.mean())
    metrics["test_prediction_min"] = float(test_prob.min())
    metrics["test_prediction_max"] = float(test_prob.max())
    metrics["test_predictions_nonfinite"] = int((~np.isfinite(test_prob)).sum())
    (outdir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nWrote predictions, model, feature importance and metrics to {outdir}")


if __name__ == "__main__":
    main()
