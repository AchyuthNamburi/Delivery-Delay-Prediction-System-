"""
train.py

Trains two models on the delivery delay dataset:
  1. Logistic Regression baseline (quick sanity-check model)
  2. XGBoost classifier, tuned with Optuna (30 trials) using
     Stratified 5-Fold cross-validation on ROC-AUC

The best XGBoost model is retrained on the full (SMOTE-balanced) training
set and saved, bundled together with the fitted preprocessor and feature
names, to models/xgb_model.pkl so inference code never has to guess how
the model expects its input shaped.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from data_loader import build_master_dataframe
from feature_engineering import build_features
from preprocess import fit_transform_train, transform

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_train_test_split():
    """Build features and produce the 80/20 stratified train/test split used everywhere."""
    master = build_master_dataframe()
    X, y, _ = build_features(master)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test


def train_baseline(X_train_proc: np.ndarray, y_train_bal) -> LogisticRegression:
    """Train a simple Logistic Regression baseline for comparison against XGBoost."""
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_proc, y_train_bal)
    return model


def _optuna_objective(trial, X, y):
    """
    Optuna objective: mean ROC-AUC across Stratified 5-Fold CV for a given
    set of XGBoost hyperparameters.
    """
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        model = xgb.XGBClassifier(**params)
        model.fit(X[train_idx], y[train_idx] if isinstance(y, np.ndarray) else np.asarray(y)[train_idx])
        y_val = y[val_idx] if isinstance(y, np.ndarray) else np.asarray(y)[val_idx]
        preds = model.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y_val, preds))
    return float(np.mean(scores))


def tune_xgboost(X_train_proc: np.ndarray, y_train_bal, n_trials: int = 30,
                  search_sample_size: int = 20000) -> dict:
    """
    Run Optuna hyperparameter search for XGBoost, return the best params found.

    The search itself runs on a stratified random subsample of the training
    set (search_sample_size rows) purely to keep each of the 30 trials x
    5-fold-CV fits fast on limited hardware. The FINAL model is always
    retrained on the complete (SMOTE-balanced) training set with the best
    params found -- the subsample only ever influences which
    hyperparameters are chosen, never what data the deployed model learns from.
    """
    y_arr = np.asarray(y_train_bal)

    if len(y_arr) > search_sample_size:
        rng = np.random.default_rng(42)
        idx_pos = np.where(y_arr == 1)[0]
        idx_neg = np.where(y_arr == 0)[0]
        n_each = search_sample_size // 2
        sample_idx = np.concatenate([
            rng.choice(idx_pos, size=min(n_each, len(idx_pos)), replace=False),
            rng.choice(idx_neg, size=min(n_each, len(idx_neg)), replace=False),
        ])
        rng.shuffle(sample_idx)
        X_search, y_search = X_train_proc[sample_idx], y_arr[sample_idx]
    else:
        X_search, y_search = X_train_proc, y_arr

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _optuna_objective(trial, X_search, y_search),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    print(f"Best CV ROC-AUC (on {len(y_search)}-row search subsample): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    return study.best_params


def train_final_xgboost(X_train_proc, y_train_bal, best_params: dict) -> xgb.XGBClassifier:
    """Fit the final XGBoost model on the full SMOTE-balanced training set with the tuned params."""
    model = xgb.XGBClassifier(**best_params, eval_metric="auc", tree_method="hist", random_state=42, n_jobs=-1)
    model.fit(X_train_proc, y_train_bal)
    return model


def main(n_trials: int = 30):
    """Full training pipeline: load data, preprocess, train baseline + tuned XGBoost, save bundle."""
    t0 = time.time()
    print("Loading data and building features...")
    X_train, X_test, y_train, y_test = load_train_test_split()

    print("Fitting preprocessor + applying SMOTE to training set...")
    X_train_proc, y_train_bal, preprocessor, feature_names = fit_transform_train(X_train, y_train)
    X_test_proc = transform(preprocessor, X_test)

    print("Training Logistic Regression baseline...")
    baseline_model = train_baseline(X_train_proc, y_train_bal)

    print(f"Tuning XGBoost with Optuna ({n_trials} trials, 5-fold CV)...")
    best_params = tune_xgboost(X_train_proc, y_train_bal, n_trials=n_trials)

    print("Training final XGBoost model with best params...")
    xgb_model = train_final_xgboost(X_train_proc, y_train_bal, best_params)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": xgb_model,
        "baseline_model": baseline_model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "best_params": best_params,
        "model_version": "xgb_v1",
    }
    joblib.dump(bundle, MODELS_DIR / "xgb_model.pkl")
    print(f"Saved model bundle to {MODELS_DIR / 'xgb_model.pkl'}")

    # persist test split artifacts so evaluate.py doesn't need to redo the split
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DATA_DIR / "X_test_proc.npy", X_test_proc)
    y_test.reset_index(drop=True).to_csv(DATA_DIR / "y_test.csv", index=False)
    np.save(DATA_DIR / "X_train_proc.npy", X_train_proc)
    pd.Series(y_train_bal).to_csv(DATA_DIR / "y_train_bal.csv", index=False)

    with open(MODELS_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    print(f"Done in {time.time() - t0:.1f}s")
    return bundle, X_test_proc, y_test


if __name__ == "__main__":
    main(n_trials=30)
