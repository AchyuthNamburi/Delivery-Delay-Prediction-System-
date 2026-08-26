"""
preprocess.py

Turns the raw feature matrix from feature_engineering.py into a fully
numeric, model-ready matrix:
  - Impute missing values (median for numeric, mode for categorical)
  - One-hot encode categorical columns
  - Scale numeric columns
  - Optionally apply SMOTE to the training split only (never to test data,
    that would leak synthetic points derived from test-adjacent info into
    training and inflate test metrics)

The fitted ColumnTransformer is returned so it can be reused identically
at inference time in predict.py / the API.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

from feature_engineering import FEATURE_COLUMNS, CATEGORICAL_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    """
    Build (but do not fit) the ColumnTransformer that imputes, scales
    numeric columns and one-hot encodes categorical columns.
    """
    numeric_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, FEATURE_COLUMNS),
        ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
    ])
    return preprocessor


def get_output_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return the flat list of feature names after the ColumnTransformer runs."""
    num_names = FEATURE_COLUMNS
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_COLUMNS))
    return num_names + cat_names


def fit_transform_train(X_train: pd.DataFrame, y_train: pd.Series, use_smote: bool = True):
    """
    Fit the preprocessor on training data, transform it, then optionally
    balance classes with SMOTE. Returns (X_train_processed, y_train_processed,
    fitted_preprocessor, output_feature_names).
    """
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X_train)
    feature_names = get_output_feature_names(preprocessor)

    if use_smote:
        smote = SMOTE(random_state=42)
        X_processed, y_train = smote.fit_resample(X_processed, y_train)

    return X_processed, y_train, preprocessor, feature_names


def transform(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    """Apply an already-fitted preprocessor to new data (val/test/inference)."""
    return preprocessor.transform(X)


if __name__ == "__main__":
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from data_loader import build_master_dataframe
    from feature_engineering import build_features

    master = build_master_dataframe()
    X, y, _ = build_features(master)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train_proc, y_train_bal, preproc, feat_names = fit_transform_train(X_train, y_train)
    X_test_proc = transform(preproc, X_test)

    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"After SMOTE: {pd.Series(y_train_bal).value_counts().to_dict()}")
    print(f"Processed train shape: {X_train_proc.shape}")
    print(f"Processed test shape: {X_test_proc.shape}")
    print(f"Output feature count: {len(feat_names)}")
