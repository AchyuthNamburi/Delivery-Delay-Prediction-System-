"""
predict.py

Single entry point for turning one raw order's details into a prediction.
Used by the FastAPI /predict endpoint. Loads the saved model bundle once
at import time and exposes predict_one() for repeated inference calls.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from feature_engineering import FEATURE_COLUMNS, CATEGORICAL_COLUMNS
from explainability import top_n_reasons

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

_bundle = None
_explainer = None
_threshold = None


def _load():
    """Lazily load the model bundle, SHAP explainer, and decision threshold (once per process)."""
    global _bundle, _explainer, _threshold
    if _bundle is None:
        _bundle = joblib.load(MODELS_DIR / "xgb_model.pkl")
        _explainer = shap.TreeExplainer(_bundle["model"], feature_perturbation="tree_path_dependent")
        threshold_path = MODELS_DIR / "decision_threshold.txt"
        _threshold = float(threshold_path.read_text().strip()) if threshold_path.exists() else 0.5
    return _bundle, _explainer, _threshold


def predict_one(order: dict) -> dict:
    """
    Predict whether a single order will be late, given its pre-dispatch
    details.

    `order` must contain all keys in FEATURE_COLUMNS + CATEGORICAL_COLUMNS:
      estimated_delivery_days, seller_delay_rate, seller_order_volume,
      product_weight_g, freight_value, price_to_freight_ratio,
      customer_seller_state_match, order_hour, order_day_of_week,
      order_month, payment_installments, items_count,
      primary_seller_state, customer_state, primary_product_category

    Returns a dict: { will_be_late, probability, top_reasons }
    """
    bundle, explainer, threshold = _load()
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    row = {col: order[col] for col in FEATURE_COLUMNS + CATEGORICAL_COLUMNS}
    X_raw = pd.DataFrame([row])
    X_proc = preprocessor.transform(X_raw)

    proba = float(model.predict_proba(X_proc)[0, 1])
    will_be_late = proba >= threshold

    shap_row = explainer.shap_values(X_proc)[0]
    reasons = top_n_reasons(shap_row, feature_names, X_proc[0], n=5)
    if not reasons:
        reasons = ["No single dominant risk factor -- prediction driven by a mix of small effects"]

    return {
        "will_be_late": bool(will_be_late),
        "probability": round(proba, 4),
        "top_reasons": reasons[:3],
    }


if __name__ == "__main__":
    example_order = {
        "estimated_delivery_days": 12,
        "seller_delay_rate": 0.35,
        "seller_order_volume": 40,
        "product_weight_g": 8000,
        "freight_value": 45.0,
        "price_to_freight_ratio": 2.1,
        "customer_seller_state_match": 0,
        "order_hour": 22,
        "order_day_of_week": 5,
        "order_month": 12,
        "payment_installments": 6,
        "items_count": 2,
        "primary_seller_state": "SP",
        "customer_state": "BA",
        "primary_product_category": "furniture_decor",
    }
    result = predict_one(example_order)
    print(result)
