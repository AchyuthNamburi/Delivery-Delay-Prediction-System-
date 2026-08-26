"""
explainability.py

SHAP-based explainability for the trained XGBoost model:
  - Global summary plot: which features drive delay predictions overall
  - Local waterfall plot: explain one single prediction in detail
  - top_n_reasons(): turn per-feature SHAP values into short, human-readable
    strings for the API and frontend ("Seller has high delay history", etc.)
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SHAP_DIR = Path(__file__).resolve().parents[1] / "reports" / "shap_plots"

# Maps raw feature name substrings to a human-readable explanation template.
# Checked in order; first match wins. {sign} is filled with "high"/"low".
REASON_TEMPLATES = [
    ("seller_delay_rate", "Seller has a {sign} historical delay rate"),
    ("estimated_delivery_days", "{sign_len} estimated delivery window"),
    ("product_weight_g", "{sign} product weight"),
    ("freight_value", "{sign} freight/shipping cost"),
    ("price_to_freight_ratio", "{sign} price-to-freight ratio"),
    ("customer_seller_state_match", "Customer and seller are in {match} states"),
    ("seller_order_volume", "Seller has {sign} order volume (busyness)"),
    ("payment_installments", "{sign} number of payment installments"),
    ("items_count", "{sign} number of items in the order"),
    ("order_hour", "Order placed at an unusual hour"),
    ("order_day_of_week", "Order placed on a specific day of week"),
    ("order_month", "Seasonal effect from order month"),
    ("primary_seller_state", "Seller's state affects typical delivery time"),
    ("customer_state", "Customer's state affects typical delivery time"),
    ("primary_product_category", "Product category has an elevated delay rate"),
]


def load_model_bundle():
    """Load the trained model bundle (model, preprocessor, feature names)."""
    return joblib.load(MODELS_DIR / "xgb_model.pkl")


def build_explainer(model, background_data: np.ndarray) -> shap.TreeExplainer:
    """Build a SHAP TreeExplainer for the XGBoost model."""
    return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")


def plot_summary(explainer, X: np.ndarray, feature_names: list, max_display: int = 15):
    """Generate and save the global SHAP summary plot (feature importance + direction)."""
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    shap_values = explainer.shap_values(X)

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_names, max_display=max_display, show=False)
    fig.tight_layout()
    fig.savefig(SHAP_DIR / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return shap_values


def plot_waterfall(explainer, X_row: np.ndarray, feature_names: list, row_index: int = 0):
    """Generate and save a SHAP waterfall plot explaining one single prediction in detail."""
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    explanation = explainer(X_row.reshape(1, -1))
    explanation.feature_names = feature_names

    fig = plt.figure(figsize=(9, 6))
    shap.plots.waterfall(explanation[0], max_display=12, show=False)
    fig.tight_layout()
    fig.savefig(SHAP_DIR / f"shap_waterfall_order_{row_index}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def _clean_feature_label(raw_name: str) -> str:
    """Strip one-hot encoding prefixes/suffixes to find which template a feature matches."""
    return raw_name


def top_n_reasons(shap_row: np.ndarray, feature_names: list, feature_values: np.ndarray, n: int = 5) -> list:
    """
    Given the SHAP values for a single prediction, return the top-n
    features pushing the prediction toward "late", as short human-readable
    strings suitable for the API response and frontend display.
    """
    order = np.argsort(-np.abs(shap_row))[:n]
    reasons = []
    for idx in order:
        if shap_row[idx] <= 0:
            continue  # only report reasons pushing toward LATE, not toward on-time
        fname = feature_names[idx]
        fvalue = feature_values[idx]
        reason = None
        for key, template in REASON_TEMPLATES:
            if key in fname:
                if "{sign}" in template:
                    sign = "high" if fvalue > 0 else "low"
                    reason = template.format(sign=sign)
                elif "{sign_len}" in template:
                    sign_len = "Long" if fvalue > 0 else "Short"
                    reason = template.format(sign_len=sign_len)
                elif "{match}" in template:
                    match = "different" if fvalue <= 0 else "the same"
                    reason = template.format(match=match)
                else:
                    reason = template
                break
        if reason is None:
            reason = f"Feature '{fname}' contributed to delay risk"
        reasons.append(reason)
    return reasons


def main():
    """Generate SHAP summary + waterfall plots and print top-5 reasons for a sample order."""
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_names = bundle["feature_names"]

    X_test = np.load(DATA_DIR / "X_test_proc.npy")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0].values

    # use a manageable sample for the summary plot (SHAP on trees is fast, but keep it light)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test), size=min(2000, len(X_test)), replace=False)
    X_sample = X_test[sample_idx]

    explainer = build_explainer(model, X_sample)

    print("Computing SHAP summary plot...")
    shap_values_sample = plot_summary(explainer, X_sample, feature_names)
    print(f"Saved {SHAP_DIR / 'shap_summary.png'}")

    # pick a real order that was predicted LATE with high confidence, for a compelling waterfall example
    proba = model.predict_proba(X_test)[:, 1]
    late_idx_candidates = np.argsort(-proba)[:20]
    example_idx = late_idx_candidates[0]

    print(f"Computing SHAP waterfall plot for order index {example_idx} (predicted probability {proba[example_idx]:.2f})...")
    plot_waterfall(explainer, X_test[example_idx], feature_names, row_index=example_idx)
    print(f"Saved {SHAP_DIR / f'shap_waterfall_order_{example_idx}.png'}")

    example_shap = explainer.shap_values(X_test[example_idx].reshape(1, -1))[0]
    reasons = top_n_reasons(example_shap, feature_names, X_test[example_idx], n=5)
    print(f"\nTop 5 reasons order {example_idx} is predicted late:")
    for r in reasons:
        print(f"  - {r}")


if __name__ == "__main__":
    main()
