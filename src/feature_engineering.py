"""
feature_engineering.py

Builds the model-ready feature matrix from the master dataframe produced
by data_loader.py. Every feature here is guaranteed to be knowable at the
moment an order is placed / before it is dispatched.

IMPORTANT LEAKAGE FIX vs. the naive full-history seller_delay_rate that
data_loader.py computes for inspection purposes: using a seller's
*full-dataset* delay rate leaks future information into past orders
(an order in January would "know" about deliveries that happen in
December). This module recomputes seller_delay_rate and
seller_order_volume as an *expanding, shifted* historical statistic —
only using that seller's orders placed strictly before the current one.
"""

import numpy as np
import pandas as pd

# Columns that would leak the outcome or only exist after dispatch/delivery.
# Never allowed into the feature matrix.
LEAKAGE_COLUMNS = [
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_status",
    "review_score",
]

FEATURE_COLUMNS = [
    "estimated_delivery_days",
    "seller_delay_rate",
    "seller_order_volume",
    "product_weight_g",
    "freight_value",
    "price_to_freight_ratio",
    "customer_seller_state_match",
    "order_hour",
    "order_day_of_week",
    "order_month",
    "payment_installments",
    "items_count",
]

CATEGORICAL_COLUMNS = ["primary_seller_state", "customer_state", "primary_product_category"]


def _historical_seller_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute leakage-safe, time-aware seller_delay_rate and
    seller_order_volume: for each order, only the seller's orders placed
    strictly BEFORE this order's purchase timestamp are used. A seller's
    first-ever order therefore has no history, which is filled with the
    global mean delay rate and zero volume.
    """
    df = df.sort_values("order_purchase_timestamp").copy()

    cum_late = df.groupby("primary_seller_id")["is_late"].cumsum() - df["is_late"]
    cum_count = df.groupby("primary_seller_id").cumcount()

    global_mean = df["is_late"].mean()
    seller_delay_rate = np.where(cum_count > 0, cum_late / cum_count.replace(0, np.nan), global_mean)
    seller_delay_rate = pd.Series(seller_delay_rate, index=df.index).fillna(global_mean)

    df["seller_delay_rate"] = seller_delay_rate
    df["seller_order_volume"] = cum_count

    return df


def build_features(master_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Take the master dataframe (output of data_loader.build_master_dataframe)
    and return (X, y, X_with_ids) where:
      X            - numeric + categorical feature matrix, no leakage
      y            - is_late target
      X_with_ids   - same as X but with order_id kept, for tracing/EDA
    """
    df = master_df.copy()

    # drop the naive leakage-prone seller stats computed by data_loader,
    # replace with the leakage-safe, time-aware version
    df = df.drop(columns=["seller_delay_rate", "seller_order_volume"], errors="ignore")
    df = _historical_seller_stats(df)

    df["estimated_delivery_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.days

    df["product_weight_g"] = df["avg_product_weight_g"]
    df["freight_value"] = df["total_freight_value"]
    df["price_to_freight_ratio"] = df["total_price"] / (df["total_freight_value"] + 1.0)

    df["customer_seller_state_match"] = (
        df["customer_state"] == df["primary_seller_state"]
    ).astype(int)

    df["order_hour"] = df["order_purchase_timestamp"].dt.hour
    df["order_day_of_week"] = df["order_purchase_timestamp"].dt.dayofweek
    df["order_month"] = df["order_purchase_timestamp"].dt.month

    df["payment_installments"] = df["payment_installments"].fillna(1)
    df["items_count"] = df["items_count"].fillna(1)

    keep_cols = FEATURE_COLUMNS + CATEGORICAL_COLUMNS
    X = df[keep_cols].copy()
    y = df["is_late"].copy()
    X_with_ids = pd.concat([df[["order_id"]].reset_index(drop=True), X.reset_index(drop=True)], axis=1)

    return X.reset_index(drop=True), y.reset_index(drop=True), X_with_ids


if __name__ == "__main__":
    from pathlib import Path
    from data_loader import build_master_dataframe

    master = build_master_dataframe()
    X, y, X_ids = build_features(master)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Columns: {list(X.columns)}")
    print(f"Missing values per column:\n{X.isna().sum()[X.isna().sum() > 0]}")

    out_dir = Path(__file__).resolve().parents[1] / "data"
    X_ids.to_csv(out_dir / "features.csv", index=False)
    y.to_csv(out_dir / "target.csv", index=False)
    print(f"Saved features to {out_dir / 'features.csv'}")
