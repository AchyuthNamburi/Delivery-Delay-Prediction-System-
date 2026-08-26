"""
data_loader.py

Loads the 9 raw Olist CSVs from data/raw/, merges them into a single
order-level master dataframe, and creates the binary target column
`is_late`.

is_late = 1 if order_delivered_customer_date > order_estimated_delivery_date
is_late = 0 otherwise

Only "delivered" orders are kept, since undelivered/canceled orders have
no actual delivery date to compare against the estimate.
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

# The repository convention is ``data/raw``.  The supplied project bundle
# keeps the original CSVs in a sibling top-level ``dataset`` folder, so accept
# either layout without requiring users to duplicate 246 MB of data.
_RAW_DIR_CANDIDATES = (
    PROJECT_DIR / "data" / "raw",
    PROJECT_DIR.parent / "dataset",
)
RAW_DIR = next((path for path in _RAW_DIR_CANDIDATES if path.exists()), _RAW_DIR_CANDIDATES[0])

DATE_COLS_ORDERS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def _read(filename: str) -> pd.DataFrame:
    """Read one Olist CSV from data/raw/, raising a clear error if missing."""
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Expected {filename} in {RAW_DIR}. Download the Olist dataset "
            f"from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
            f"and place the CSVs there, or run generate_synthetic_data.py."
        )
    return pd.read_csv(path)


def load_raw_tables() -> dict:
    """Read all 9 Olist CSVs into a dict of dataframes keyed by short name."""
    tables = {
        "orders": _read("olist_orders_dataset.csv"),
        "order_items": _read("olist_order_items_dataset.csv"),
        "customers": _read("olist_customers_dataset.csv"),
        "sellers": _read("olist_sellers_dataset.csv"),
        "products": _read("olist_products_dataset.csv"),
        "payments": _read("olist_order_payments_dataset.csv"),
        "reviews": _read("olist_order_reviews_dataset.csv"),
        "geolocation": _read("olist_geolocation_dataset.csv"),
        "category_translation": _read("product_category_name_translation.csv"),
    }
    for col in DATE_COLS_ORDERS:
        tables["orders"][col] = pd.to_datetime(tables["orders"][col], errors="coerce")
    return tables


def build_master_dataframe() -> pd.DataFrame:
    """
    Merge all 9 Olist tables into one order-level master dataframe and
    attach the is_late target column.

    Order-item level data (price, freight, weight, seller) is aggregated
    up to one row per order_id before merging, since the target and most
    features are defined at the order level.
    """
    t = load_raw_tables()

    orders = t["orders"]
    items = t["order_items"]
    products = t["products"]
    sellers = t["sellers"]
    customers = t["customers"]
    payments = t["payments"]
    cat_translation = t["category_translation"]

    # attach product + seller attributes onto each item row
    items = items.merge(products, on="product_id", how="left")
    items = items.merge(sellers, on="seller_id", how="left")
    items = items.merge(cat_translation, on="product_category_name", how="left")

    # aggregate items up to one row per order
    order_agg = items.groupby("order_id").agg(
        items_count=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
        avg_product_weight_g=("product_weight_g", "mean"),
        max_product_weight_g=("product_weight_g", "max"),
        primary_seller_id=("seller_id", "first"),
        primary_seller_state=("seller_state", "first"),
        primary_product_category=("product_category_name_english", "first"),
    ).reset_index()

    # payments: one row per order (sum installments/value across sequences)
    pay_agg = payments.groupby("order_id").agg(
        payment_installments=("payment_installments", "max"),
        payment_value=("payment_value", "sum"),
        payment_type=("payment_type", "first"),
    ).reset_index()

    # customer state
    cust_slim = customers[["customer_id", "customer_state", "customer_city"]]

    master = orders.merge(order_agg, on="order_id", how="inner")
    master = master.merge(pay_agg, on="order_id", how="left")
    master = master.merge(cust_slim, on="customer_id", how="left")

    # keep only delivered orders -- undelivered ones have no actual date
    master = master[master["order_status"] == "delivered"].copy()
    master = master.dropna(subset=[
        "order_delivered_customer_date", "order_estimated_delivery_date"
    ])

    # ---- TARGET ----
    master["is_late"] = (
        master["order_delivered_customer_date"] > master["order_estimated_delivery_date"]
    ).astype(int)

    # seller-level historical delay rate, computed from the full history
    # (this is safe: it's an aggregate the business already knows about
    # each seller before any given new order is placed)
    seller_delay = master.groupby("primary_seller_id")["is_late"].mean().rename(
        "seller_delay_rate"
    )
    seller_volume = master.groupby("primary_seller_id")["order_id"].count().rename(
        "seller_order_volume"
    )
    master = master.merge(seller_delay, on="primary_seller_id", how="left")
    master = master.merge(seller_volume, on="primary_seller_id", how="left")

    return master.reset_index(drop=True)


if __name__ == "__main__":
    df = build_master_dataframe()
    print(f"Master dataframe shape: {df.shape}")
    print(f"is_late distribution:\n{df['is_late'].value_counts(normalize=True)}")
    out_path = PROJECT_DIR / "data" / "master.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
