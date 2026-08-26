"""
generate_synthetic_data.py

Generates synthetic CSVs that exactly mirror the column names, dtypes and
relationships of the real Olist Brazilian E-Commerce dataset
(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

WHY THIS EXISTS:
This environment cannot reach kaggle.com to download the real dataset.
This script builds a same-shaped stand-in so the rest of the pipeline
(data_loader -> preprocess -> feature_engineering -> train -> evaluate ->
explainability -> API -> frontend) is fully runnable end-to-end today.

TO USE REAL DATA INSTEAD:
Download the 9 CSVs from the Kaggle link above and place them in
data/raw/ with their original filenames. Do NOT run this script --
data_loader.py reads whatever is in data/raw/ regardless of how it got
there, so no other code changes are needed.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_ORDERS = 12000
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

BR_STATES = [
    "SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "PE",
    "CE", "PA", "MT", "MS", "ES", "AM", "MA", "RN", "PB", "AL",
]

CATEGORIES = [
    "bed_bath_table", "health_beauty", "sports_leisure", "computers_accessories",
    "furniture_decor", "housewares", "watches_gifts", "telephony",
    "auto", "toys", "cool_stuff", "garden_tools", "perfumery",
    "baby", "electronics", "stationery", "fashion_bags_accessories",
]


def _ids(n, prefix):
    """Generate n unique hex-style ids to mimic Olist's 32-char id strings."""
    return [f"{prefix}{i:08x}{RNG.integers(0, 16**8):08x}" for i in range(n)]


def generate():
    """Build all 9 Olist-shaped CSVs and write them to data/raw/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n = N_ORDERS
    order_ids = _ids(n, "ord")
    customer_ids = _ids(n, "cus")
    seller_pool = _ids(300, "sel")
    product_pool = _ids(1500, "prd")

    # ---- seller "true" delay tendency, baked in so the model has signal ----
    seller_true_delay_rate = RNG.beta(2, 8, size=len(seller_pool))  # skewed low
    seller_state = RNG.choice(BR_STATES, size=len(seller_pool))
    product_category = RNG.choice(CATEGORIES, size=len(product_pool))
    product_weight = RNG.gamma(2.0, 800, size=len(product_pool)).clip(50, 30000)

    # ---- orders_dataset ----
    purchase_ts = pd.Timestamp("2017-01-01") + pd.to_timedelta(
        RNG.integers(0, 700, size=n), unit="D"
    ) + pd.to_timedelta(RNG.integers(0, 86400, size=n), unit="s")

    est_days = RNG.integers(5, 40, size=n)
    estimated_delivery_date = purchase_ts + pd.to_timedelta(est_days, unit="D")

    approved_at = purchase_ts + pd.to_timedelta(RNG.integers(0, 3), unit="D") \
        + pd.to_timedelta(RNG.integers(0, 24), unit="h")
    carrier_date = approved_at + pd.to_timedelta(RNG.integers(0, 4), unit="D")

    seller_idx = RNG.integers(0, len(seller_pool), size=n)
    order_seller_delay_rate = seller_true_delay_rate[seller_idx]
    order_seller_state = seller_state[seller_idx]

    product_idx = RNG.integers(0, len(product_pool), size=n)
    order_product_category = product_category[product_idx]
    order_product_weight = product_weight[product_idx]

    customer_state = RNG.choice(BR_STATES, size=n)
    same_state = (customer_state == order_seller_state).astype(int)

    freight_value = RNG.gamma(2.0, 12, size=n).clip(5, 350)
    price = RNG.gamma(2.5, 60, size=n).clip(10, 3000)

    # actual transit time influenced by seller delay rate, distance proxy,
    # weight and randomness -- this is what creates learnable signal
    base_transit = est_days * 0.57
    delay_pressure = order_seller_delay_rate * 10
    weight_pressure = (order_product_weight / 30000) * 3
    distance_pressure = (1 - same_state) * 1
    noise = RNG.normal(0, 3.5, size=n)

    actual_transit_days = (
        base_transit + delay_pressure + weight_pressure + distance_pressure + noise
    ).clip(1, None)

    delivered_customer_date = carrier_date + pd.to_timedelta(
        actual_transit_days, unit="D"
    )

    order_status = np.where(RNG.random(n) < 0.02, "canceled", "delivered")

    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_id": customer_ids,
        "order_status": order_status,
        "order_purchase_timestamp": purchase_ts,
        "order_approved_at": approved_at,
        "order_delivered_carrier_date": carrier_date,
        "order_delivered_customer_date": delivered_customer_date,
        "order_estimated_delivery_date": estimated_delivery_date,
    })
    orders.to_csv(OUT_DIR / "olist_orders_dataset.csv", index=False)

    # ---- customers_dataset ----
    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "customer_unique_id": _ids(n, "cuu"),
        "customer_zip_code_prefix": RNG.integers(1000, 99999, size=n),
        "customer_city": "city_" + pd.Series(customer_state),
        "customer_state": customer_state,
    })
    customers.to_csv(OUT_DIR / "olist_customers_dataset.csv", index=False)

    # ---- sellers_dataset ----
    sellers = pd.DataFrame({
        "seller_id": seller_pool,
        "seller_zip_code_prefix": RNG.integers(1000, 99999, size=len(seller_pool)),
        "seller_city": "city_" + pd.Series(seller_state),
        "seller_state": seller_state,
    })
    sellers.to_csv(OUT_DIR / "olist_sellers_dataset.csv", index=False)

    # ---- products_dataset ----
    products = pd.DataFrame({
        "product_id": product_pool,
        "product_category_name": product_category,
        "product_weight_g": product_weight.astype(int),
        "product_length_cm": RNG.integers(5, 100, size=len(product_pool)),
        "product_height_cm": RNG.integers(5, 100, size=len(product_pool)),
        "product_width_cm": RNG.integers(5, 100, size=len(product_pool)),
    })
    products.to_csv(OUT_DIR / "olist_products_dataset.csv", index=False)

    # ---- order_items_dataset (allow multi-item orders) ----
    items_count = RNG.choice([1, 1, 1, 2, 2, 3, 4], size=n)
    rows = []
    for i in range(n):
        for k in range(items_count[i]):
            rows.append({
                "order_id": order_ids[i],
                "order_item_id": k + 1,
                "product_id": product_pool[product_idx[i]],
                "seller_id": seller_pool[seller_idx[i]],
                "shipping_limit_date": carrier_date[i],
                "price": round(price[i] / items_count[i], 2),
                "freight_value": round(freight_value[i] / items_count[i], 2),
            })
    order_items = pd.DataFrame(rows)
    order_items.to_csv(OUT_DIR / "olist_order_items_dataset.csv", index=False)

    # ---- order_payments_dataset ----
    payments = pd.DataFrame({
        "order_id": order_ids,
        "payment_sequential": 1,
        "payment_type": RNG.choice(
            ["credit_card", "boleto", "voucher", "debit_card"],
            size=n, p=[0.75, 0.18, 0.04, 0.03],
        ),
        "payment_installments": RNG.integers(1, 12, size=n),
        "payment_value": price + freight_value,
    })
    payments.to_csv(OUT_DIR / "olist_order_payments_dataset.csv", index=False)

    # ---- order_reviews_dataset (NOT used as a feature -- leakage) ----
    reviews = pd.DataFrame({
        "review_id": _ids(n, "rev"),
        "order_id": order_ids,
        "review_score": RNG.integers(1, 6, size=n),
        "review_comment_title": None,
        "review_comment_message": None,
        "review_creation_date": delivered_customer_date + pd.to_timedelta(1, unit="D"),
        "review_answer_timestamp": delivered_customer_date + pd.to_timedelta(2, unit="D"),
    })
    reviews.to_csv(OUT_DIR / "olist_order_reviews_dataset.csv", index=False)

    # ---- geolocation_dataset (kept for schema completeness) ----
    geo_n = 2000
    geolocation = pd.DataFrame({
        "geolocation_zip_code_prefix": RNG.integers(1000, 99999, size=geo_n),
        "geolocation_lat": RNG.uniform(-33, 5, size=geo_n),
        "geolocation_lng": RNG.uniform(-73, -35, size=geo_n),
        "geolocation_city": "city_" + pd.Series(RNG.choice(BR_STATES, size=geo_n)),
        "geolocation_state": RNG.choice(BR_STATES, size=geo_n),
    })
    geolocation.to_csv(OUT_DIR / "olist_geolocation_dataset.csv", index=False)

    # ---- product_category_name_translation ----
    translation = pd.DataFrame({
        "product_category_name": CATEGORIES,
        "product_category_name_english": CATEGORIES,
    })
    translation.to_csv(OUT_DIR / "product_category_name_translation.csv", index=False)

    print(f"Synthetic Olist-shaped dataset written to {OUT_DIR}")
    print(f"  orders: {len(orders)} | order_items: {len(order_items)} "
          f"| sellers: {len(sellers)} | products: {len(products)}")


if __name__ == "__main__":
    generate()
