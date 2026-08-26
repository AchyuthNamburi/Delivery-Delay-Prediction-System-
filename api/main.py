"""
api/main.py

FastAPI service exposing the delivery delay predictor.

Run with:
    uvicorn api.main:app --reload

Endpoints:
    POST /predict  -> { will_be_late, probability, top_reasons }
    GET  /health   -> { status, model }
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from predict import predict_one

app = FastAPI(
    title="Delivery Delay Predictor API",
    description="Predicts whether an e-commerce order will arrive late, before dispatch.",
    version="1.0.0",
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_DIR / "frontend"

# allow the pure-HTML/CSS/JS frontend (opened as a local file or served
# from any origin) to call this API directly from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrderInput(BaseModel):
    """Pre-dispatch order details required to predict delivery delay."""

    seller_state: str = Field(..., description="Two-letter Brazilian state code of the seller, e.g. 'SP'")
    customer_state: str = Field(..., description="Two-letter Brazilian state code of the customer, e.g. 'RJ'")
    product_category: str = Field(..., description="Product category name, e.g. 'furniture_decor'")
    product_weight_g: float = Field(..., gt=0, description="Product weight in grams")
    freight_value: float = Field(..., ge=0, description="Freight/shipping cost")
    estimated_delivery_days: int = Field(..., gt=0, description="Estimated delivery days at purchase time")
    items_count: int = Field(..., gt=0, description="Number of items in the order")
    order_hour: int = Field(..., ge=0, le=23, description="Hour of day the order was placed (0-23)")
    seller_delay_rate: float = Field(..., ge=0, le=1, description="Seller's historical delay rate, 0-1")
    price_to_freight_ratio: float = Field(10.0, description="Order price divided by freight value")
    seller_order_volume: int = Field(50, ge=0, description="Number of past orders handled by the seller")
    payment_installments: int = Field(1, ge=1, description="Number of payment installments")
    order_day_of_week: int = Field(2, ge=0, le=6, description="0=Monday ... 6=Sunday")
    order_month: int = Field(6, ge=1, le=12, description="Month the order was placed (1-12)")


class PredictionOutput(BaseModel):
    """Prediction result returned by /predict."""

    will_be_late: bool
    probability: float
    top_reasons: list[str]


@app.get("/health")
def health():
    """Simple liveness/readiness check, also reports which model is loaded."""
    return {"status": "ok", "model": "xgb_v1"}


@app.post("/predict", response_model=PredictionOutput)
def predict(order: OrderInput):
    """Predict whether the given order will arrive late, with the top reasons why."""
    same_state = int(order.seller_state.strip().upper() == order.customer_state.strip().upper())

    feature_row = {
        "estimated_delivery_days": order.estimated_delivery_days,
        "seller_delay_rate": order.seller_delay_rate,
        "seller_order_volume": order.seller_order_volume,
        "product_weight_g": order.product_weight_g,
        "freight_value": order.freight_value,
        "price_to_freight_ratio": order.price_to_freight_ratio,
        "customer_seller_state_match": same_state,
        "order_hour": order.order_hour,
        "order_day_of_week": order.order_day_of_week,
        "order_month": order.order_month,
        "payment_installments": order.payment_installments,
        "items_count": order.items_count,
        "primary_seller_state": order.seller_state.strip().upper(),
        "customer_state": order.customer_state.strip().upper(),
        "primary_product_category": order.product_category.strip().lower(),
    }

    try:
        result = predict_one(feature_row)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    return result


# Serve the supplied frontend from the same process as the API.  This makes
# local deployment a single command: ``uvicorn api.main:app`` followed by
# opening http://localhost:8000.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
