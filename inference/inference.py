"""SageMaker inference script — ERP delay risk real-time scoring."""

from __future__ import annotations

import io
import json
import os

import joblib
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "order_priority",
    "order_qty",
    "current_available_qty",
    "historical_lead_time_days",
    "supplier_reliability_score",
    "num_open_orders_customer",
    "past_due_invoices_flag",
    "weekday_ordered",
    "month_ordered",
    "customer_id",
    "item_id",
    "plant",
]


def model_fn(model_dir: str):
    """Load the trained model at container startup."""
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body: str | bytes, content_type: str):
    """Deserialize CSV or JSON request payloads."""
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")

    if content_type == "application/json":
        payload = json.loads(request_body)
        if isinstance(payload, dict):
            payload = [payload]
        return pd.DataFrame(payload)

    if content_type in ("text/csv", "text/plain"):
        return pd.read_csv(io.StringIO(request_body))

    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data: pd.DataFrame, model):
    """Score ERP orders for delay risk."""
    for column in ["customer_id", "item_id", "plant"]:
        if column in input_data.columns:
            input_data[column] = input_data[column].astype("category").cat.codes

    features = input_data[FEATURE_COLUMNS]
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    order_ids = (
        input_data["order_id"].tolist()
        if "order_id" in input_data.columns
        else [f"order-{idx}" for idx in range(len(input_data))]
    )

    return [
        {
            "order_id": order_id,
            "late_flag_pred": int(pred),
            "late_probability": float(prob),
        }
        for order_id, pred, prob in zip(order_ids, predictions, probabilities)
    ]


def output_fn(prediction, accept: str):
    """Serialize predictions for the endpoint response."""
    if accept == "application/json":
        return json.dumps(prediction), accept
    if accept == "text/csv":
        frame = pd.DataFrame(prediction)
        return frame.to_csv(index=False), accept
    raise ValueError(f"Unsupported accept type: {accept}")
