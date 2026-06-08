"""SageMaker Processing script — ERP delay risk model evaluation."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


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
TARGET_COLUMN = "late_flag"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def _extract_model(model_tar_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(model_tar_path) as archive:
        archive.extractall(path=extract_dir)
    model_path = extract_dir / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Expected model.joblib in {model_tar_path}")
    return model_path


def main() -> None:
    args = _parse_args()
    model_input = Path("/opt/ml/processing/input/model")
    test_input = Path("/opt/ml/processing/input/test")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_tar = next(model_input.glob("*.tar.gz"))
    model = joblib.load(_extract_model(model_tar, output_dir / "model_extract"))

    test_df = pd.read_csv(test_input / "test.csv")
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "f1_score": float(f1_score(y_test, predictions)),
        "auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "test_rows": int(len(test_df)),
    }

    with open(output_dir / "evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()
