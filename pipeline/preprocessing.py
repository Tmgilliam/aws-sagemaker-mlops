"""SageMaker Processing script — ERP delay risk data preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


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
]

CATEGORICAL_COLUMNS = ["customer_id", "item_id", "plant"]
TARGET_COLUMN = "late_flag"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data", type=str, required=True)
    parser.add_argument("--output-train", type=str, required=True)
    parser.add_argument("--output-test", type=str, required=True)
    parser.add_argument("--output-report", type=str, required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _validate_schema(df: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input data missing required columns: {sorted(missing)}")


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for column in CATEGORICAL_COLUMNS:
        encoded[column] = encoded[column].astype("category").cat.codes
    return encoded


def _build_quality_report(df: pd.DataFrame) -> dict:
    numeric = FEATURE_COLUMNS + [TARGET_COLUMN]
    null_rates = {col: float(df[col].isna().mean()) for col in numeric if col in df.columns}
    class_balance = df[TARGET_COLUMN].value_counts(normalize=True).to_dict()
    return {
        "row_count": int(len(df)),
        "null_rates": null_rates,
        "class_balance": {str(k): float(v) for k, v in class_balance.items()},
        "features": FEATURE_COLUMNS + CATEGORICAL_COLUMNS,
        "target": TARGET_COLUMN,
    }


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_data)
    raw = pd.read_csv(input_path / "erp_features.csv")

    _validate_schema(raw)
    prepared = _encode_categoricals(raw)
    model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
    prepared = prepared[model_columns].dropna()

    train_df, test_df = train_test_split(
        prepared,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=prepared[TARGET_COLUMN],
    )

    train_dir = Path(args.output_train)
    test_dir = Path(args.output_test)
    report_dir = Path(args.output_report)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_dir / "train.csv", index=False)
    test_df.to_csv(test_dir / "test.csv", index=False)

    report = _build_quality_report(prepared)
    with open(report_dir / "data_quality_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
