"""Unit tests for preprocessing pipeline step."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    _build_quality_report,
    _encode_categoricals,
    _validate_schema,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create minimal valid ERP data for testing."""
    return pd.DataFrame({
        "order_id": ["SO001", "SO002", "SO003", "SO004", "SO005"],
        "order_priority": [1, 2, 3, 2, 1],
        "order_qty": [100, 50, 200, 75, 150],
        "current_available_qty": [80, 60, 100, 50, 200],
        "historical_lead_time_days": [10.5, 15.0, 8.0, 20.0, 12.0],
        "supplier_reliability_score": [0.85, 0.70, 0.95, 0.60, 0.80],
        "num_open_orders_customer": [3, 8, 1, 12, 5],
        "past_due_invoices_flag": [0, 1, 0, 1, 0],
        "weekday_ordered": [0, 1, 2, 3, 4],
        "month_ordered": [1, 2, 3, 4, 5],
        "customer_id": ["CUST001", "CUST002", "CUST001", "CUST003", "CUST002"],
        "item_id": ["ITEM001", "ITEM002", "ITEM003", "ITEM001", "ITEM002"],
        "plant": ["P001", "P002", "P001", "P003", "P002"],
        "late_flag": [0, 1, 0, 1, 0],
    })


@pytest.fixture
def missing_column_data(sample_data: pd.DataFrame) -> pd.DataFrame:
    """Data missing required columns."""
    return sample_data.drop(columns=["supplier_reliability_score"])


@pytest.fixture
def null_data(sample_data: pd.DataFrame) -> pd.DataFrame:
    """Data with null values."""
    df = sample_data.copy()
    df.loc[0, "order_qty"] = None
    df.loc[2, "historical_lead_time_days"] = None
    return df


class TestSchemaValidation:
    """Tests for _validate_schema function."""

    def test_valid_schema_passes(self, sample_data: pd.DataFrame) -> None:
        """Valid data should pass schema validation."""
        _validate_schema(sample_data)

    def test_missing_column_raises(self, missing_column_data: pd.DataFrame) -> None:
        """Missing required column should raise ValueError."""
        with pytest.raises(ValueError, match="missing required columns"):
            _validate_schema(missing_column_data)

    def test_missing_order_id_raises(self, sample_data: pd.DataFrame) -> None:
        """Missing order_id should raise ValueError."""
        df = sample_data.drop(columns=["order_id"])
        with pytest.raises(ValueError, match="order_id"):
            _validate_schema(df)

    def test_missing_target_raises(self, sample_data: pd.DataFrame) -> None:
        """Missing target column should raise ValueError."""
        df = sample_data.drop(columns=["late_flag"])
        with pytest.raises(ValueError, match="late_flag"):
            _validate_schema(df)


class TestCategoricalEncoding:
    """Tests for _encode_categoricals function."""

    def test_encoding_produces_numeric(self, sample_data: pd.DataFrame) -> None:
        """Categorical encoding should produce numeric values."""
        encoded = _encode_categoricals(sample_data)
        
        for col in CATEGORICAL_COLUMNS:
            assert pd.api.types.is_numeric_dtype(encoded[col]), f"{col} should be numeric"

    def test_encoding_preserves_other_columns(self, sample_data: pd.DataFrame) -> None:
        """Non-categorical columns should remain unchanged."""
        encoded = _encode_categoricals(sample_data)
        
        for col in FEATURE_COLUMNS:
            if col not in CATEGORICAL_COLUMNS:
                pd.testing.assert_series_equal(
                    sample_data[col], encoded[col], check_names=True
                )

    def test_encoding_preserves_row_count(self, sample_data: pd.DataFrame) -> None:
        """Row count should be preserved after encoding."""
        encoded = _encode_categoricals(sample_data)
        assert len(encoded) == len(sample_data)

    def test_same_category_gets_same_code(self, sample_data: pd.DataFrame) -> None:
        """Same categorical value should get same encoded value."""
        encoded = _encode_categoricals(sample_data)
        
        cust001_codes = encoded[sample_data["customer_id"] == "CUST001"]["customer_id"].unique()
        assert len(cust001_codes) == 1


class TestQualityReport:
    """Tests for _build_quality_report function."""

    def test_report_contains_required_keys(self, sample_data: pd.DataFrame) -> None:
        """Quality report should contain all required keys."""
        report = _build_quality_report(sample_data)
        
        required_keys = ["row_count", "null_rates", "class_balance", "features", "target"]
        for key in required_keys:
            assert key in report, f"Report missing key: {key}"

    def test_report_row_count_correct(self, sample_data: pd.DataFrame) -> None:
        """Row count should match DataFrame length."""
        report = _build_quality_report(sample_data)
        assert report["row_count"] == len(sample_data)

    def test_report_class_balance_sums_to_one(self, sample_data: pd.DataFrame) -> None:
        """Class balance percentages should sum to 1."""
        report = _build_quality_report(sample_data)
        total = sum(report["class_balance"].values())
        assert abs(total - 1.0) < 0.001

    def test_report_null_rates_in_range(self, null_data: pd.DataFrame) -> None:
        """Null rates should be between 0 and 1."""
        report = _build_quality_report(null_data)
        
        for col, rate in report["null_rates"].items():
            assert 0 <= rate <= 1, f"Invalid null rate for {col}: {rate}"

    def test_report_features_match_constants(self, sample_data: pd.DataFrame) -> None:
        """Reported features should match module constants."""
        report = _build_quality_report(sample_data)
        
        expected_features = set(FEATURE_COLUMNS + CATEGORICAL_COLUMNS)
        actual_features = set(report["features"])
        assert expected_features == actual_features

    def test_report_target_correct(self, sample_data: pd.DataFrame) -> None:
        """Target column should be correct."""
        report = _build_quality_report(sample_data)
        assert report["target"] == TARGET_COLUMN

    def test_report_is_json_serializable(self, sample_data: pd.DataFrame) -> None:
        """Report should be JSON serializable."""
        report = _build_quality_report(sample_data)
        json_str = json.dumps(report)
        assert json_str is not None


class TestPreprocessingIntegration:
    """Integration tests for full preprocessing flow."""

    def test_full_preprocessing_flow(self, sample_data: pd.DataFrame) -> None:
        """Test complete preprocessing pipeline."""
        _validate_schema(sample_data)
        
        encoded = _encode_categoricals(sample_data)
        
        model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
        prepared = encoded[model_columns].dropna()
        
        assert len(prepared) > 0
        assert all(col in prepared.columns for col in model_columns)

    def test_preprocessing_with_nulls(self, null_data: pd.DataFrame) -> None:
        """Preprocessing should handle nulls correctly."""
        _validate_schema(null_data)
        encoded = _encode_categoricals(null_data)
        
        model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
        prepared = encoded[model_columns].dropna()
        
        assert len(prepared) < len(null_data)
        assert prepared.isna().sum().sum() == 0

    def test_preprocessing_output_saveable(self, sample_data: pd.DataFrame) -> None:
        """Preprocessed data should be saveable to CSV."""
        encoded = _encode_categoricals(sample_data)
        model_columns = FEATURE_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN, "order_id"]
        prepared = encoded[model_columns]
        
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            prepared.to_csv(f.name, index=False)
            reloaded = pd.read_csv(f.name)
        
        assert len(reloaded) == len(prepared)
        assert list(reloaded.columns) == list(prepared.columns)
