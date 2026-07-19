"""Unit tests for inference module."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.inference import (
    FEATURE_COLUMNS,
    input_fn,
    model_fn,
    output_fn,
    predict_fn,
)


@pytest.fixture
def trained_model() -> RandomForestClassifier:
    """Create a trained model for testing."""
    np.random.seed(42)
    n = 200
    
    data = {col: np.random.uniform(0, 100, n) for col in FEATURE_COLUMNS}
    data["late_flag"] = np.random.randint(0, 2, n)
    df = pd.DataFrame(data)
    
    model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
    model.fit(df[FEATURE_COLUMNS], df["late_flag"])
    
    return model


@pytest.fixture
def model_dir(trained_model: RandomForestClassifier) -> str:
    """Save model to temp directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.joblib"
        joblib.dump(trained_model, model_path)
        yield tmpdir


@pytest.fixture
def sample_csv_input() -> str:
    """Create sample CSV input."""
    data = {
        "order_id": ["SO001", "SO002"],
        "order_priority": [1, 3],
        "order_qty": [100, 50],
        "current_available_qty": [80, 60],
        "historical_lead_time_days": [10.5, 15.0],
        "supplier_reliability_score": [0.85, 0.70],
        "num_open_orders_customer": [3, 8],
        "past_due_invoices_flag": [0, 1],
        "weekday_ordered": [0, 2],
        "month_ordered": [1, 3],
        "customer_id": ["CUST001", "CUST002"],
        "item_id": ["ITEM001", "ITEM002"],
        "plant": ["P001", "P002"],
    }
    df = pd.DataFrame(data)
    return df.to_csv(index=False)


@pytest.fixture
def sample_json_input() -> str:
    """Create sample JSON input."""
    data = [
        {
            "order_id": "SO001",
            "order_priority": 1,
            "order_qty": 100,
            "current_available_qty": 80,
            "historical_lead_time_days": 10.5,
            "supplier_reliability_score": 0.85,
            "num_open_orders_customer": 3,
            "past_due_invoices_flag": 0,
            "weekday_ordered": 0,
            "month_ordered": 1,
            "customer_id": "CUST001",
            "item_id": "ITEM001",
            "plant": "P001",
        }
    ]
    return json.dumps(data)


class TestModelFn:
    """Tests for model_fn."""

    def test_model_loads_successfully(self, model_dir: str) -> None:
        """model_fn should load model from directory."""
        model = model_fn(model_dir)
        assert model is not None
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_loaded_model_can_predict(
        self, model_dir: str, trained_model: RandomForestClassifier
    ) -> None:
        """Loaded model should be able to make predictions."""
        model = model_fn(model_dir)
        
        np.random.seed(42)
        test_data = pd.DataFrame({col: np.random.uniform(0, 100, 5) for col in FEATURE_COLUMNS})
        
        predictions = model.predict(test_data)
        assert len(predictions) == 5


class TestInputFn:
    """Tests for input_fn."""

    def test_csv_input_parsing(self, sample_csv_input: str) -> None:
        """input_fn should parse CSV correctly."""
        df = input_fn(sample_csv_input, "text/csv")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "order_id" in df.columns

    def test_json_input_parsing(self, sample_json_input: str) -> None:
        """input_fn should parse JSON correctly."""
        df = input_fn(sample_json_input, "application/json")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "order_id" in df.columns

    def test_json_single_object_parsing(self) -> None:
        """input_fn should handle single JSON object."""
        single_obj = json.dumps({
            "order_id": "SO001",
            "order_priority": 1,
            "order_qty": 100,
            "current_available_qty": 80,
            "historical_lead_time_days": 10.5,
            "supplier_reliability_score": 0.85,
            "num_open_orders_customer": 3,
            "past_due_invoices_flag": 0,
            "weekday_ordered": 0,
            "month_ordered": 1,
            "customer_id": "CUST001",
            "item_id": "ITEM001",
            "plant": "P001",
        })
        
        df = input_fn(single_obj, "application/json")
        assert len(df) == 1

    def test_bytes_input_handling(self, sample_csv_input: str) -> None:
        """input_fn should handle bytes input."""
        bytes_input = sample_csv_input.encode("utf-8")
        df = input_fn(bytes_input, "text/csv")
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_unsupported_content_type_raises(self, sample_csv_input: str) -> None:
        """input_fn should raise for unsupported content type."""
        with pytest.raises(ValueError, match="Unsupported content type"):
            input_fn(sample_csv_input, "application/xml")


class TestPredictFn:
    """Tests for predict_fn."""

    def test_prediction_structure(
        self, trained_model: RandomForestClassifier, sample_csv_input: str
    ) -> None:
        """predict_fn should return correctly structured predictions."""
        df = input_fn(sample_csv_input, "text/csv")
        predictions = predict_fn(df, trained_model)
        
        assert isinstance(predictions, list)
        assert len(predictions) == 2
        
        for pred in predictions:
            assert "order_id" in pred
            assert "late_flag_pred" in pred
            assert "late_probability" in pred

    def test_prediction_values(
        self, trained_model: RandomForestClassifier, sample_csv_input: str
    ) -> None:
        """Prediction values should be valid."""
        df = input_fn(sample_csv_input, "text/csv")
        predictions = predict_fn(df, trained_model)
        
        for pred in predictions:
            assert pred["late_flag_pred"] in [0, 1]
            assert 0 <= pred["late_probability"] <= 1

    def test_prediction_without_order_id(
        self, trained_model: RandomForestClassifier
    ) -> None:
        """predict_fn should handle missing order_id."""
        data = {
            "order_priority": [1],
            "order_qty": [100],
            "current_available_qty": [80],
            "historical_lead_time_days": [10.5],
            "supplier_reliability_score": [0.85],
            "num_open_orders_customer": [3],
            "past_due_invoices_flag": [0],
            "weekday_ordered": [0],
            "month_ordered": [1],
            "customer_id": ["CUST001"],
            "item_id": ["ITEM001"],
            "plant": ["P001"],
        }
        df = pd.DataFrame(data)
        predictions = predict_fn(df, trained_model)
        
        assert predictions[0]["order_id"] == "order-0"

    def test_categorical_encoding_in_predict(
        self, trained_model: RandomForestClassifier
    ) -> None:
        """predict_fn should encode categoricals correctly."""
        data = {
            "order_id": ["SO001"],
            "order_priority": [1],
            "order_qty": [100],
            "current_available_qty": [80],
            "historical_lead_time_days": [10.5],
            "supplier_reliability_score": [0.85],
            "num_open_orders_customer": [3],
            "past_due_invoices_flag": [0],
            "weekday_ordered": [0],
            "month_ordered": [1],
            "customer_id": ["CUST001"],
            "item_id": ["ITEM001"],
            "plant": ["P001"],
        }
        df = pd.DataFrame(data)
        
        predictions = predict_fn(df, trained_model)
        assert len(predictions) == 1


class TestOutputFn:
    """Tests for output_fn."""

    def test_json_output(self) -> None:
        """output_fn should produce valid JSON."""
        predictions = [
            {"order_id": "SO001", "late_flag_pred": 0, "late_probability": 0.25},
            {"order_id": "SO002", "late_flag_pred": 1, "late_probability": 0.85},
        ]
        
        output, content_type = output_fn(predictions, "application/json")
        
        assert content_type == "application/json"
        parsed = json.loads(output)
        assert parsed == predictions

    def test_csv_output(self) -> None:
        """output_fn should produce valid CSV."""
        predictions = [
            {"order_id": "SO001", "late_flag_pred": 0, "late_probability": 0.25},
            {"order_id": "SO002", "late_flag_pred": 1, "late_probability": 0.85},
        ]
        
        output, content_type = output_fn(predictions, "text/csv")
        
        assert content_type == "text/csv"
        df = pd.read_csv(io.StringIO(output))
        assert len(df) == 2
        assert list(df.columns) == ["order_id", "late_flag_pred", "late_probability"]

    def test_unsupported_accept_type_raises(self) -> None:
        """output_fn should raise for unsupported accept type."""
        predictions = [{"order_id": "SO001", "late_flag_pred": 0, "late_probability": 0.25}]
        
        with pytest.raises(ValueError, match="Unsupported accept type"):
            output_fn(predictions, "application/xml")


class TestEndToEndInference:
    """End-to-end inference tests."""

    def test_full_inference_pipeline_csv(
        self, model_dir: str, sample_csv_input: str
    ) -> None:
        """Test full inference pipeline with CSV."""
        model = model_fn(model_dir)
        
        input_data = input_fn(sample_csv_input, "text/csv")
        
        predictions = predict_fn(input_data, model)
        
        output, content_type = output_fn(predictions, "application/json")
        
        result = json.loads(output)
        assert len(result) == 2

    def test_full_inference_pipeline_json(
        self, model_dir: str, sample_json_input: str
    ) -> None:
        """Test full inference pipeline with JSON."""
        model = model_fn(model_dir)
        input_data = input_fn(sample_json_input, "application/json")
        predictions = predict_fn(input_data, model)
        output, content_type = output_fn(predictions, "text/csv")
        
        df = pd.read_csv(io.StringIO(output))
        assert len(df) == 1
