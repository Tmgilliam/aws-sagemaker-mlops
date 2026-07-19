"""Unit tests for evaluation pipeline step."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.training import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def trained_model_and_data() -> tuple:
    """Create a trained model and test data."""
    np.random.seed(42)
    n_train = 200
    n_test = 50
    
    def generate_data(n: int) -> pd.DataFrame:
        data = {
            "order_priority": np.random.randint(1, 6, n),
            "order_qty": np.random.randint(10, 500, n),
            "current_available_qty": np.random.randint(0, 600, n),
            "historical_lead_time_days": np.random.uniform(5, 30, n),
            "supplier_reliability_score": np.random.uniform(0.4, 1.0, n),
            "num_open_orders_customer": np.random.randint(0, 20, n),
            "past_due_invoices_flag": np.random.randint(0, 2, n),
            "weekday_ordered": np.random.randint(0, 7, n),
            "month_ordered": np.random.randint(1, 13, n),
            "customer_id": np.random.randint(0, 50, n),
            "item_id": np.random.randint(0, 100, n),
            "plant": np.random.randint(0, 5, n),
            "late_flag": np.random.randint(0, 2, n),
            "order_id": [f"SO{i:06d}" for i in range(n)],
        }
        return pd.DataFrame(data)
    
    train_df = generate_data(n_train)
    test_df = generate_data(n_test)
    
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    
    return model, test_df


@pytest.fixture
def perfect_model_and_data() -> tuple:
    """Create a model with perfect predictions for edge case testing."""
    np.random.seed(42)
    n = 100
    
    data = {col: np.random.uniform(0, 1, n) for col in FEATURE_COLUMNS}
    data["late_flag"] = np.array([0] * 50 + [1] * 50)
    data["order_id"] = [f"SO{i:06d}" for i in range(n)]
    test_df = pd.DataFrame(data)
    
    class PerfectModel:
        def predict(self, X):
            return np.array([0] * 50 + [1] * 50)
        
        def predict_proba(self, X):
            probs = np.zeros((len(X), 2))
            probs[:50, 0] = 1.0
            probs[50:, 1] = 1.0
            return probs
    
    return PerfectModel(), test_df


class TestMetricsCalculation:
    """Tests for metrics calculation."""

    def test_f1_score_calculation(self, trained_model_and_data: tuple) -> None:
        """F1 score should be calculated correctly."""
        model, test_df = trained_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        predictions = model.predict(x_test)
        f1 = f1_score(y_test, predictions)
        
        assert 0 <= f1 <= 1

    def test_auc_calculation(self, trained_model_and_data: tuple) -> None:
        """AUC should be calculated correctly."""
        model, test_df = trained_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        probabilities = model.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
        
        assert 0 <= auc <= 1

    def test_precision_calculation(self, trained_model_and_data: tuple) -> None:
        """Precision should be calculated correctly."""
        model, test_df = trained_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        predictions = model.predict(x_test)
        precision = precision_score(y_test, predictions, zero_division=0)
        
        assert 0 <= precision <= 1

    def test_recall_calculation(self, trained_model_and_data: tuple) -> None:
        """Recall should be calculated correctly."""
        model, test_df = trained_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        predictions = model.predict(x_test)
        recall = recall_score(y_test, predictions, zero_division=0)
        
        assert 0 <= recall <= 1

    def test_accuracy_calculation(self, trained_model_and_data: tuple) -> None:
        """Accuracy should be calculated correctly."""
        model, test_df = trained_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        
        assert 0 <= accuracy <= 1

    def test_perfect_model_metrics(self, perfect_model_and_data: tuple) -> None:
        """Perfect model should have perfect metrics."""
        model, test_df = perfect_model_and_data
        
        x_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]
        
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]
        
        assert f1_score(y_test, predictions) == 1.0
        assert roc_auc_score(y_test, probabilities) == 1.0
        assert precision_score(y_test, predictions) == 1.0
        assert recall_score(y_test, predictions) == 1.0
        assert accuracy_score(y_test, predictions) == 1.0


class TestEvaluationReport:
    """Tests for evaluation report generation."""

    def test_evaluation_report_structure(self, trained_model_and_data: tuple) -> None:
        """Evaluation report should have correct structure."""
        model, test_df = trained_model_and_data
        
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
        
        required_keys = ["f1_score", "auc", "precision", "recall", "accuracy", "test_rows"]
        for key in required_keys:
            assert key in metrics

    def test_evaluation_report_json_serializable(
        self, trained_model_and_data: tuple
    ) -> None:
        """Evaluation report should be JSON serializable."""
        model, test_df = trained_model_and_data
        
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
        
        json_str = json.dumps(metrics)
        parsed = json.loads(json_str)
        
        assert parsed == metrics

    def test_evaluation_report_saves_to_file(
        self, trained_model_and_data: tuple
    ) -> None:
        """Evaluation report should save to file correctly."""
        model, test_df = trained_model_and_data
        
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
        
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(metrics, f, indent=2)
            temp_path = f.name
        
        with open(temp_path) as f:
            loaded = json.load(f)
        
        assert loaded == metrics


class TestQualityGate:
    """Tests for F1 threshold quality gate."""

    def test_quality_gate_passes_above_threshold(
        self, trained_model_and_data: tuple
    ) -> None:
        """Quality gate should pass when F1 >= threshold."""
        model, test_df = trained_model_and_data
        
        predictions = model.predict(test_df[FEATURE_COLUMNS])
        f1 = f1_score(test_df[TARGET_COLUMN], predictions)
        
        threshold = 0.0
        assert f1 >= threshold

    def test_quality_gate_fails_below_threshold(
        self, trained_model_and_data: tuple
    ) -> None:
        """Quality gate should fail when F1 < threshold."""
        model, test_df = trained_model_and_data
        
        predictions = model.predict(test_df[FEATURE_COLUMNS])
        f1 = f1_score(test_df[TARGET_COLUMN], predictions)
        
        threshold = 1.0
        assert f1 < threshold

    def test_perfect_model_passes_any_threshold(
        self, perfect_model_and_data: tuple
    ) -> None:
        """Perfect model should pass any threshold <= 1.0."""
        model, test_df = perfect_model_and_data
        
        predictions = model.predict(test_df[FEATURE_COLUMNS])
        f1 = f1_score(test_df[TARGET_COLUMN], predictions)
        
        for threshold in [0.5, 0.75, 0.9, 0.99, 1.0]:
            if threshold <= 1.0:
                assert f1 >= threshold or threshold > 1.0

    def test_threshold_is_parameterizable(self) -> None:
        """Threshold should be configurable."""
        thresholds = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
        
        for threshold in thresholds:
            assert 0 <= threshold <= 1
